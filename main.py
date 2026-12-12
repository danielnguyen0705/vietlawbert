"""
Cổng điều phối CLI hợp nhất của dự án VietLawBERT (Unified Pipeline Gateway).

Cho phép chạy từng phân đoạn hoặc toàn trình hệ thống (kiểm tra hạ tầng Docker,
cào dữ liệu phân đoạn, nạp Qdrant/Elasticsearch/MongoDB, dựng đồ thị HIN Neo4j,
huấn luyện VietLawBERT-MRL, đánh giá khoa học RQ1–RQ4 và hỏi đáp RAG trực tiếp).
Tương thích đa nền tảng (Linux, macOS Apple Silicon `mps`, Windows) với ép mã hóa UTF-8.
"""

from __future__ import annotations

import os
import sys

# Cưỡng bức mã hóa UTF-8 cho toàn hệ thống
os.environ["PYTHONUTF8"] = "1"
os.environ["PYTHONIOENCODING"] = "utf-8"
if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

import time
import socket
import argparse
import subprocess
from pathlib import Path
from urllib.parse import urlparse

_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from configs.paths import (
    ROOT_DIR,
    SRC_DIR,
    RAW_SHARDS_DIR,
    MODELS_DIR,
    BENCHMARK_DIR,
    BENCHMARK_RESULTS_DIR,
    ARTIFACTS_DIR,
)
from configs.config import config
from configs.logging_config import setup_hierarchical_logging, get_subsystem_logger

setup_hierarchical_logging()
logger = get_subsystem_logger("master", "main_gateway")


def parse_host_port(url_or_uri: str, default_host: str = "localhost", default_port: int = 80) -> tuple[str, int]:
    try:
        if "://" not in url_or_uri:
            url_or_uri = f"dummy://{url_or_uri}"
        parsed = urlparse(url_or_uri)
        host = parsed.hostname or default_host
        port = parsed.port or default_port
        return host, port
    except Exception:
        return default_host, default_port


def wait_for_service(host: str, port: int, name: str, timeout: int = 45) -> bool:
    start_time = time.time()
    while time.time() - start_time < timeout:
        try:
            with socket.create_connection((host, port), timeout=1.5):
                logger.info("✓ Dịch vụ %s (%s:%d) đã sẵn sàng.", name, host, port)
                return True
        except (socket.timeout, ConnectionRefusedError, OSError):
            time.sleep(1.5)
    logger.error("✗ Dịch vụ %s (%s:%d) không phản hồi sau %ds.", name, host, port, timeout)
    return False


def run_subcommand(command: list[str], description: str, extra_env: dict[str, str] | None = None) -> bool:
    logger.info("==================================================")
    logger.info("BẮT ĐẦU: %s", description)
    logger.info("Lệnh thực thi: %s", " ".join(command))
    logger.info("==================================================")

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{ROOT_DIR}"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    if extra_env:
        env.update(extra_env)

    result = subprocess.run(command, cwd=ROOT_DIR, env=env)
    if result.returncode == 0:
        logger.info("✓ HOÀN TẤT: %s", description)
        return True
    logger.error("✗ THẤT BẠI: %s (Mã lỗi: %d)", description, result.returncode)
    return False


def cmd_check_infrastructure() -> bool:
    """Khởi động Docker Compose và kiểm tra tính sẵn sàng của cụm CSDL lai."""
    logger.info("Khởi động cụm CSDL phân tán qua Docker Compose...")
    if not run_subcommand(["docker", "compose", "up", "-d"], "Khởi động Docker Compose"):
        return False

    qdrant_host, qdrant_port = parse_host_port(config.QDRANT_HOST, "localhost", config.QDRANT_PORT)
    es_host, es_port = parse_host_port(config.ES_HOST, "localhost", 9200)
    neo_host, neo_port = parse_host_port(config.NEO4J_URI, "localhost", 7687)
    mongo_host, mongo_port = parse_host_port(config.MONGO_URI, "localhost", 27017)
    redis_host, redis_port = parse_host_port(config.REDIS_HOST, "localhost", config.REDIS_PORT)

    services = [
        (qdrant_host, qdrant_port, "Qdrant Vector Engine"),
        (es_host, es_port, "Elasticsearch Sparse Search"),
        (neo_host, neo_port, "Neo4j HIN Graph"),
        (mongo_host, mongo_port, "MongoDB Document Store"),
        (redis_host, redis_port, "Redis Graph Cache"),
    ]

    for host, port, name in services:
        if not wait_for_service(host, port, name):
            return False

    return run_subcommand(
        [sys.executable, "-u", "-m", "quality.crawl_audit", "--databases"],
        "Kiểm toán tính nhất quán CSDL (Qdrant & Neo4j)",
    )


def cmd_crawl(total_docs: int = 160660, concurrency: int = getattr(config, "CRAWLER_CONCURRENCY", 8)) -> bool:
    return run_subcommand(
        [
            sys.executable,
            "-u",
            "-m",
            "crawler.shard_runner",
            "--total-documents",
            str(total_docs),
            "--concurrency",
            str(concurrency),
            "--output-dir",
            str(RAW_SHARDS_DIR),
            "--allow-upstream-missing",
            "--defer-ocr",
        ],
        f"Thu thập dữ liệu phân đoạn ({total_docs:,} văn bản)",
    )


def cmd_rescue(mode: str = "all", scope: str = "central") -> bool:
    """Chạy phân hệ cứu hộ ngữ liệu hợp nhất (`cli.rescue`): PDF VBPL + Cổng Chính phủ + Shard Overlay."""
    return run_subcommand(
        [sys.executable, "-u", "-m", "cli.rescue", "--mode", mode, "--scope", scope],
        f"Cứu hộ ngữ liệu & dựng shard overlay (mode={mode}, scope={scope})",
    )


def cmd_ingest(batch_size: int = config.EMBED_BATCH_SIZE, device: str = config.EMBED_DEVICE, fresh: bool = False) -> bool:
    cpu_env = {}
    if device == "cpu":
        cpu_env = {
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "CUDA_VISIBLE_DEVICES": "",
        }

    return run_subcommand(
        [
            sys.executable,
            "-u",
            "-m",
            "pipeline.ingest_pipeline",
            "--shard-path",
            str(RAW_SHARDS_DIR),
            "--batch-size",
            str(batch_size),
            "--device",
            device,
        ] + (["--fresh"] if fresh else []),
        "Bóc tách AST và nạp đồng thời Qdrant (Dense) & Elasticsearch (Sparse)",
        extra_env=cpu_env,
    )


def cmd_graph(rebuild: bool = False, node2vec: bool = True) -> bool:
    hin_ok = run_subcommand(
        [sys.executable, "-u", "-m", "database.build_hin_graph", "--metadata", str(RAW_SHARDS_DIR)] + (["--rebuild"] if rebuild else []),
        "Xây dựng mạng thông tin dị thể (HIN) trên Neo4j",
    )
    if not hin_ok:
        return False
    if not node2vec:
        return True   # node2vec là bước CHUẨN BỊ HUẤN LUYỆN (hard-negative), bỏ qua ở pha dựng dữ liệu
    return run_subcommand(
        [sys.executable, "-u", "-m", "training.compute_graph_embeddings", "--dim", "128"],
        "Tiền tính toán Vector Đồ thị Compile-time (Node2Vec 128d)",
    )


def cmd_train(
    epochs: int = 3,
    batch_size: int = config.EMBED_BATCH_SIZE,
    device: str = config.EMBED_DEVICE,
    max_seq_length: int = getattr(config, "MAX_SEQ_LENGTH", 256),
    model_name: str = config.BASE_MODEL_NAME,
    freeze_layers: int = 0,
    output_dir: str | None = None,
) -> bool:
    cpu_env = {}
    if device == "cpu":
        cpu_env = {
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "CUDA_VISIBLE_DEVICES": "",
        }

    triplet_file = ARTIFACTS_DIR / "triplets" / "hin_triplets.parquet"
    if not triplet_file.exists():
        triplet_ok = run_subcommand(
            [sys.executable, "-u", "-m", "training.generate_hin_triplets", "--limit", "50000", "--beta", "0.5"],
            "Khai phá bộ ba mẫu khó đối lập (HIN-Guided Triplet Mining)",
            extra_env=cpu_env,
        )
        if not triplet_ok:
            return False

    out_ckpt = output_dir or str(MODELS_DIR / "vietlawbert_mrl_final")
    train_cmd = [
        sys.executable,
        "-u",
        "-m",
        "training.train_mrl",
        "--model-name",
        str(model_name),
        "--train-parquet",
        str(triplet_file),
        "--output-dir",
        str(out_ckpt),
        "--epochs",
        str(epochs),
        "--batch-size",
        str(batch_size),
        "--freeze-layers",
        str(freeze_layers),
        "--device",
        device,
        "--max-seq-length",
        str(max_seq_length),
    ]

    return run_subcommand(
        train_cmd,
        f"Huấn luyện VietLawBERT-MRL ({model_name})",
        extra_env=cpu_env,
    )


def cmd_benchmark(checkpoint_path: str | None = None, device: str = config.EMBED_DEVICE) -> bool:
    bench_dir = BENCHMARK_DIR
    bench_file = bench_dir / "vietlawbench_vlqa.jsonl"

    if not bench_file.exists():
        print(f"✗ Thiếu {bench_file}. Chạy '--phase build-data' (load_vlqa) để sinh tập VLQA trước.")
        return False

    model_ckpt = checkpoint_path or str(MODELS_DIR / "vietlawbert_mrl_final")
    results_dir = BENCHMARK_RESULTS_DIR

    comp_ok = run_subcommand(
        [
            sys.executable,
            "-u",
            "-m",
            "benchmark.evaluate_rqs",
            "--rq",
            "baselines",
            "--benchmark-dir",
            str(bench_dir),
            "--output-dir",
            str(results_dir),
            "--device",
            device,
        ],
        "Thực nghiệm đối chứng trực diện Baseline Matrix vs VietLawBERT",
    )
    if not comp_ok:
        return False

    return run_subcommand(
        [
            sys.executable,
            "-u",
            "-m",
            "benchmark.evaluate_rqs",
            "--benchmark-dir",
            str(bench_dir),
            "--checkpoint-path",
            model_ckpt,
            "--output-dir",
            str(results_dir),
            "--device",
            device,
            "--rq",
            "all",
        ],
        "Đo lường toàn diện 4 câu hỏi nghiên cứu RQ1-RQ4",
    )


def cmd_post_ingest_all(device: str = config.EMBED_DEVICE, epochs: int = 3) -> bool:
    """Thực thi toàn bộ chu trình từ sau khi bóc tách AST & nạp vector tới hết đánh giá."""
    logger.info("=== BẮT ĐẦU CHU TRÌNH TỰ ĐỘNG POST-INGESTION (PHA 3 -> PHA 5) ===")
    
    steps = [
        ("Xây dựng Đồ thị HIN & Node2Vec (Pha 3)", lambda: cmd_graph()),
        ("Huấn luyện VietLawBERT-MRL (Pha 4)", lambda: cmd_train(epochs=epochs, device=device)),
        ("Đánh giá thực nghiệm khoa học toàn diện (Pha 5)", lambda: cmd_benchmark(device=device)),
    ]

    for name, func in steps:
        logger.info(">>> THỰC THI GIAI ĐOẠN: %s", name)
        if not func():
            logger.error("✗ Dừng quy trình do giai đoạn '%s' gặp lỗi.", name)
            return False

    logger.info("✓ Toàn bộ chu trình từ sau bóc tách đến đánh giá đã hoàn tất mỹ mãn!")
    return True


def cmd_build_data(total_docs: int = 160660, batch_size: int = config.EMBED_BATCH_SIZE, device: str = config.EMBED_DEVICE) -> bool:
    """DỰNG DỮ LIỆU một mạch rồi DỪNG (chưa train): crawl -> ingest (WIPE canonical) -> HIN graph (rebuild).
    Dùng cho vòng cloud tiền-huấn-luyện: xong bước này chạy GATE + eval; khi xanh mới train."""
    logger.info("=== DỰNG DỮ LIỆU TỪ ĐẦU (crawl -> ingest -> graph), DỪNG TRƯỚC HUẤN LUYỆN ===")
    steps = [
        ("Kiểm tra hạ tầng CSDL", lambda: cmd_check_infrastructure()),
        ("Cào dữ liệu (Shard Runner)", lambda: cmd_crawl(total_docs=total_docs)),
        ("Nạp Qdrant+ES (WIPE canonical)", lambda: cmd_ingest(batch_size=batch_size, device=device, fresh=True)),
        ("Dựng đồ thị HIN (rebuild, KHÔNG node2vec)", lambda: cmd_graph(rebuild=True, node2vec=False)),
    ]
    for name, func in steps:
        logger.info(">>> GIAI ĐOẠN: %s", name)
        if not func():
            logger.error("✗ Dừng: giai đoạn '%s' thất bại.", name)
            return False
    logger.info("✓ DỰNG DỮ LIỆU HOÀN TẤT. Bước kế: chạy GATE (pytest tier1-2) + eval số liệu, xanh rồi mới train.")
    return True


def cmd_run_all(
    batch_size: int = config.EMBED_BATCH_SIZE,
    device: str = config.EMBED_DEVICE,
    epochs: int = 3,
    max_seq_length: int = 256,
) -> bool:
    logger.info("=== BẮT ĐẦU CHU TRÌNH TỰ ĐỘNG TOÀN TRÌNH VIETLAWBERT (TỪ ĐẦU ĐẾN CUỐI) ===")

    steps = [
        ("Kiểm tra hạ tầng CSDL", lambda: cmd_check_infrastructure()),
        ("Nạp dữ liệu Ingestion (Pha 2)", lambda: cmd_ingest(batch_size=batch_size, device=device)),
        ("Xây dựng Đồ thị HIN (Pha 3)", lambda: cmd_graph()),
        ("Huấn luyện VietLawBERT-MRL (Pha 4)", lambda: cmd_train(epochs=epochs, batch_size=batch_size, device=device, max_seq_length=max_seq_length)),
        ("Đánh giá thực nghiệm khoa học (Pha 5)", lambda: cmd_benchmark(device=device)),
    ]

    for name, func in steps:
        logger.info(">>> THỰC THI GIAI ĐOẠN: %s", name)
        if not func():
            logger.error("✗ Dừng quy trình tự động do giai đoạn '%s' thất bại.", name)
            return False

    logger.info("✓ Toàn bộ quy trình VietLawBERT đã hoàn tất mỹ mãn và chuẩn hóa thực nghiệm.")
    return True


def cmd_ask(query: str, top_k: int = 3) -> None:
    from rag.generator import LegalGenerator

    generator = LegalGenerator()
    result = generator.ask(query, top_k=top_k)

    print("\n" + "=" * 60)
    print(f"CÂU HỎI: {query}")
    print("=" * 60)
    print("TRẢ LỜI:")
    print(result.get("answer", "Không có câu trả lời."))
    print("-" * 60)
    print(f"Model Used: {result.get('model_used')} | Attribution Score: {result.get('attribution_score')}")
    print("\nCĂN CỨ TRÍCH DẪN:")
    for i, ctx in enumerate(result.get("contexts", []), 1):
        print(f"[{i}] {ctx.get('hierarchy_path')} - Văn bản: {ctx.get('doc_number')}")
    print("=" * 60 + "\n")
    generator.close()


def interactive_menu():
    while True:
        print("\n" + "=" * 60)
        print("      VIETLAWBERT - HỆ THỐNG ĐIỀU PHỐI QUY TRÌNH (V3)")
        print("=" * 60)
        print(" 1. Kiểm tra hạ tầng & CSDL (Docker + Health Check)")
        print(" 2. Cào dữ liệu phân đoạn (Shard Runner - Pha 1)")
        print(" 3. Bóc tách AST & Nạp Vector/Sparse (Ingest - Pha 2)")
        print(" 4. Xây dựng Đồ thị HIN & Node2Vec 128d (Pha 3)")
        print(" 5. Khai phá mẫu khó & Huấn luyện VietLawBERT-MRL (Pha 4)")
        print(" 6. Đánh giá thực nghiệm khoa học (Master Benchmark & RQ1-RQ4)")
        print(" 7. Chạy TỰ ĐỘNG TỪ SAU BÓC TÁCH AST ĐẾN HẾT (Pha 3 -> Pha 5)")
        print(" 8. Chạy TOÀN TRÌNH từ đầu đến cuối (Pha 1 -> Pha 5)")
        print(" 9. Đặt câu hỏi thử nghiệm hệ thống hỏi đáp RAG")
        print(" 0. Thoát")
        print("=" * 60)

        choice = input("Chọn chức năng (0-9): ").strip()
        if choice == "1":
            cmd_check_infrastructure()
        elif choice == "2":
            cmd_crawl()
        elif choice == "3":
            cmd_ingest()
        elif choice == "4":
            cmd_graph()
        elif choice == "5":
            cmd_train()
        elif choice == "6":
            cmd_benchmark()
        elif choice == "7":
            cmd_post_ingest_all()
        elif choice == "8":
            cmd_run_all()
        elif choice == "9":
            q = input("Nhập câu hỏi pháp lý: ").strip()
            if q:
                cmd_ask(q)
        elif choice == "0":
            print("Tạm biệt!")
            break
        else:
            print("Lựa chọn không hợp lệ. Vui lòng chọn lại.")


def main():
    parser = argparse.ArgumentParser(description="VietLawBERT Master Pipeline Gateway")
    parser.add_argument(
        "--phase",
        choices=["check", "crawl", "rescue", "ingest", "graph", "build-data", "train", "benchmark", "post-ingest", "all"],
        help="Thực thi phân đoạn quy trình tương ứng",
    )
    parser.add_argument("--ask", type=str, help="Kiểm thử truy vấn hỏi đáp RAG trực tiếp")
    parser.add_argument("--top-k", type=int, default=3, help="Số lượng căn cứ trích xuất khi hỏi đáp")
    parser.add_argument("--device", default=config.EMBED_DEVICE, choices=["cpu", "cuda", "mps"], help="Thiết bị tính toán (cpu, cuda, mps)")
    parser.add_argument("--batch-size", type=int, default=config.EMBED_BATCH_SIZE, help="Kích thước lô tính toán")
    parser.add_argument("--epochs", type=int, default=3, help="Số epoch huấn luyện mô hình MRL")
    parser.add_argument("--freeze-layers", type=int, default=0, help="Số tầng đóng băng (0 = mở toàn bộ)")
    parser.add_argument("--max-seq-length", type=int, default=getattr(config, "MAX_SEQ_LENGTH", 256), help="Chiều dài tối đa token")
    parser.add_argument("--model-name", type=str, default=config.BASE_MODEL_NAME, help="Backbone model name")
    parser.add_argument("--checkpoint-path", type=str, default=None, help="Đường dẫn checkpoint để đánh giá")
    parser.add_argument("--total-docs", type=int, default=160660, help="Tổng số văn bản cào")
    args = parser.parse_args()

    if args.ask:
        cmd_ask(args.ask, top_k=args.top_k)
        return

    ok = True
    if args.phase == "check":
        ok = cmd_check_infrastructure()
    elif args.phase == "crawl":
        ok = cmd_crawl(total_docs=args.total_docs)
    elif args.phase == "rescue":
        ok = cmd_rescue()
    elif args.phase == "ingest":
        ok = cmd_ingest(batch_size=args.batch_size, device=args.device)
    elif args.phase == "graph":
        ok = cmd_graph()
    elif args.phase == "build-data":
        ok = cmd_build_data(total_docs=args.total_docs, batch_size=args.batch_size, device=args.device)
    elif args.phase == "train":
        ok = cmd_train(
            epochs=args.epochs,
            batch_size=args.batch_size,
            device=args.device,
            max_seq_length=args.max_seq_length,
            model_name=args.model_name,
            freeze_layers=args.freeze_layers,
        )
    elif args.phase == "benchmark":
        ok = cmd_benchmark(checkpoint_path=args.checkpoint_path, device=args.device)
    elif args.phase == "post-ingest":
        ok = cmd_post_ingest_all(device=args.device, epochs=args.epochs)
    elif args.phase == "all":
        ok = cmd_run_all(
            batch_size=args.batch_size,
            device=args.device,
            epochs=args.epochs,
            max_seq_length=args.max_seq_length,
        )
    else:
        interactive_menu()
        return

    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.warning("\nNhận tín hiệu dừng (Ctrl+C). Thoát hệ điều phối an toàn.")
        sys.exit(0)