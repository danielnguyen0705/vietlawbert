"""
cloud_entrypoint.py - Trục điều phối tự động hóa khép kín trên Cloud GPU (A100/RTX 3090/4090).
Khắc phục triệt để lỗi đường dẫn Parquet cũ, tích hợp toàn diện:
Pha 1: Khai phá HIN-Guided Triplets
Pha 2: Huấn luyện VietLawBERT-MRL (3 Epochs, Validation Loop, lưu Best Checkpoint)
Pha 3: Khởi tạo bộ kiểm chuẩn chuẩn mực VietLawBench
Pha 4: Thực thi Master Benchmark & Đo lường RQ1 - RQ4
Pha 5: Đóng gói toàn bộ Artifacts thành tệp .tar.gz để tải về máy local
"""

from __future__ import annotations

import os
import sys
import time
import tarfile
import logging
import argparse
from pathlib import Path
from dotenv import load_dotenv

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
for _p in (str(_REPO_ROOT), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from configs.logging_config import get_subsystem_logger

import torch

# Nạp cấu hình môi trường
load_dotenv(_REPO_ROOT / ".env")

logging.basicConfig(level=logging.INFO, format="%(asctime)s | [%(levelname)s] | %(message)s")
logger = get_subsystem_logger("master", "cloud_entrypoint")

from configs.config import config
from configs.paths import ARTIFACTS_DIR, MODELS_DIR, ROOT_DIR, BENCHMARK_DIR, BENCHMARK_RESULTS_DIR

TRIPLET_FILE = ARTIFACTS_DIR / "triplets" / "hin_triplets.parquet"
OUTPUT_MODEL_DIR = Path(os.getenv("OUTPUT_MODEL_DIR", str(MODELS_DIR / "vietlawbert_mrl_final")))
RESULTS_DIR = BENCHMARK_RESULTS_DIR
BENCH_DIR = BENCHMARK_DIR


def run_phase_mine_triplets(limit: int = 50000, beta: float = 0.5):
    """Pha 1: Khai phá mẫu khó HIN-Guided Triplets bằng RWR nếu chưa có."""
    logger.info("=" * 70)
    logger.info("PHA 1: KHAI PHÁ MẪU KHÓ ĐỐI LẬP HIN TRIPLETS (RWR GRAPH GUIDED)")
    logger.info("=" * 70)
    
    if TRIPLET_FILE.exists():
        logger.info("✓ Đã tìm thấy tệp Triplet có sẵn tại %s. Bỏ qua khai phá lại.", TRIPLET_FILE)
        return

    from training.generate_hin_triplets import mine_and_export_hin_triplets
    TRIPLET_FILE.parent.mkdir(parents=True, exist_ok=True)
    mine_and_export_hin_triplets(output_path=str(TRIPLET_FILE), limit=limit, beta=beta)
    logger.info("✓ Hoàn tất Pha 1: Đã lưu tập Triplet tại %s", TRIPLET_FILE)


def run_phase_train():
    """Pha 2: Huấn luyện MRL có Validation Loop và lưu Best Checkpoint."""
    logger.info("=" * 70)
    logger.info("PHA 2: HUẤN LUYỆN TOÀN DIỆN VIETLAWBERT-MRL (3 EPOCHS - FULL BACKBONE)")
    logger.info("=" * 70)

    from training.train_mrl import train

    has_cuda = torch.cuda.is_available()
    use_bf16 = has_cuda and torch.cuda.is_bf16_supported()
    args = argparse.Namespace(
        train_parquet=str(TRIPLET_FILE),
        model_name=os.getenv("BASE_MODEL_NAME", config.BASE_MODEL_NAME),
        output_dir=str(OUTPUT_MODEL_DIR),
        epochs=int(os.getenv("EPOCHS", 3)),
        batch_size=int(os.getenv("EMBED_BATCH_SIZE", 16)),
        gradient_accumulation_steps=2,
        freeze_layers=0,  # Mở khóa toàn bộ các tầng khi chạy trên Cloud GPU
        lr=float(os.getenv("LEARNING_RATE", 2e-5)),
        max_seq_length=int(getattr(config, "MAX_SEQ_LENGTH", 256)),
        matryoshka_dims=None,  # Để train_mrl tự điều chỉnh theo hidden_size thực tế (768d hoặc 1024d)
        tau=float(os.getenv("TEMPERATURE", 0.05)),
        hierarchy_weight=float(os.getenv("HIERARCHY_WEIGHT", 0.15)),
        supcon_offset=int(os.getenv("SUPCON_OFFSET", 256)),
        precision="bf16" if use_bf16 else ("fp16" if has_cuda else "fp32"),
        device="cuda" if has_cuda else "cpu",
        max_steps=None,
        max_samples=None,
        logging_steps=25,
        num_workers=2 if has_cuda else 0,
    )
    train(args)

    # Luôn ghi đè trọng số best_model ra gốc OUTPUT_MODEL_DIR để tránh đánh giá nhầm checkpoint cũ.
    best_sub = OUTPUT_MODEL_DIR / "best_model"
    if best_sub.exists() and (best_sub / "vietlawbert_mrl.pt").exists():
        import shutil
        for item in best_sub.iterdir():
            if item.is_file():
                shutil.copy2(item, OUTPUT_MODEL_DIR / item.name)
        logger.info("✓ Đã đồng bộ trọng số Best Model ra gốc: %s", OUTPUT_MODEL_DIR)

    logger.info("✓ Hoàn thành Pha 2: Mô hình tối ưu đã lưu tại %s", OUTPUT_MODEL_DIR)


def run_phase_benchmark_generation():
    """Pha 3: Dùng tập kiểm chuẩn VLQA (sinh ở Pha dữ liệu / load_vlqa)."""
    logger.info("=" * 70)
    logger.info("PHA 3: KIỂM TẬP KIỂM CHUẨN VLQA")
    logger.info("=" * 70)

    vlqa_file = BENCH_DIR / "vietlawbench_vlqa.jsonl"
    if not vlqa_file.exists():
        raise FileNotFoundError(
            f"Thiếu {vlqa_file}. Chạy Pha dữ liệu (load_vlqa) để sinh tập VLQA trước."
        )
    logger.info("✓ Pha 3: Dùng tập VLQA tại %s", vlqa_file)


def run_phase_evaluation():
    """Pha 4: Thực thi Master Baseline Comparator và trọn bộ RQ1 - RQ4."""
    logger.info("=" * 70)
    logger.info("PHA 4: THỰC NGHIỆM ĐỐI CHUẨN MASTER & ĐO ĐẠC TOÀN DIỆN RQ1 - RQ4")
    logger.info("=" * 70)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Master Baseline Comparison
    from benchmark.evaluate_rqs import MultiModelBaselineComparator
    comparator = MultiModelBaselineComparator(
        benchmark_dir=BENCH_DIR,
        checkpoints_dir=MODELS_DIR,
        device=device,
    )
    comparator.compare_all(output_dir=RESULTS_DIR)

    # 2. Đo 4 câu hỏi nghiên cứu RQ1 - RQ4
    from benchmark.evaluate_rqs import ScientificBenchmarkRunner
    runner = ScientificBenchmarkRunner(
        benchmark_dir=str(BENCH_DIR),
        model_path=str(OUTPUT_MODEL_DIR),
        device=device,
    )
    runner.run_all(output_dir=RESULTS_DIR)
    logger.info("✓ Hoàn thành Pha 4: Toàn bộ bảng CSV đã lưu tại %s", RESULTS_DIR)


def run_phase_package_artifacts():
    """Pha 5: Đóng gói toàn bộ thành phẩm thành file .tar.gz để kéo về máy local."""
    logger.info("=" * 70)
    logger.info("PHA 5: ĐÓNG GÓI THÀNH PHẨM THỰC NGHIỆM ĐỂ TẢI VỀ MÁY LOCAL")
    logger.info("=" * 70)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    archive_name = f"vietlawbert_artifacts_{timestamp}.tar.gz"
    # Lưu gói nén trong outputs/ thay vì xả vào thư mục gốc repo.
    archive_path = (ROOT_DIR / "outputs") / archive_name
    archive_path.parent.mkdir(parents=True, exist_ok=True)

    # Chỉ đóng gói kết quả đánh giá và model đã huấn luyện; tuyệt đối không nén tệp VLQA bản quyền.
    def _exclude_vlqa(tarinfo: tarfile.TarInfo) -> tarfile.TarInfo | None:
        name_low = tarinfo.name.lower()
        if "vlqa" in name_low and name_low.endswith((".json", ".jsonl")):
            return None
        return tarinfo

    items_to_pack = [
        (RESULTS_DIR, "outputs/benchmark/results"),
        (OUTPUT_MODEL_DIR, "outputs/models/vietlawbert_mrl_final"),
        (BENCH_DIR / "results_ledger.csv", "outputs/benchmark/results_ledger.csv"),
    ]

    with tarfile.open(archive_path, "w:gz") as tar:
        for src_path, arc_name in items_to_pack:
            if Path(src_path).exists():
                tar.add(src_path, arcname=arc_name, filter=_exclude_vlqa)
                logger.info("  + Đã đóng gói: %s -> %s", src_path, arc_name)

    logger.info("✓ HOÀN TẤT ĐÓNG GÓI: %s", archive_path.resolve())
    logger.info("Lệnh tải về máy cục bộ: scp -P <PORT> <USER>@<IP>:%s ./", archive_path.resolve())


def main():
    """Điều phối chạy lần lượt 5 pha trên máy chủ Cloud GPU."""
    parser = argparse.ArgumentParser(description="VietLawBERT Cloud GPU Master Orchestrator")
    parser.add_argument("--skip-train", action="store_true", help="Bỏ qua bước huấn luyện nếu đã có model")
    parser.add_argument("--skip-mine", action="store_true", help="Bỏ qua bước khai phá Triplet")
    parser.add_argument("--triplet-limit", type=int, default=50000)
    parser.add_argument("--beta", type=float, default=0.5)
    args = parser.parse_args()

    start_time = time.time()
    succeeded = False
    try:
        if not args.skip_mine:
            run_phase_mine_triplets(limit=args.triplet_limit, beta=args.beta)
        if not args.skip_train:
            run_phase_train()
        run_phase_benchmark_generation()
        run_phase_evaluation()
        run_phase_package_artifacts()
        succeeded = True
    finally:
        total_min = (time.time() - start_time) / 60
        logger.info("=" * 70)
        if succeeded:
            logger.info("TOÀN BỘ TIẾN TRÌNH CLOUD HOÀN TẤT TRONG: %.1f PHÚT", total_min)
            logger.info("BẠN CÓ THỂ NGẮT / TẮT CLOUD GPU AN TOÀN!")
        else:
            logger.error("TIẾN TRÌNH CLOUD DỪNG DO LỖI SAU %.1f PHÚT — KIỂM TRA LOG TRƯỚC KHI NGẮT GPU!", total_min)
        logger.info("=" * 70)


if __name__ == "__main__":
    main()