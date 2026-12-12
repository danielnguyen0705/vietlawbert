"""
Nạp có mục tiêu tập văn bản VLQA và hàng xóm đồ thị vào Qdrant/Elasticsearch/MongoDB.

Vai trò trong kiến trúc:
- Phục vụ kiểm chứng nhanh trên máy CPU mà không phải nhúng toàn bộ 158k văn bản.
- Tự động đọc `vietlawbench_vlqa.jsonl` từ `configs.paths.BENCHMARK_DIR`, gom tất cả
  các biến thể số hiệu khớp trên Neo4j, kéo thêm hàng xóm quan hệ sạch (tùy chọn),
  chạy `corpus_gate.prime_best_copies()` chọn bản sao tốt nhất, rồi nạp đồng bộ.
- Mặc định ở chế độ RESUME (giữ dữ liệu cũ); chỉ xóa trắng khi truyền `--fresh`.
"""
from __future__ import annotations
import argparse
import json
from collections import defaultdict
from pathlib import Path

from configs.config import config
from configs.global_id import normalize_doc_number
from configs.logging_config import get_subsystem_logger
from configs.paths import BENCHMARK_DIR, RAW_SHARDS_DIR
from neo4j import GraphDatabase
from pipeline.ingest_pipeline import IngestPipelineWorker, _iter_shard_records

logger = get_subsystem_logger("pipeline", "ingest_targeted")

# Chỉ giữ 4 quan hệ dẫn chiếu sạch + 3 quan hệ thời gian (bỏ CAN_CU_BAN_HANH gây phình tập mục tiêu).
BO_TRO = [
    "QUY_DINH_CHI_TIET_HUONG_DAN",
    "HUONG_DAN_AP_DUNG",
    "DAN_CHIEU",
    "GIAI_THICH",
    "THAY_THE",
    "BAI_BO",
    "SUA_DOI_BO_SUNG",
]


def build_target_set(vlqa_jsonl: str, add_neighbors: bool = True, limit_vlqa: int = 0) -> set:
    """Xây tập số hiệu văn bản chuẩn hóa gồm VLQA và (tùy chọn) hàng xóm đồ thị trên Neo4j."""
    vlqa = set()
    with open(vlqa_jsonl, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            for x in json.loads(line).get("ground_truth_doc_numbers", []):
                n = normalize_doc_number(x)
                if n:
                    vlqa.add(n)
    if limit_vlqa and limit_vlqa > 0:
        vlqa = set(sorted(vlqa)[:limit_vlqa])
        logger.info("Giới hạn còn %d doc VLQA (sẽ cộng thêm hàng xóm).", len(vlqa))
    targets = set(vlqa)
    logger.info("Đích VLQA (chuẩn hóa): %d", len(vlqa))
    if add_neighbors:
        driver = GraphDatabase.driver(config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD))
        try:
            with driver.session() as s:
                norm2raw: dict[str, list[str]] = defaultdict(list)
                for r in s.run(
                    "MATCH (x:LawDocument) WHERE x.doc_number IS NOT NULL AND x.doc_number<>'N/A' "
                    "RETURN DISTINCT x.doc_number AS dn"
                ):
                    norm2raw[normalize_doc_number(r["dn"])].append(r["dn"])
                vlqa_raw = [raw for n in vlqa for raw in norm2raw.get(n, [])]
                logger.info("VLQA ∩ Neo4j (số biến thể raw): %d", len(vlqa_raw))
                for r in s.run(
                    "MATCH (a:LawDocument)-[rel:LEGAL_RELATION]-(n:LawDocument) "
                    "WHERE a.doc_number IN $raw AND toUpper(rel.type) IN $bt "
                    "RETURN DISTINCT n.doc_number AS ndn",
                    raw=vlqa_raw,
                    bt=BO_TRO,
                ):
                    if r["ndn"]:
                        nn = normalize_doc_number(r["ndn"])
                        if nn:
                            targets.add(nn)
        finally:
            driver.close()
        logger.info("Sau khi thêm hàng xóm bổ trợ & thời gian: %d doc mục tiêu", len(targets))
    return targets


def main():
    """Điểm vào CLI nạp có mục tiêu cho tập VLQA và hàng xóm đồ thị."""
    ap = argparse.ArgumentParser(description="Nạp có mục tiêu (VLQA + hàng xóm) vào Qdrant/ES")
    ap.add_argument("--vlqa-jsonl", default=str(BENCHMARK_DIR / "vietlawbench_vlqa.jsonl"))
    ap.add_argument("--no-neighbors", action="store_true", help="Chỉ nạp doc đích VLQA, bỏ hàng xóm")
    ap.add_argument("--limit-docs", type=int, default=0, help="Giới hạn số doc mục tiêu (smoke test nhanh); 0 = không giới hạn")
    ap.add_argument("--shard-path", default=str(RAW_SHARDS_DIR))
    ap.add_argument("--fresh", action="store_true", help="WIPE Qdrant/ES/Mongo rồi nạp lại từ đầu. Mặc định = RESUME.")
    args = ap.parse_args()

    targets = build_target_set(args.vlqa_jsonl, add_neighbors=not args.no_neighbors, limit_vlqa=args.limit_docs)

    worker = IngestPipelineWorker(
        model_name_or_path=config.BASE_MODEL_NAME,
        vector_dim=config.QDRANT_VECTOR_DIM,
        batch_size=config.EMBED_BATCH_SIZE,
        device=config.EMBED_DEVICE,
        fresh=args.fresh,
    )
    worker.only_docs = targets

    if args.fresh:
        logger.warning("--fresh: WIPE Qdrant [%s] + ES [%s] + MongoDB rồi nạp lại từ đầu...", config.QDRANT_COLLECTION_NAME, config.ES_INDEX_NAME)
        try:
            worker.qdrant.client.delete_collection(config.QDRANT_COLLECTION_NAME)
        except Exception as e:
            logger.info("Qdrant delete_collection: %s", e)
        worker.qdrant.init_collection(collection_name=config.QDRANT_COLLECTION_NAME, vector_dim=config.QDRANT_VECTOR_DIM)
        try:
            worker.es.client.indices.delete(index=config.ES_INDEX_NAME, ignore_unavailable=True)
        except Exception as e:
            logger.info("ES delete index: %s", e)
        worker.es._ensure_index_and_analyzer()
        if worker.mongo is not None:
            try:
                worker.mongo.wipe()
            except Exception as e:
                logger.info("Mongo wipe: %s", e)
    else:
        logger.info(
            "RESUME (không --fresh): giữ dữ liệu hiện có; doc_exists bỏ qua doc đã nạp. Số điểm Qdrant hiện tại: %d",
            worker.qdrant.count_points(config.QDRANT_COLLECTION_NAME),
        )
        worker.qdrant.init_collection(collection_name=config.QDRANT_COLLECTION_NAME, vector_dim=config.QDRANT_VECTOR_DIM)

    p = Path(args.shard_path)
    if p.is_file():
        files = [p]
    else:
        files = sorted(
            f
            for f in p.glob("*.jsonl*")
            if (f.name.endswith(".jsonl.gz") or f.name.endswith(".jsonl"))
            and not f.name.endswith((".corrupted", ".quarantine.jsonl", ".tmp", ".audit.json"))
        )
    worker.corpus_gate.prime_best_copies(_iter_shard_records(files))
    logger.info("Quét %d shards, chỉ nạp doc thuộc tập mục tiêu...", len(files))
    for f in files:
        worker.process_raw_shard(f)

    logger.info("✓ Nạp có mục tiêu hoàn tất.")


if __name__ == "__main__":
    main()
