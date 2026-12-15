"""
Luồng ETL trung gian nạp dữ liệu từ shard thô vào cụm lưu trữ lai (MongoDB, Elasticsearch, Qdrant).

Vai trò trong kiến trúc:
- Tiền quét toàn kho bằng `CorpusIngestGate` để chọn bản sao chất lượng tốt nhất cho mỗi
  mã văn bản định danh, bóc tách cấu trúc bằng `HybridASTParser`, mã hóa lát cắt MRL
  (mặc định d=256) và ghi đồng bộ Elasticsearch trước Qdrant để tránh lệch kho khi chạy lại.
- Hỗ trợ `--fresh` (xóa trắng CSDL lẫn tệp checkpoint cũ để nạp lại đúng từ đầu) và
  `--no-qdrant` (chạy hoàn toàn trên CPU cho Pha A mà không cần GPU/Qdrant).
"""

from __future__ import annotations

import os
import gc
import json
import gzip
import logging
from configs.logging_config import get_subsystem_logger
import argparse
import uuid
from pathlib import Path
from typing import List, Dict, Any, Optional, Set
from bs4 import BeautifulSoup

import numpy as np
import torch
try:
    max_threads = min(4, os.cpu_count() or 2)
    torch.set_num_threads(max_threads)
except Exception:
    pass

from sentence_transformers import SentenceTransformer

from collections import Counter
from configs.config import config
from configs.global_id import canonical_doc_id, normalize_doc_number, compute_record_doc_id
from configs.paths import RAW_SHARDS_DIR
from preprocess.ast_parser import HybridASTParser
from preprocess.appendix_extract import build_appendix_chunks
from quality.corpus_audit.corpus_gate import CorpusIngestGate
from database.qdrant_client import QdrantClientWrapper
from database.mongo_client import MongoDocStore, build_doc_record
from rag.es_retriever import LegalElasticsearchRetriever

logging.basicConfig(level=logging.INFO, format="%(asctime)s | [%(levelname)s] | %(message)s")
logger = get_subsystem_logger("pipeline", "ingest_pipeline")


def _iter_shard_records(paths: List[Path]):
    """Đọc tuần tự mọi bản ghi JSONL (hỗ trợ .gz) — chỉ text, cho tiền-quét chọn bản tốt nhất của gate."""
    for path in paths:
        is_gzip = path.name.endswith(".gz")
        try:
            opener = gzip.open(path, "rt", encoding="utf-8") if is_gzip else open(path, "r", encoding="utf-8")
            with opener as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        continue
        except Exception as exc:
            logger.warning("Bỏ qua shard không đọc được khi tiền-quét: %s (%s)", path, exc)

CHECKPOINT_FILE = config.STORAGE_ROOT / ".ingest_checkpoint.json"


def load_checkpoint() -> Set[str]:
    """Tải danh sách các tệp Shard đã hoàn tất 100% từ đĩa cứng."""
    if CHECKPOINT_FILE.exists():
        try:
            with open(CHECKPOINT_FILE, "r", encoding="utf-8") as f:
                return set(json.load(f))
        except Exception:
            return set()
    return set()


def save_checkpoint(completed_shards: Set[str]) -> None:
    """Ghi vết checkpoint nguyên tử chống hỏng dữ liệu khi sập nguồn."""
    try:
        temp_file = CHECKPOINT_FILE.with_suffix(".tmp")
        with open(temp_file, "w", encoding="utf-8") as f:
            json.dump(list(completed_shards), f, ensure_ascii=False, indent=2)
        temp_file.replace(CHECKPOINT_FILE)
    except Exception as exc:
        logger.warning("Không thể ghi checkpoint: %s", exc)


def resolve_safe_device(device_param: Optional[str] = None) -> str:
    target = (device_param or getattr(config, "EMBED_DEVICE", "cpu")).strip().lower()
    if target == "cuda":
        if not torch.cuda.is_available():
            return "cpu"
        try:
            major, _ = torch.cuda.get_device_capability(0)
            if major < 7:
                logger.warning("GPU phát hiện Compute Capability %d.x < 7.0 (sm_70). Lùi về [cpu].", major)
                return "cpu"
        except Exception:
            return "cpu"
    return target


class IngestPipelineWorker:
    def __init__(
        self,
        qdrant_host: Optional[str] = None,
        qdrant_port: Optional[int] = None,
        es_host: Optional[str] = None,
        model_name_or_path: Optional[str] = None,
        vector_dim: Optional[int] = None,
        batch_size: Optional[int] = None,
        device: Optional[str] = None,
        no_qdrant: bool = False,
        only_qdrant: bool = False,
        fresh: bool = False,
    ):
        # no_qdrant: nạp ES + Mongo + (graph đọc shard riêng), BỎ embed + Qdrant → chạy được không cần GPU (Pha A local).
        self.no_qdrant = no_qdrant
        # only_qdrant: chỉ embed + nạp Qdrant (dùng khi ES/Mongo/Neo4j đã đủ 100%).
        self.only_qdrant = only_qdrant
        # fresh: collection vừa WIPE → trùng-trong-run đã do corpus_gate chặn, KHỎI cần doc_exists (bỏ ~N round-trip mạng/văn bản).
        self.fresh = fresh
        self.qdrant_host = qdrant_host or config.QDRANT_HOST
        self.qdrant_port = qdrant_port or config.QDRANT_PORT
        self.es_host = es_host or config.ES_HOST
        self.model_name = model_name_or_path or config.BASE_MODEL_NAME
        self.vector_dim = vector_dim or config.QDRANT_VECTOR_DIM
        self.batch_size = batch_size or config.EMBED_BATCH_SIZE

        self.parser = HybridASTParser()
        self.corpus_gate = CorpusIngestGate()
        if self.no_qdrant:
            self.qdrant = None
        else:
            self.qdrant = QdrantClientWrapper(host=self.qdrant_host, port=self.qdrant_port)
            try:
                self.qdrant.init_collection(collection_name=config.QDRANT_COLLECTION_NAME, vector_dim=self.vector_dim)
            except Exception as init_err:
                logger.warning("Sử dụng collection Qdrant hiện có: %s", init_err)

        self.es = None if self.only_qdrant else LegalElasticsearchRetriever(hosts=[self.es_host], index_name=config.ES_INDEX_NAME)

        # Document Store (toàn văn + metadata). Chịu lỗi: Mongo chết thì bỏ qua, không chặn nạp vector.
        if self.only_qdrant:
            self.mongo = None
        else:
            try:
                self.mongo: Optional[MongoDocStore] = MongoDocStore()
            except Exception as mongo_err:
                logger.warning("Không kết nối được MongoDB (%s) — bỏ qua Document Store.", str(mongo_err)[:120])
                self.mongo = None

        self.device = resolve_safe_device(device)
        if self.no_qdrant:
            self.encoder = None
            logger.info("--no-qdrant: BỎ embed + Qdrant (chỉ nạp ES + Mongo) — không cần GPU.")
            return
        logger.info("Đang nạp mô hình %s trên [%s]...", self.model_name, self.device)
        st_kwargs: Dict[str, Any] = {}
        if self.device == "cuda":
            try:
                torch.set_float32_matmul_precision("high")
                _dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                st_kwargs["model_kwargs"] = {"torch_dtype": _dtype}
                logger.info("Bật suy luận tăng tốc Tensor Core (%s) trên GPU.", _dtype)
            except Exception:
                pass
        try:
            self.encoder = SentenceTransformer(self.model_name, device=self.device, **st_kwargs)
        except TypeError:
            self.encoder = SentenceTransformer(self.model_name, device=self.device)
        try:
            _msq = int(getattr(config, "EMBED_MAX_SEQ", 512))
            if _msq > 0:
                self.encoder.max_seq_length = _msq
            logger.info("Đặt max_seq_length=%d cho encoder (batch_size=%d).", self.encoder.max_seq_length, self.batch_size)
        except Exception:
            pass

    def _extract_clean_text_fallback(self, doc_record: Dict[str, Any]) -> str:
        text = doc_record.get("full_text") or doc_record.get("text") or ""
        if text and len(str(text).strip()) > 50:
            return str(text).strip()

        html_raw = doc_record.get("html_raw") or ""
        if html_raw:
            try:
                soup = BeautifulSoup(html_raw, "html.parser")
                for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "iframe"]):
                    tag.decompose()
                clean_text = soup.get_text("\n", strip=True)
                del soup
                if len(clean_text) > 50:
                    return clean_text
            except Exception as exc:
                logger.debug("Lỗi giải mã HTML thô: %s", exc)

        html_path = doc_record.get("html_path")
        if html_path and Path(html_path).exists():
            try:
                with open(html_path, "r", encoding="utf-8", errors="ignore") as hf:
                    raw_from_file = hf.read()
                    if raw_from_file:
                        soup = BeautifulSoup(raw_from_file, "html.parser")
                        for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "iframe"]):
                            tag.decompose()
                        clean_text = soup.get_text("\n", strip=True)
                        del soup
                        if len(clean_text) > 50:
                            return clean_text
            except Exception as exc:
                logger.debug("Lỗi đọc tệp html_path %s: %s", html_path, exc)

        return ""

    @staticmethod
    def _parse_safe_status(doc_record: Dict[str, Any], meta_detail: Dict[str, Any], meta_api: Dict[str, Any]) -> str:
        if doc_record.get("status"):
            return str(doc_record["status"])

        eff_detail = meta_detail.get("effStatus")
        if isinstance(eff_detail, dict):
            return str(eff_detail.get("name") or "Còn hiệu lực")
        if isinstance(eff_detail, (int, str)) and str(eff_detail).strip():
            return "Còn hiệu lực" if str(eff_detail) == "1" else "Hết hiệu lực"

        eff_api = meta_api.get("effStatus")
        if isinstance(eff_api, dict):
            return str(eff_api.get("name") or "Còn hiệu lực")
        if isinstance(eff_api, (int, str)) and str(eff_api).strip():
            return "Còn hiệu lực" if str(eff_api) == "1" else "Hết hiệu lực"

        return "Còn hiệu lực"

    def process_raw_shard(self, shard_file_path: str | Path) -> int:
        path = Path(shard_file_path)
        if not path.exists():
            logger.error("Không tìm thấy tệp shard: %s", path)
            return 0

        logger.info("Xử lý Shard dữ liệu: %s...", path.name)
        is_gzip = "".join(path.suffixes).endswith(".gz") or path.name.endswith(".gz")

        chunk_buffer: List[Dict[str, Any]] = []
        total_chunks_in_shard = 0
        docs_count = 0
        skipped_existing_docs = 0
        gate_rejected_docs = 0
        shard_reject_reasons: Counter = Counter()

        try:
            opener = gzip.open(path, "rt", encoding="utf-8") if is_gzip else open(path, "r", encoding="utf-8")
            with opener as f:
                for line_idx, line in enumerate(f, start=1):
                    clean_line = line.strip()
                    if not clean_line:
                        continue

                    try:
                        doc_record = json.loads(clean_line)
                    except json.JSONDecodeError:
                        continue

                    meta_detail = doc_record.get("metadata_detail") or {}
                    meta_api = doc_record.get("metadata_api") or {}
                    doc_number = str(
                        doc_record.get("doc_number")
                        or meta_detail.get("docNum")
                        or meta_api.get("docNum")
                        or "N/A"
                    )
                    _crawler_id = str(doc_record.get("doc_id") or doc_record.get("item_id") or f"doc_{line_idx}")
                    # KHÓA TOÀN CỤC: doc_id tất định từ bản ghi (có version cho VBHN; DÙNG CHUNG với build_graph).
                    doc_id = compute_record_doc_id(doc_record) or _crawler_id

                    # Nạp CÓ MỤC TIÊU: chỉ giữ doc nằm trong tập mục tiêu (nếu được set).
                    if getattr(self, "only_docs", None) is not None and normalize_doc_number(doc_number) not in self.only_docs:
                        continue

                    # BA CỔNG CHẶN RÁC MUST + KHỬ TRÙNG ĐỊNH DANH TRƯỚC KHI NHÚNG (CLAUDE.md §C.6-7, §E):
                    # Chặn CONTAMINATED, HTML rỗng, OCR_PENDING, dưới ngưỡng tiếng Việt (<0.05) và bản trùng.
                    if hasattr(self, "corpus_gate") and self.corpus_gate is not None:
                        should_ingest, eff_id, gate_reason = self.corpus_gate.check_and_register(doc_record)
                        if not should_ingest:
                            if gate_reason == "duplicate_in_run":
                                skipped_existing_docs += 1
                            else:
                                gate_rejected_docs += 1
                                shard_reject_reasons[gate_reason] += 1
                            continue
                        if eff_id:
                            doc_id = eff_id

                    if not self.no_qdrant and not self.fresh and self.qdrant.doc_exists(doc_id):
                        skipped_existing_docs += 1
                        continue

                    raw_text = self._extract_clean_text_fallback(doc_record)
                    if not raw_text:
                        continue
                    title = str(
                        doc_record.get("title")
                        or meta_detail.get("title")
                        or meta_api.get("title")
                        or "Văn bản pháp luật"
                    )
                    effective_date = str(
                        doc_record.get("effective_date")
                        or meta_detail.get("effFrom")
                        or meta_api.get("effFrom")
                        or "Chưa xác định"
                    )
                    status_raw = self._parse_safe_status(doc_record, meta_detail, meta_api)
                    org = str(
                        doc_record.get("co_quan")
                        or meta_detail.get("agencyName")
                        or meta_api.get("agencyName")
                        or "N/A"
                    )

                    metadata = {
                        "doc_id": doc_id,
                        "doc_number": doc_number,
                        "title": title,
                        "effective_date": effective_date,
                        "status": status_raw,
                        "co_quan": org,
                    }

                    # Document Store: 1 record/văn bản = toàn văn + metadata (gồm người ký) theo doc_id.
                    if self.mongo is not None:
                        try:
                            self.mongo.upsert_doc(build_doc_record(doc_record, doc_id, raw_text))
                        except Exception as mex:
                            logger.warning("Bỏ qua lỗi nạp Mongo doc %s: %s", doc_id, str(mex)[:120])

                    try:
                        ast_chunks = self.parser.parse_document(raw_text, metadata)
                    except Exception as parse_err:
                        logger.warning("Bỏ qua lỗi AST doc %s: %s", doc_id, parse_err)
                        continue

                    for ch in ast_chunks:
                        ch_id = str(ch.get("chunk_id") or ch.get("metadata", {}).get("chunk_id") or str(uuid.uuid4()))
                        ch["chunk_id"] = ch_id
                        ch["doc_id"] = doc_id
                        ch["doc_number"] = doc_number

                    chunk_buffer.extend(ast_chunks)

                    # Phụ lục (chỉ khi bản ghi có zip đính kèm): nhúng dạng chunk CON của văn bản cha,
                    # đã khử trùng đoạn. Không có zip → no-op, giữ nguyên luồng hiện tại.
                    appendix_zip = doc_record.get("appendix_zip_path")
                    if appendix_zip and Path(appendix_zip).exists():
                        try:
                            ap_chunks, ap_stats = build_appendix_chunks(appendix_zip, doc_id, metadata)
                            chunk_buffer.extend(ap_chunks)
                            logger.info("Phụ lục %s: +%d chunk con (đoạn duy nhất %s).",
                                        doc_id, len(ap_chunks), ap_stats.get("unique_ratio"))
                        except Exception as ap_err:
                            logger.warning("Bỏ qua lỗi phụ lục doc %s: %s", doc_id, ap_err)

                    docs_count += 1

                    # Gom lô lớn (>=8192 chunk) để SentenceTransformer sắp xếp theo độ dài token (giảm tối đa padding)
                    # và giảm mạnh số lượt gọi HTTP sang Elasticsearch/Qdrant.
                    flush_threshold = max(self.batch_size * 32, 8192)
                    if len(chunk_buffer) >= flush_threshold:
                        self._flush_chunks_to_storage(chunk_buffer)
                        total_chunks_in_shard += len(chunk_buffer)
                        chunk_buffer.clear()

            if chunk_buffer:
                self._flush_chunks_to_storage(chunk_buffer)
                total_chunks_in_shard += len(chunk_buffer)
                chunk_buffer.clear()

        except Exception as read_err:
            # Lỗi (vd CUDA OOM khi embed) -> KHÔNG đánh dấu shard hoàn tất để lần sau nạp lại,
            # tránh mất văn bản âm thầm. Trả None = thất bại (phân biệt với 0 chunk hợp lệ).
            logger.error("Lỗi xử lý shard %s: %s. KHÔNG đánh dấu hoàn tất (sẽ nạp lại).", path.name, read_err)
            return None

        gc.collect()
        logger.info(
            "✓ Hoàn tất Shard %s: Đã nạp %d văn bản mới (%d chunks) | Bỏ qua %d trùng | Chặn cổng rác %d (%s).",
            path.name,
            docs_count,
            total_chunks_in_shard,
            skipped_existing_docs,
            gate_rejected_docs,
            dict(shard_reject_reasons),
        )
        return total_chunks_in_shard

    def _flush_chunks_to_storage(self, chunks: List[Dict[str, Any]]) -> None:
        if not chunks:
            return

        embeddings = None
        if not self.no_qdrant:
            texts = [c.get("text") or c.get("content") or "" for c in chunks]
            with torch.inference_mode():
                embeddings = self.encoder.encode(
                    texts,
                    batch_size=min(len(texts), self.batch_size),
                    show_progress_bar=False,
                    normalize_embeddings=True,
                )
            embeddings = np.asarray(embeddings, dtype=np.float32)

        qdrant_payloads = []
        for i, chunk in enumerate(chunks):
            status_str = str(chunk.get("metadata", {}).get("status", ""))
            chunk["is_effective"] = ("hết hiệu lực" not in status_str.lower())
            chunk_content = chunk.get("content") or chunk.get("text", "")
            chunk["content"] = chunk_content
            chunk["text"] = chunk_content
            if not self.no_qdrant:
                chunk_copy = dict(chunk)
                chunk_copy["embedding"] = embeddings[i][: self.vector_dim].tolist()
                qdrant_payloads.append(chunk_copy)

        # Nạp Elasticsearch trước Qdrant để nếu ES lỗi, doc_exists trên Qdrant không bị lệch khi chạy lại.
        if self.es is not None:
            try:
                self.es.bulk_index_chunks(chunks)
            except Exception as es_err:
                logger.error("Ngoại lệ khi nạp Elasticsearch: %s", es_err)
                raise es_err

        if not self.no_qdrant:
            upserted = self.qdrant.upsert_batch(
                records=qdrant_payloads,
                collection_name=config.QDRANT_COLLECTION_NAME,
                batch_size=getattr(self, "upsert_batch_size", 128),
            )
            if upserted == 0 and len(qdrant_payloads) > 0:
                raise RuntimeError("Qdrant nạp thất bại toàn bộ batch. Dừng tiến trình để tránh lệch pha dữ liệu!")

        del qdrant_payloads, embeddings


def main():
    parser = argparse.ArgumentParser(description="Chạy luồng trung gian nạp dữ liệu từ Shards vào CSDL")
    parser.add_argument("--shard-path", default=str(RAW_SHARDS_DIR), help="Đường dẫn thư mục Shard")
    parser.add_argument("--model-name", default=config.BASE_MODEL_NAME, help="Tên backbone encoder")
    parser.add_argument("--dim", type=int, default=config.QDRANT_VECTOR_DIM, help="Số chiều vector (256)")
    parser.add_argument("--batch-size", type=int, default=config.EMBED_BATCH_SIZE, help="Kích thước mini-batch")
    parser.add_argument("--device", default=config.EMBED_DEVICE, help="Thiết bị tính toán (cpu/cuda)")
    parser.add_argument("--fresh", action="store_true", help="WIPE Qdrant/ES rồi nạp lại từ đầu (dựng sạch canonical)")
    parser.add_argument("--no-qdrant", action="store_true", help="BỎ embed + Qdrant, chỉ nạp ES + Mongo (Pha A local, không cần GPU)")
    parser.add_argument("--only-qdrant", action="store_true", help="Chỉ embed + nạp Qdrant, bỏ qua ES/Mongo (khi ES/Mongo đã có đủ)")
    parser.add_argument("--skip-existing-check", action="store_true", help="Bỏ kiểm tra doc_exists (dùng cho nạp song song vào kho vừa xóa trắng)")
    parser.add_argument("--shard-mod", type=int, default=1, help="Chia shard cho N tiến trình song song (mặc định 1)")
    parser.add_argument("--shard-rem", type=int, default=0, help="Chỉ số tiến trình [0..shard-mod-1]")
    parser.add_argument("--upsert-batch-size", type=int, default=128, help="Số điểm mỗi gói upsert Qdrant")
    args = parser.parse_args()

    worker = IngestPipelineWorker(
        model_name_or_path=args.model_name,
        vector_dim=args.dim,
        batch_size=args.batch_size,
        device=args.device,
        no_qdrant=args.no_qdrant,
        only_qdrant=args.only_qdrant,
        fresh=(args.fresh or args.skip_existing_check),
    )
    worker.upsert_batch_size = max(32, int(args.upsert_batch_size))

    if args.fresh:
        logger.warning(
            "--fresh: WIPE %s%s và xóa checkpoint cũ trước khi nạp lại từ đầu...",
            "" if args.no_qdrant else f"Qdrant [{config.QDRANT_COLLECTION_NAME}] ",
            "" if args.only_qdrant else f"+ ES [{config.ES_INDEX_NAME}]",
        )
        if not args.no_qdrant and worker.qdrant is not None:
            try:
                worker.qdrant.client.delete_collection(config.QDRANT_COLLECTION_NAME)
            except Exception as e:
                logger.info("Qdrant delete: %s", e)
            worker.qdrant.init_collection(collection_name=config.QDRANT_COLLECTION_NAME, vector_dim=args.dim)
        if not args.only_qdrant and worker.es is not None:
            try:
                worker.es.client.indices.delete(index=config.ES_INDEX_NAME, ignore_unavailable=True)
            except Exception as e:
                logger.info("ES delete: %s", e)
            worker.es._ensure_index_and_analyzer()
        if not args.only_qdrant and worker.mongo is not None:
            try:
                worker.mongo.wipe()
            except Exception as e:
                logger.info("Mongo wipe: %s", e)
        # Bắt buộc xóa checkpoint cũ khi --fresh, nếu không vòng lặp phía dưới sẽ bỏ qua mọi shard và để kho rỗng.
        if CHECKPOINT_FILE.exists():
            try:
                CHECKPOINT_FILE.unlink()
            except Exception as e:
                logger.warning("Không xóa được checkpoint cũ %s: %s", CHECKPOINT_FILE, e)

    completed_shards = set() if args.fresh else load_checkpoint()
    p = Path(args.shard_path)

    if p.is_dir():
        all_candidates = sorted(list(p.glob("*.jsonl*")))
        files = [
            f for f in all_candidates
            if (f.name.endswith(".jsonl.gz") or f.name.endswith(".jsonl"))
            and not f.name.endswith(".corrupted")
            and not f.name.endswith(".quarantine.jsonl")
            and not f.name.endswith(".tmp")
            and not f.name.endswith(".audit.json")
        ]
        logger.info("Tìm thấy %d shards hợp lệ trong %s (Đã nạp trước đó: %d).", len(files), p, len(completed_shards))
        # Tiền-quét toàn kho (chỉ text, không nhúng) để gate chọn bản sao NGUỒN TỐT NHẤT mỗi văn bản,
        # không phải bản xuất hiện trước — đồng bộ với gate offline. Quét trên TOÀN BỘ files kể cả đã nạp.
        n_winners = worker.corpus_gate.prime_best_copies(_iter_shard_records(files))
        logger.info("Tiền-quét gate: đã chọn bản tốt nhất cho %d văn bản định danh duy nhất.", n_winners)
        mod_n = max(1, int(args.shard_mod))
        rem_n = int(args.shard_rem) % mod_n
        my_files = [f for idx_f, f in enumerate(files) if idx_f % mod_n == rem_n]
        if mod_n > 1:
            logger.info("Chế độ song song %d/%d: phụ trách %d/%d shards.", rem_n + 1, mod_n, len(my_files), len(files))
        for f in my_files:
            if f.name in completed_shards:
                logger.info("[CHECKPOINT SKIP] Bỏ qua Shard đã nạp thành công: %s", f.name)
                continue
            res = worker.process_raw_shard(f)
            if res is None:   # shard lỗi (OOM...) -> KHÔNG checkpoint, lần sau nạp lại
                continue
            if mod_n == 1:
                completed_shards.add(f.name)
                save_checkpoint(completed_shards)
    else:
        worker.corpus_gate.prime_best_copies(_iter_shard_records([p]))
        worker.process_raw_shard(p)


if __name__ == "__main__":
    main()