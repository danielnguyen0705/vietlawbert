"""
Động cơ truy xuất lai kết hợp đồ thị pháp lý và toán tử hiệu lực thời gian (Kiến trúc v4).

Kiến trúc xử lý truy vấn theo 4 tầng nối tiếp:
1. Tầng 1 (Hybrid Recall): Kết hợp tìm kiếm ngữ nghĩa MRL d=256 trên Qdrant và
   tìm kiếm từ khóa BM25 trên Elasticsearch qua công thức RRF (k=60). Mặc định
   tắt bộ lọc cứng `must_be_effective=False` để không đánh rơi các văn bản gốc
   đã hết hiệu lực nhưng vẫn là mỏ neo câu hỏi hoặc cần truy vết thay thế.
2. Tầng 2 (Anchor Purification): Khi cấu hình Cross-Encoder (ví dụ bge-reranker-v2-m3),
   tái xếp hạng ngay tập ứng viên Tầng 1 (Top-50) trước khi mở rộng đồ thị, giúp
   chọn đúng mỏ neo A ở đầu bảng.
3. Tầng 3A (Clean Typed Reference Graph Expansion): Chỉ duyệt 5 quan hệ dẫn chiếu
   và sửa đổi sạch (`QUY_DINH_CHI_TIET_HUONG_DAN`, `HUONG_DAN_AP_DUNG`,
   `DAN_CHIEU`, `GIAI_THICH`, `SUA_DOI_BO_SUNG`), loại bỏ hoàn toàn cạnh hub
   `CAN_CU_BAN_HANH` và lọc bậc nút cao ngay trong Cypher. Ứng viên từ văn bản
   lân cận B (tối đa 1 chunk tốt nhất/văn bản) được chấm Cross-Encoder công bằng
   trên đúng đầu vào `[query, chunk]` như Tầng 2 kèm tự hiệu chuẩn thang Sigmoid
   `[0, 1]` so với thang logit (hoặc Weighted-RRF khi chạy ablation).
4. Tầng 3B (Deterministic Temporal Operator): Tra cứu theo lô các quan hệ thời gian
   (`THAY_THE`, `BAI_BO`, `SUA_DOI_BO_SUNG`) trên Neo4j để gắn cảnh báo hiệu lực
   lên toàn bộ cửa sổ ứng viên cũ A và chủ động đưa tối đa 3 văn bản thay thế B
   liên quan từ Top-5 mỏ neo vào ngay dưới mỏ neo A mà không phá vỡ hạng #1.

Liên kết trực tiếp với các mô-đun trong hệ thống:
- Đầu vào dữ liệu: `database/qdrant_client.py`, `rag/es_retriever.py`,
  `database/neo4j_client.py`, `database/cypher_templates.py`, `configs/config.py`.
- Đầu ra phục vụ: `rag/generator.py` (tầng tạo sinh RAG), `benchmark/evaluate_rqs.py`,
  `benchmark/evaluate_rrf.py`, `benchmark/rerank_gate.py`, `mcp_servers/legal_retrieval_mcp.py`.

Cơ chế dự phòng (fail-soft): nếu Neo4j không kết nối được hoặc kho thiếu dữ liệu
đồ thị, hệ thống tự động bỏ qua Tầng 3 và trả về kết quả Tầng 1–2 bình thường.
"""

from __future__ import annotations

import inspect
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from configs.config import config
from configs.logging_config import get_subsystem_logger
from configs.paths import ARTIFACTS_DIR, ROOT_DIR

logger = get_subsystem_logger("rag", "retriever")


def load_cross_encoder(name: str):
    """Nạp mô hình Cross-Encoder (ví dụ 'BAAI/bge-reranker-v2-m3') để tái xếp hạng Top-N."""
    import torch
    from sentence_transformers import CrossEncoder

    logger.info("Nạp Cross-Encoder rerank: %s", name)
    kwargs: Dict[str, Any] = {"max_length": 1024}
    if torch.cuda.is_available():
        # BFloat16 + giới hạn 1024 token tránh tràn VRAM SDPA trên các điều luật dài (BGE-M3 hỗ trợ tới 8192)
        kwargs["model_kwargs"] = {"dtype": torch.bfloat16}
    return CrossEncoder(name, **kwargs)


def _predict_ce(reranker: Any, pairs: List[List[str]], batch_size: int = 8):
    """Gọi Cross-Encoder theo lô nhỏ tránh OOM, tương thích ngược với mock reranker trong unit test."""
    try:
        return reranker.predict(pairs, batch_size=batch_size, show_progress_bar=False)
    except TypeError:
        return reranker.predict(pairs)


def resolve_reranker(reranker_model, config_name: str = "", loader=load_cross_encoder):
    """Quy đổi tham số reranker thành đối tượng sẵn sàng dự đoán.

    - Nếu truyền chuỗi tên mô hình khác rỗng: nạp mô hình qua `loader`.
    - Nếu truyền chuỗi rỗng `""`: tắt chủ động reranker (trả về `None`, không rơi về config).
    - Nếu truyền `None` nhưng `config_name` có giá trị: nạp theo cấu hình.
    - Ngược lại (đối tượng mock hoặc mô hình đã khởi tạo): giữ nguyên.
    """
    if isinstance(reranker_model, str):
        cleaned = reranker_model.strip()
        return loader(cleaned) if cleaned else None
    if reranker_model is None and config_name:
        return loader(config_name)
    return reranker_model


def _resolve_model_source(name: str) -> str:
    """Phân giải nguồn mô hình độc lập thư mục làm việc hiện tại (cross-platform).

    - Mã mô hình HuggingFace Hub không có trên ổ đĩa cục bộ được giữ nguyên để
      tải hoặc đọc từ cache.
    - Đường dẫn checkpoint cục bộ được neo về `ROOT_DIR` hoặc `ROOT_DIR/outputs`
      nhằm tránh lỗi không tìm thấy tệp khi chạy test từ thư mục con.
    """
    if not name:
        return name
    cand = Path(name)
    try:
        if cand.exists():
            return str(cand.resolve())
    except OSError:
        pass
    rel = name[2:] if name.startswith("./") else name
    for base in (Path(ROOT_DIR), Path(ROOT_DIR) / "outputs"):
        anchored = base / rel
        if anchored.exists():
            return str(anchored.resolve())
    return name


def _chunk_text(item: Dict[str, Any]) -> str:
    """Trích nội dung văn bản của chunk với các khóa tương thích ngược."""
    return str(item.get("content") or item.get("text") or "")


def _chunk_id(item: Dict[str, Any]) -> str:
    """Trích mã định danh duy nhất của chunk."""
    return str(item.get("chunk_id") or item.get("id") or "")


def _doc_number(item: Dict[str, Any]) -> str:
    """Trích số hiệu văn bản từ payload chunk."""
    return str(item.get("doc_number") or item.get("doc_no") or "").strip()


def _extract_clean_snippet(item: Dict[str, Any], max_chars: int = 180) -> str:
    """Bỏ đầu mục `[META] ...` để đoạn trích cầu nối mang nội dung điều khoản thực sự cho Cross-Encoder."""
    txt = _chunk_text(item)
    if "[CONTENT]" in txt:
        head_part, content_part = txt.split("[CONTENT]", 1)
        hier = ""
        if "[HIERARCHY]" in head_part:
            hier = head_part.split("[HIERARCHY]", 1)[1].strip()
        clean = f"{hier} — {content_part.strip()}" if hier else content_part.strip()
    elif "[HIERARCHY]" in txt:
        clean = txt.split("[HIERARCHY]", 1)[1].strip()
    else:
        clean = txt
    return " ".join(clean.split())[:max_chars]


class LegalHybridRetriever:
    """Động cơ truy xuất lai pháp lý hỗ trợ đầy đủ cấu hình thực nghiệm ablation."""

    # 5 quan hệ dẫn chiếu / hướng dẫn / sửa đổi thuần túy cho Tầng 3A (duyệt 2 chiều A <-> B).
    # Đã loại bỏ CAN_CU_BAN_HANH (nhiễu hub >70% đồ thị); giữ SUA_DOI_BO_SUNG để không mù chiều B -> A.
    REFERENCE_RELATIONS: Tuple[str, ...] = (
        "QUY_DINH_CHI_TIET_HUONG_DAN",
        "HUONG_DAN_AP_DUNG",
        "DAN_CHIEU",
        "GIAI_THICH",
        "SUA_DOI_BO_SUNG",
    )

    # Giữ tên cũ làm bí danh để các module ngoài tham chiếu không bị gãy.
    BO_TRO_RELATIONS = set(REFERENCE_RELATIONS)

    # 3 quan hệ hiệu lực thời gian xử lý tất định ở Tầng 3B.
    TEMPORAL_RELATIONS: Tuple[str, ...] = (
        "THAY_THE",
        "BAI_BO",
        "SUA_DOI_BO_SUNG",
    )

    # Nhãn hiển thị ngắn gọn cho từng quan hệ hiệu lực.
    _TEMPORAL_LABEL = {
        "THAY_THE": "ĐÃ BỊ THAY THẾ BỞI",
        "BAI_BO": "ĐÃ BỊ BÃI BỎ BỞI",
        "SUA_DOI_BO_SUNG": "ĐƯỢC SỬA ĐỔI, BỔ SUNG BỞI",
    }

    def __init__(
        self,
        qdrant_wrapper=None,
        es_client=None,
        es_retriever=None,
        encoder_model=None,
        reranker_model=None,
        graph_embeddings_cache: Optional[Dict[str, np.ndarray]] = None,
        alpha_graph: Optional[float] = None,
        vector_dim: Optional[int] = None,
        neo4j_driver=None,
    ):
        self.vector_dim = vector_dim or getattr(config, "QDRANT_VECTOR_DIM", 256)

        # 1. Liên kết Qdrant Vector Engine
        if qdrant_wrapper is not None:
            self.qdrant = qdrant_wrapper
        else:
            from database.qdrant_client import QdrantClientWrapper

            self.qdrant = QdrantClientWrapper(
                host=config.QDRANT_HOST,
                port=config.QDRANT_PORT,
            )

        # 2. Liên kết Elasticsearch (chấp nhận cả client thô lẫn wrapper chuẩn hóa)
        chosen_es = es_client or es_retriever
        if chosen_es is not None:
            if hasattr(chosen_es, "client"):
                self._es_wrapper = chosen_es
                self.es = chosen_es.client
            else:
                self.es = chosen_es
                self._es_wrapper = None
        else:
            from rag.es_retriever import LegalElasticsearchRetriever

            self._es_wrapper = LegalElasticsearchRetriever(
                hosts=[config.ES_HOST],
                index_name=config.ES_INDEX_NAME,
            )
            self.es = self._es_wrapper.client

        # 3. Nạp Backbone Encoder
        if encoder_model is not None:
            self.encoder = encoder_model
        else:
            from sentence_transformers import SentenceTransformer

            self.encoder = SentenceTransformer(
                _resolve_model_source(config.BASE_MODEL_NAME),
                device=config.EMBED_DEVICE,
            )

        try:
            _msq = int(getattr(config, "EMBED_MAX_SEQ", 0))
            if _msq > 0:
                self.encoder.max_seq_length = _msq
        except Exception:
            pass

        self.reranker = resolve_reranker(reranker_model, getattr(config, "RERANKER_MODEL", ""))
        self.alpha = alpha_graph if alpha_graph is not None else getattr(config, "GRAPH_ALPHA", 0.2)

        # Cho phép tiêm sẵn neo4j_driver trong kiểm thử đơn vị mà không cần kết nối thật.
        self._neo4j_driver = neo4j_driver

        # 4. Chuẩn bị nạp lười (lazy load) cache vector đồ thị 128d cho nhánh cosine cũ (ablation)
        self._graph_emb_file = Path(ARTIFACTS_DIR) / "graph_embeddings_128d.parquet"
        self._graph_cache_loaded = False

        if graph_embeddings_cache is not None:
            self.graph_cache = graph_embeddings_cache
            self._graph_cache_loaded = True
        else:
            self.graph_cache = {}

        logger.info(
            "LegalHybridRetriever sẵn sàng: Alpha=%.2f | VectorDim=%d | Reranker=%s | Qdrant=[%s] | ES=[%s]",
            self.alpha,
            self.vector_dim,
            type(self.reranker).__name__ if self.reranker is not None else "None",
            config.QDRANT_COLLECTION_NAME,
            config.ES_INDEX_NAME,
        )

    @staticmethod
    def _graph_key(cid: str) -> str:
        """Chuẩn hóa chunk_id cấp khoản về cấp điều ({doc}_art_N) để tra graph_cache."""
        m = re.match(r"^(.*_art_\d+)", cid)
        if m:
            return m.group(1)
        return re.split(r"_(?:art|preamble)_", cid, maxsplit=1)[0]

    @staticmethod
    def _resolve_must_be_effective(must_be_effective: Optional[bool]) -> bool:
        """Lấy giá trị bộ lọc hiệu lực từ tham số truyền vào hoặc cấu hình mặc định."""
        if must_be_effective is not None:
            return bool(must_be_effective)
        return bool(getattr(config, "MUST_BE_EFFECTIVE", False))

    def _ensure_graph_cache(self) -> None:
        """Nạp lười bảng vector đồ thị 128d theo mảng NumPy một lần khi cần dùng."""
        if self._graph_cache_loaded:
            return

        if self._graph_emb_file.exists():
            try:
                logger.info(
                    "Đang nạp cache vector đồ thị 128d từ %s...",
                    self._graph_emb_file.name,
                )
                df_emb = pd.read_parquet(self._graph_emb_file, columns=["chunk_id", "graph_embedding"])
                chunk_ids = df_emb["chunk_id"].astype(str).values
                raw_mat = np.array(df_emb["graph_embedding"].tolist(), dtype=np.float32)
                norms = np.linalg.norm(raw_mat, axis=1, keepdims=True) + 1e-9
                norm_mat = raw_mat / norms
                self.graph_cache = dict(zip(chunk_ids, norm_mat))
                self._graph_cache_loaded = True
                logger.info("Đã nạp %d vector đồ thị vào cache truy xuất.", len(self.graph_cache))
            except Exception as exc:
                logger.warning("Không thể nạp tệp vector đồ thị: %s", exc)
                self._graph_cache_loaded = True
        else:
            self._graph_cache_loaded = True

    def _encode_query(self, query: str) -> List[float]:
        """Mã hóa câu hỏi một lần, cắt lát MRL d=vector_dim và chuẩn hóa L2."""
        try:
            raw_emb = self.encoder.encode([query], show_progress_bar=False, normalize_embeddings=False)[0]
        except TypeError:
            # Tương thích các encoder giả lập trong unit test không khai báo đủ kwargs.
            raw_emb = self.encoder.encode([query])[0]
        arr = np.asarray(raw_emb, dtype=np.float32)
        sub_vec = arr[: self.vector_dim]
        norm = float(np.linalg.norm(sub_vec))
        return (sub_vec / (norm + 1e-9)).tolist()

    def _search_dense(
        self,
        query: str,
        top_k: int = 50,
        must_be_effective: Optional[bool] = None,
        query_vec: Optional[List[float]] = None,
    ) -> List[Dict[str, Any]]:
        """Truy vấn ngữ nghĩa trên toàn bộ kho Qdrant ở lát cắt MRL hiện hành."""
        eff = self._resolve_must_be_effective(must_be_effective)
        q_vec = query_vec if query_vec is not None else self._encode_query(query)

        try:
            return self.qdrant.search_dense(
                query_vector=q_vec,
                collection_name=config.QDRANT_COLLECTION_NAME,
                top_k=top_k,
                must_be_effective=eff,
            )
        except Exception as exc:
            logger.error("Lỗi truy vấn Qdrant Dense: %s", exc)
            return []

    def _search_dense_in_docs(
        self,
        query: str,
        doc_numbers: Sequence[str],
        top_k: int = 20,
        must_be_effective: Optional[bool] = None,
        query_vec: Optional[List[float]] = None,
    ) -> List[Dict[str, Any]]:
        """Tìm kiếm ngữ nghĩa trong tập số hiệu văn bản mục tiêu bằng bộ lọc Qdrant payload.

        Nếu wrapper Qdrant cũ (hoặc mock) chưa hỗ trợ tham số `doc_numbers`, hàm tự
        động bỏ qua an toàn thay vì gây lỗi pipeline.
        """
        clean_docs = [str(d).strip() for d in doc_numbers if d and str(d).strip()]
        if not clean_docs:
            return []

        try:
            sig = inspect.signature(self.qdrant.search_dense)
            supports_doc_filter = (
                "doc_numbers" in sig.parameters
                or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            )
        except (TypeError, ValueError):
            supports_doc_filter = True

        if not supports_doc_filter:
            return []

        eff = self._resolve_must_be_effective(must_be_effective)
        q_vec = query_vec if query_vec is not None else self._encode_query(query)
        try:
            return self.qdrant.search_dense(
                query_vector=q_vec,
                collection_name=config.QDRANT_COLLECTION_NAME,
                top_k=top_k,
                must_be_effective=eff,
                doc_numbers=clean_docs[:200],
            )
        except TypeError:
            return []
        except Exception as exc:
            logger.warning("Lỗi truy vấn Qdrant Dense trong tập văn bản lân cận: %s", exc)
            return []

    def _search_sparse_es(
        self,
        query: str,
        top_k: int = 50,
        must_be_effective: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        """Truy vấn từ khóa BM25 qua LegalElasticsearchRetriever hoặc ES client thô."""
        eff = self._resolve_must_be_effective(must_be_effective)
        if self._es_wrapper is not None:
            return self._es_wrapper.search_sparse(query=query, top_k=top_k, must_be_effective=eff)

        filter_clauses = [{"term": {"is_effective": True}}] if eff else []
        es_query = {
            "bool": {
                "must": [
                    {
                        "multi_match": {
                            "query": query,
                            "fields": ["doc_number^4", "hierarchy_path^3", "content^1.5"],
                            "type": "best_fields",
                            "tie_breaker": 0.3,
                        }
                    }
                ],
                "filter": filter_clauses,
            }
        }
        try:
            res = self.es.search(
                index=config.ES_INDEX_NAME,
                query=es_query,
                size=top_k,
                track_total_hits=False,
            )
            hits = []
            for h in res["hits"]["hits"]:
                src = dict(h["_source"])
                src["score"] = float(h.get("_score") or 0.0)
                src["chunk_id"] = str(src.get("chunk_id") or h["_id"])
                hits.append(src)
            return hits
        except Exception as exc:
            logger.error("Lỗi truy xuất Elasticsearch: %s", exc)
            return []

    def _search_sparse_in_docs(
        self,
        query: str,
        doc_numbers: Sequence[str],
        top_k: int = 20,
        must_be_effective: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        """Tìm kiếm BM25 giới hạn trong danh sách số hiệu văn bản lân cận.

        Lọc theo `doc_number.keyword` vì mã `doc_id` nội bộ có thể lệch giữa ES và Neo4j.
        """
        clean_docs = [str(d).strip() for d in doc_numbers if d and str(d).strip()]
        if not clean_docs:
            return []

        eff = self._resolve_must_be_effective(must_be_effective)
        if self._es_wrapper is not None:
            try:
                sig = inspect.signature(self._es_wrapper.search_sparse)
                if "doc_numbers" in sig.parameters:
                    return self._es_wrapper.search_sparse(
                        query=query,
                        top_k=top_k,
                        must_be_effective=eff,
                        doc_numbers=clean_docs[:200],
                    )
            except Exception as exc:
                logger.warning("Lỗi ES wrapper filter trong doc_numbers: %s", exc)

        filt: List[Dict[str, Any]] = [{"terms": {"doc_number.keyword": clean_docs[:200]}}]
        if eff:
            filt.append({"term": {"is_effective": True}})
        es_query = {
            "bool": {
                "must": [
                    {
                        "multi_match": {
                            "query": query,
                            "fields": ["hierarchy_path^3", "content^1.5"],
                            "type": "best_fields",
                            "tie_breaker": 0.3,
                        }
                    }
                ],
                "filter": filt,
            }
        }
        try:
            res = self.es.search(
                index=config.ES_INDEX_NAME,
                query=es_query,
                size=top_k,
                track_total_hits=False,
            )
            hits = []
            for h in res["hits"]["hits"]:
                src = dict(h["_source"])
                src["score"] = float(h.get("_score") or 0.0)
                src["chunk_id"] = str(src.get("chunk_id") or h["_id"])
                hits.append(src)
            return hits
        except Exception as exc:
            logger.warning("Lỗi truy vấn Elasticsearch trong tập văn bản lân cận: %s", exc)
            return []

    def _rrf_fusion(
        self,
        dense_hits: List[Dict[str, Any]],
        sparse_hits: List[Dict[str, Any]],
        k: int = 60,
        top_k: int = 50,
    ) -> List[Dict[str, Any]]:
        """Hợp nhất danh sách xếp hạng Dense và Sparse theo Reciprocal Rank Fusion."""
        rrf_scores: Dict[str, float] = defaultdict(float)
        item_map: Dict[str, Dict[str, Any]] = {}

        for rank, hit in enumerate(dense_hits, start=1):
            cid = _chunk_id(hit)
            if not cid:
                continue
            rrf_scores[cid] += 1.0 / (k + rank)
            item_map[cid] = hit

        for rank, hit in enumerate(sparse_hits, start=1):
            cid = _chunk_id(hit)
            if not cid:
                continue
            rrf_scores[cid] += 1.0 / (k + rank)
            if cid not in item_map:
                item_map[cid] = hit

        sorted_cids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)[:top_k]
        fused = []
        for cid in sorted_cids:
            elem = dict(item_map[cid])
            elem["rrf_score"] = round(rrf_scores[cid], 6)
            fused.append(elem)
        return fused

    def _get_neo4j(self):
        """Khởi tạo lười kết nối Neo4j (fail-soft: nếu lỗi chỉ cảnh báo và bỏ qua đồ thị)."""
        drv = getattr(self, "_neo4j_driver", None)
        if drv is None:
            try:
                from neo4j import GraphDatabase

                self._neo4j_driver = GraphDatabase.driver(
                    config.NEO4J_URI,
                    auth=(config.NEO4J_USER, getattr(config, "NEO4J_PASSWORD", "")),
                    connection_acquisition_timeout=10.0,
                )
                self._neo4j_driver.verify_connectivity()
            except Exception as exc:
                logger.warning("Không kết nối được Neo4j (%s) — bỏ qua bước đồ thị.", exc)
                self._neo4j_driver = False
        return self._neo4j_driver or None

    def _fetch_chunks_in_docs(
        self,
        query: str,
        doc_numbers: Sequence[str],
        top_k: int,
        must_be_effective: bool,
        query_vec: Optional[List[float]] = None,
        use_dense: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        """Lấy các điều khoản khớp câu hỏi nhất trong tập văn bản lân cận bằng cả Dense và Sparse.

        Việc kết hợp cả hai kênh tránh bỏ sót trường hợp câu hỏi dùng từ đồng nghĩa
        không trùng từ khóa trực tiếp trong văn bản hướng dẫn B.
        """
        use_dense_flag = (
            bool(use_dense)
            if use_dense is not None
            else bool(getattr(config, "GRAPH_USE_DENSE_IN_DOCS", True))
        )
        sparse_hits = self._search_sparse_in_docs(
            query=query,
            doc_numbers=doc_numbers,
            top_k=top_k,
            must_be_effective=must_be_effective,
        )
        dense_hits = (
            self._search_dense_in_docs(
                query=query,
                doc_numbers=doc_numbers,
                top_k=top_k,
                must_be_effective=must_be_effective,
                query_vec=query_vec,
            )
            if use_dense_flag
            else []
        )

        if dense_hits and sparse_hits:
            return self._rrf_fusion(dense_hits, sparse_hits, k=getattr(config, "RRF_K", 60), top_k=top_k)
        return dense_hits or sparse_hits

    def _graph_expand(
        self,
        candidates: List[Dict[str, Any]],
        query: str,
        top_m: int = 10,
        must_be_effective: Optional[bool] = None,
        query_vec: Optional[List[float]] = None,
        max_hub_degree: Optional[int] = None,
        max_neighbors_per_seed: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Mở rộng tập ứng viên theo 4 quan hệ dẫn chiếu sạch (Tầng 3A).

        Trả về danh sách chunk tìm được từ các văn bản lân cận B kèm metadata cầu nối
        (`bridge_seed_doc`, `bridge_rel_type`, `bridge_seed_snippet`, `bridge_neighbor_degree`)
        để Tầng Grounded-Bridge Cross-Encoder có đầy đủ ngữ cảnh chấm điểm.
        """
        driver = self._get_neo4j()
        if driver is None:
            return []

        eff = self._resolve_must_be_effective(must_be_effective)
        hub_cap = int(
            max_hub_degree
            if max_hub_degree is not None
            else getattr(config, "GRAPH_MAX_HUB_DEGREE", 500)
        )
        per_seed = int(
            max_neighbors_per_seed
            if max_neighbors_per_seed is not None
            else getattr(config, "GRAPH_MAX_NEIGHBORS_PER_SEED", 15)
        )

        # Thu thập đủ top-M văn bản mỏ neo duy nhất cùng đoạn trích nội dung sạch (đã loại `[META]`).
        seed_docs: List[str] = []
        seed_snippets: Dict[str, str] = {}
        seen_seeds = set()
        for c in candidates:
            dn = _doc_number(c)
            if dn and dn not in seen_seeds:
                seen_seeds.add(dn)
                seed_docs.append(dn)
                seed_snippets[dn] = _extract_clean_snippet(c, max_chars=180)
                if len(seed_docs) >= top_m:
                    break

        if not seed_docs:
            return []

        neighbor_meta: Dict[str, Dict[str, Any]] = {}
        total_limit = max(30, len(seed_docs) * per_seed)
        try:
            from database.cypher_templates import (
                GET_NEIGHBORS_BY_DOCNUM,
                GET_TYPED_REFERENCE_NEIGHBORS_BATCH,
            )

            with driver.session() as sess:
                try:
                    records = list(
                        sess.run(
                            GET_TYPED_REFERENCE_NEIGHBORS_BATCH,
                            doc_numbers=seed_docs,
                            rel_types=list(self.REFERENCE_RELATIONS),
                            max_hub_degree=hub_cap,
                            limit=total_limit,
                        )
                    )
                    for rec in records:
                        ndn = str(rec.get("neighbor_doc_number") or "").strip()
                        sdn = str(rec.get("seed_dn") or rec.get("seed_doc_number") or "").strip()
                        rtype = str(rec.get("rel_type") or "").upper()
                        deg = int(rec.get("neighbor_degree") or 1)
                        if not ndn or ndn == "N/A" or ndn in seen_seeds:
                            continue
                        if rtype not in self.REFERENCE_RELATIONS:
                            continue
                        if deg > hub_cap:
                            continue
                        # Giữ cầu nối có bậc nút thấp hơn nếu nhiều mỏ neo cùng trỏ tới B.
                        prev = neighbor_meta.get(ndn)
                        if prev is None or deg < prev["neighbor_degree"]:
                            neighbor_meta[ndn] = {
                                "seed_doc": sdn or seed_docs[0],
                                "seed_snippet": seed_snippets.get(sdn, ""),
                                "rel_type": rtype,
                                "neighbor_degree": max(1, deg),
                            }
                except Exception:
                    # Dự phòng tương thích nếu session mock chỉ xử lý câu lệnh đơn lẻ cũ.
                    for dn in seed_docs:
                        for rec in sess.run(GET_NEIGHBORS_BY_DOCNUM, doc_number=dn, limit=100):
                            rtype = str(rec.get("rel_type") or "").upper()
                            ndn = str(rec.get("neighbor_doc_number") or "").strip()
                            if ndn and ndn != "N/A" and ndn not in seen_seeds and rtype in self.REFERENCE_RELATIONS:
                                neighbor_meta.setdefault(
                                    ndn,
                                    {
                                        "seed_doc": dn,
                                        "seed_snippet": seed_snippets.get(dn, ""),
                                        "rel_type": rtype,
                                        "neighbor_degree": 1,
                                    },
                                )
        except Exception as exc:
            logger.warning("Lỗi duyệt đồ thị tham chiếu trên Neo4j: %s", exc)
            return []

        if not neighbor_meta:
            return []

        exp = self._fetch_chunks_in_docs(
            query=query,
            doc_numbers=list(neighbor_meta.keys()),
            top_k=max(20, min(40, len(neighbor_meta) * 2)),
            must_be_effective=eff,
            query_vec=query_vec,
        )
        enriched = []
        for h in exp:
            item = dict(h)
            ndn = _doc_number(item)
            meta = neighbor_meta.get(ndn, {})
            item["from_expansion"] = True
            item["bridge_seed_doc"] = meta.get("seed_doc", "")
            item["bridge_rel_type"] = meta.get("rel_type", "")
            item["bridge_seed_snippet"] = meta.get("seed_snippet", "")
            item["bridge_neighbor_degree"] = int(meta.get("neighbor_degree", 1))
            enriched.append(item)
        return enriched

    def apply_temporal_operator(
        self,
        candidates: List[Dict[str, Any]],
        query: str,
        top_k: int = 10,
        query_vec: Optional[List[float]] = None,
    ) -> List[Dict[str, Any]]:
        """Toán tử hiệu lực thời gian tất định (Tầng 3B).

        Kiểm tra toàn bộ văn bản trong tập ứng viên đầu bảng trên Neo4j qua quan hệ
        `THAY_THE`, `BAI_BO`, `SUA_DOI_BO_SUNG`:
        - Gắn cảnh báo rõ ràng lên các chunk thuộc văn bản cũ A.
        - Chủ động truy xuất điều khoản tương ứng từ văn bản thay thế / sửa đổi B
          và đưa vào danh sách kết quả mà không phá vỡ thứ tự các kết quả độc lập.
        """
        if not candidates:
            return candidates

        driver = self._get_neo4j()
        if driver is None:
            return candidates

        # Kiểm tra tối đa top_k + 5 ứng viên đầu để tiết kiệm lượt truy vấn mà vẫn phủ đủ biên.
        probe_window = candidates[: max(top_k + 5, 15)]
        probe_docs: List[str] = []
        seen_docs = set()
        for c in probe_window:
            dn = _doc_number(c)
            if dn and dn not in seen_docs:
                seen_docs.add(dn)
                probe_docs.append(dn)

        if not probe_docs:
            return candidates

        replacements_by_old: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        try:
            from database.cypher_templates import GET_TEMPORAL_REPLACEMENTS_BATCH

            with driver.session() as sess:
                records = list(
                    sess.run(
                        GET_TEMPORAL_REPLACEMENTS_BATCH,
                        doc_numbers=probe_docs,
                        limit=max(30, len(probe_docs) * 4),
                    )
                )
            for rec in records:
                old_dn = str(rec.get("target_dn") or rec.get("old_doc_number") or "").strip()
                new_dn = str(rec.get("replacement_doc_number") or rec.get("new_doc_number") or "").strip()
                rtype = str(rec.get("rel_type") or "").upper()
                if not old_dn or not new_dn or new_dn == "N/A" or old_dn == new_dn:
                    continue
                if rtype not in self.TEMPORAL_RELATIONS:
                    continue
                raw_hft = rec.get("replacement_has_full_text")
                has_full_text = True if raw_hft is None else bool(raw_hft)
                replacements_by_old[old_dn].append(
                    {
                        "new_doc_number": new_dn,
                        "rel_type": rtype,
                        "new_status": str(rec.get("replacement_status") or rec.get("new_status") or ""),
                        "new_effective_from": str(rec.get("effective_from") or rec.get("new_effective_from") or ""),
                        "has_full_text": has_full_text,
                    }
                )
        except Exception as exc:
            logger.warning("Lỗi truy vấn toán tử thời gian trên Neo4j: %s", exc)
            return candidates

        if not replacements_by_old:
            return candidates

        # Gắn nhãn cảnh báo lên các văn bản cũ đã có trong danh sách ứng viên.
        by_cid: Dict[str, Dict[str, Any]] = {}
        top_k_cids = {_chunk_id(c) for c in candidates[:top_k] if _chunk_id(c)}
        anchor_best_score: Dict[str, float] = {}
        for item in candidates:
            cid = _chunk_id(item)
            if cid:
                by_cid[cid] = item
            dn = _doc_number(item)
            score = float(item.get("final_rerank_score", item.get("rrf_score", 0.0)))
            if dn and (dn not in anchor_best_score or score > anchor_best_score[dn]):
                anchor_best_score[dn] = score
            if dn in replacements_by_old:
                warnings = []
                superseded = []
                for rep in replacements_by_old[dn]:
                    lbl = self._TEMPORAL_LABEL.get(rep["rel_type"], rep["rel_type"])
                    suffix = "" if rep["has_full_text"] else " — chưa có toàn văn trong kho, đối chiếu trên VBPL"
                    warnings.append(f"[{lbl} {rep['new_doc_number']}{suffix}]")
                    superseded.append(
                        {
                            "doc_number": rep["new_doc_number"],
                            "rel_type": rep["rel_type"],
                            "has_full_text": rep["has_full_text"],
                        }
                    )
                item["temporal_warning"] = " ".join(warnings)
                item["superseded_by"] = superseded

        # Chỉ tiêm/đôn ứng viên B cho tối đa Top-5 văn bản mỏ neo đầu bảng (vẫn giữ nguyên
        # temporal_warning trên toàn bộ probe_window để bộ sinh cảnh báo đầy đủ).
        top_anchor_docs = set(probe_docs[:5])
        new_doc_origin: Dict[str, Tuple[str, Dict[str, Any]]] = {}
        for old_dn, reps in replacements_by_old.items():
            if old_dn not in top_anchor_docs:
                continue
            for rep in reps:
                if rep["rel_type"] == "BAI_BO" or not rep["has_full_text"]:
                    continue
                ndn = rep["new_doc_number"]
                # Nếu văn bản thay thế B liên kết với nhiều A, gắn với mỏ neo A có điểm cao nhất.
                prev = new_doc_origin.get(ndn)
                if prev is None or anchor_best_score.get(old_dn, -1e9) > anchor_best_score.get(prev[0], -1e9):
                    new_doc_origin[ndn] = (old_dn, rep)

        if not new_doc_origin:
            return candidates

        # Không lọc must_be_effective=True khi kéo B nhằm tránh bỏ sót văn bản mới chưa đồng bộ cờ.
        replacement_chunks = self._fetch_chunks_in_docs(
            query=query,
            doc_numbers=list(new_doc_origin.keys()),
            top_k=max(8, min(20, len(new_doc_origin) * 2)),
            must_be_effective=False,
            query_vec=query_vec,
        )

        # Chọn tối đa 1 chunk tốt nhất cho mỗi văn bản thay thế B để không làm loãng Top-K.
        per_doc_count: Dict[str, int] = defaultdict(int)
        to_promote_existing: List[Dict[str, Any]] = []
        injected_items: List[Dict[str, Any]] = []
        for ch in replacement_chunks:
            ndn = _doc_number(ch)
            if ndn not in new_doc_origin:
                continue
            if per_doc_count[ndn] >= 1:
                continue
            per_doc_count[ndn] += 1

            old_dn, rep = new_doc_origin[ndn]
            cid = _chunk_id(ch)
            tag_msg = f"[VĂN BẢN {rep['rel_type']} CHO {old_dn}]"

            if cid and cid in by_cid:
                existing = by_cid[cid]
                existing["from_temporal_operator"] = True
                existing["temporal_relation"] = rep["rel_type"]
                existing["replaces_doc"] = old_dn
                existing.setdefault("temporal_warning", tag_msg)
                # Nếu B đang bị kẹt ngoài Top-K (hạng 11–50), vẫn phải đôn điểm để không bị cắt bỏ.
                if cid not in top_k_cids:
                    to_promote_existing.append(existing)
                continue

            item = dict(ch)
            item["from_temporal_operator"] = True
            item["temporal_relation"] = rep["rel_type"]
            item["replaces_doc"] = old_dn
            item["temporal_warning"] = tag_msg
            injected_items.append(item)

        scoring_batch = to_promote_existing + injected_items
        if not scoring_batch:
            return candidates

        # Chấm điểm ứng viên B công bằng trên cùng đầu vào `[query, chunk]` như Tầng 2.
        # Tự nhận diện thang điểm xác suất Sigmoid [0, 1] (sentence-transformers v3+/v5)
        # so với thang logit không giới hạn để không đôn nhầm văn bản nhiễu làm ngập Top-10.
        if self.reranker is not None:
            pairs = [[query, _chunk_text(it)] for it in scoring_batch]
            ce_vals = _predict_ce(self.reranker, pairs)
            base_scores = list(anchor_best_score.values())
            is_prob_scale = bool(base_scores) and all(0.0 <= s <= 1.05 for s in base_scores)

            scored_items = sorted(
                zip(scoring_batch, ce_vals),
                key=lambda x: float(x[1]),
                reverse=True,
            )
            promoted_budget = 3
            promoted_used = 0
            for it, raw_ce in scored_items:
                ce_score = float(raw_ce)
                anchor_score = anchor_best_score.get(it["replaces_doc"], ce_score)
                if is_prob_scale:
                    # Chỉ đôn B dưới mỏ neo A khi B thực sự liên quan (ngưỡng tối thiểu 0,10 và >= 25% mỏ neo)
                    if promoted_used < promoted_budget and ce_score >= max(0.10, anchor_score * 0.25):
                        promoted = min(anchor_score - 0.005, max(ce_score, anchor_score * 0.85))
                        promoted_used += 1
                    else:
                        promoted = ce_score
                else:
                    if promoted_used < promoted_budget and ce_score > anchor_score - 3.0:
                        promoted = max(ce_score, anchor_score - 0.01)
                        promoted_used += 1
                    else:
                        promoted = ce_score
                prev_score = float(it.get("final_rerank_score", -1e9)) if it in to_promote_existing else -1e9
                it["final_rerank_score"] = round(max(prev_score, promoted), 4)
                it["temporal_ce_score"] = round(ce_score, 4)
                it.setdefault("graph_boost", 0.0)
        else:
            for it in scoring_batch:
                anchor_score = anchor_best_score.get(it["replaces_doc"], 0.0)
                # Đứng sát dưới mỏ neo A (hoặc cao hơn nhẹ nếu chưa có CE) để cặp {A, B} cùng vào Top-K.
                promoted = anchor_score - 0.0001 if it["temporal_relation"] in ("THAY_THE", "SUA_DOI_BO_SUNG") else anchor_score - 0.0005
                prev_score = float(it.get("final_rerank_score", -1e9)) if it in to_promote_existing else -1e9
                it["final_rerank_score"] = round(max(prev_score, promoted), 6)
                it.setdefault("graph_boost", 0.0)

        merged = list(candidates) + injected_items
        merged.sort(key=lambda x: float(x.get("final_rerank_score", 0.0)), reverse=True)
        return merged

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        must_be_effective: Optional[bool] = None,
        use_expansion: Optional[bool] = None,
        graph_exp_mode: Optional[str] = None,
        graph_exp_weight: Optional[float] = None,
        use_temporal_operator: Optional[bool] = None,
        use_cosine_graph: bool = False,
        candidate_pool_size: int = 50,
    ) -> List[Dict[str, Any]]:
        """Thực thi pipeline truy xuất đầy đủ (Tầng 1 → Tầng 2 → Tầng 3A → Tầng 3B).

        Tất cả các công tắc thành phần (`must_be_effective`, `use_expansion`,
        `graph_exp_mode`, `graph_exp_weight`, `use_temporal_operator`) đều có thể
        ghi đè trực tiếp qua tham số gọi hàm để phục vụ chạy ablation mà không phải
        tạo lại đối tượng retriever.
        """
        eff = self._resolve_must_be_effective(must_be_effective)
        pool_n = max(int(candidate_pool_size), int(top_k))
        query_vec = self._encode_query(query)

        # --- Tầng 1: Hybrid Recall (Dense MRL d=256 + Sparse BM25 -> RRF) ---
        dense_candidates = self._search_dense(
            query,
            top_k=pool_n,
            must_be_effective=eff,
            query_vec=query_vec,
        )
        sparse_candidates = self._search_sparse_es(
            query,
            top_k=pool_n,
            must_be_effective=eff,
        )
        rrf_k = int(getattr(config, "RRF_K", 60))
        candidates = self._rrf_fusion(dense_candidates, sparse_candidates, k=rrf_k, top_k=pool_n)
        if not candidates:
            return []

        # --- Tầng 2: Anchor Purification (Cross-Encoder trên tập Hybrid Top-N) ---
        if self.reranker is not None:
            base_pairs = [[query, _chunk_text(c)] for c in candidates]
            base_ce_scores = _predict_ce(self.reranker, base_pairs)
            for idx, c in enumerate(candidates):
                sc = float(base_ce_scores[idx])
                c["stage2_score"] = round(sc, 4)
                c["final_rerank_score"] = round(sc, 4)
                c["graph_boost"] = 0.0
            candidates.sort(key=lambda x: float(x["final_rerank_score"]), reverse=True)
        else:
            for c in candidates:
                sc = float(c.get("rrf_score", 0.0))
                c["stage2_score"] = round(sc, 6)
                c["final_rerank_score"] = round(sc, 6)
                c["graph_boost"] = 0.0

        # --- Tầng 3A: Clean Typed Reference Graph Expansion ---
        exp_enabled = (
            bool(use_expansion)
            if use_expansion is not None
            else bool(getattr(config, "GRAPH_EXPANSION", True))
        )
        exp_mode = str(
            graph_exp_mode
            if graph_exp_mode is not None
            else getattr(config, "GRAPH_EXP_MODE", "grounded_bridge_ce")
        ).strip().lower()
        w_exp = float(
            graph_exp_weight
            if graph_exp_weight is not None
            else getattr(config, "GRAPH_EXP_WEIGHT", 0.1)
        )

        if exp_enabled:
            exp_hits = self._graph_expand(
                candidates,
                query,
                top_m=int(getattr(config, "GRAPH_EXPANSION_TOP_M", 10)),
                must_be_effective=eff,
                query_vec=query_vec,
            )
            if exp_hits:
                candidates = self._fuse_graph_expansion(
                    candidates=candidates,
                    exp_hits=exp_hits,
                    query=query,
                    exp_mode=exp_mode,
                    w_exp=w_exp,
                    rrf_k=rrf_k,
                )

        # --- Nhánh cosine cũ: chỉ bật khi truyền rõ use_cosine_graph=True (tuyệt đối không làm nhiễu baseline) ---
        use_cosine = bool(use_cosine_graph) and (self.alpha > 0)
        if use_cosine:
            if not self._graph_cache_loaded:
                self._ensure_graph_cache()
            anchor_g_vec = self.graph_cache.get(self._graph_key(_chunk_id(candidates[0])))
            if anchor_g_vec is not None:
                for item in candidates:
                    cid_key = self._graph_key(_chunk_id(item))
                    graph_score = 0.0
                    if cid_key in self.graph_cache:
                        cand_vec = self.graph_cache[cid_key]
                        denom = float(np.linalg.norm(anchor_g_vec) * np.linalg.norm(cand_vec)) + 1e-9
                        graph_score = float(np.dot(anchor_g_vec, cand_vec) / denom)
                    base_score = float(item.get("final_rerank_score", 0.0))
                    item["final_rerank_score"] = round(base_score + self.alpha * graph_score, 4)
                    item["graph_boost"] = round(graph_score, 4)
                candidates.sort(key=lambda x: float(x["final_rerank_score"]), reverse=True)

        # --- Tầng 3B: Deterministic Temporal Operator ---
        temp_enabled = (
            bool(use_temporal_operator)
            if use_temporal_operator is not None
            else bool(getattr(config, "TEMPORAL_OPERATOR", True))
        )
        if temp_enabled:
            candidates = self.apply_temporal_operator(
                candidates=candidates,
                query=query,
                top_k=top_k,
                query_vec=query_vec,
            )

        results = candidates[:top_k]

        # Đánh dấu khuyến nghị từ chối trả lời (abstention) nếu điểm đỉnh dưới ngưỡng cấu hình.
        abstain_threshold = float(getattr(config, "ABSTAIN_MIN_SCORE", 0.0))
        if abstain_threshold > 0.0 and results:
            top_score = float(results[0].get("final_rerank_score", 0.0))
            if top_score < abstain_threshold:
                for item in results:
                    item["abstain_recommended"] = True

        return results

    def _fuse_graph_expansion(
        self,
        candidates: List[Dict[str, Any]],
        exp_hits: List[Dict[str, Any]],
        query: str,
        exp_mode: str,
        w_exp: float,
        rrf_k: int,
    ) -> List[Dict[str, Any]]:
        """Hợp nhất kết quả mở rộng đồ thị B vào tập ứng viên hiện có.

        - Chế độ `grounded_bridge_ce` (khi có Cross-Encoder): chấm điểm trực tiếp
          ứng viên B kèm ngữ cảnh cầu nối A -> B trên cùng thang logit với Tầng 2,
          cộng thêm tín hiệu đồ thị đã giảm chấn theo bậc nút `1 / log2(2 + degree)`.
          Cách này tháo gỡ trần toán học của RRF (văn bản B mới vẫn vào được Top-K
          khi thực sự khớp nội dung câu hỏi).
        - Chế độ `weighted_rrf` (hoặc khi không dùng Cross-Encoder): cộng dồn điểm
          RRF có trọng số w_exp và hệ số giảm chấn bậc nút.
        """
        by_id: Dict[str, Dict[str, Any]] = {}
        for c in candidates:
            cid = _chunk_id(c)
            if cid:
                by_id[cid] = c

        if exp_mode == "grounded_bridge_ce" and self.reranker is not None:
            # Giữ tối đa 1 chunk tốt nhất mỗi văn bản lân cận B để tránh 1 văn bản nhiễu chiếm nhiều vị trí.
            dedup_hits: List[Dict[str, Any]] = []
            seen_exp_docs = set()
            for h in exp_hits:
                dn = _doc_number(h)
                if dn and dn in seen_exp_docs:
                    continue
                if dn:
                    seen_exp_docs.add(dn)
                dedup_hits.append(h)

            # Chấm điểm ứng viên B công bằng trên cùng truy vấn gốc `[query, chunk]` như Tầng 2
            # để tránh thổi phồng điểm giả do lặp số hiệu mỏ neo trong bridge_ctx.
            bridge_pairs = [[query, _chunk_text(h)] for h in dedup_hits]
            exp_ce_scores = _predict_ce(self.reranker, bridge_pairs)

            base_scores = [float(c.get("final_rerank_score", 0.0)) for c in by_id.values()]
            is_prob_scale = bool(base_scores) and all(0.0 <= s <= 1.05 for s in base_scores)
            # Trên thang xác suất Sigmoid [0, 1], thu tỷ lệ tín hiệu đồ thị (x0,05) để làm tie-breaker
            # nhẹ thay vì lấn át điểm Cross-Encoder của mỏ neo chính.
            scale = 0.05 if is_prob_scale else 1.0

            for idx, h in enumerate(dedup_hits):
                cid = _chunk_id(h)
                if not cid:
                    continue
                ce_score = float(exp_ce_scores[idx])
                deg = max(1, int(h.get("bridge_neighbor_degree", 1)))
                # Giảm chấn logarit theo bậc nút để tránh văn bản tổng quát bậc cao chiếm vị trí.
                graph_signal = 1.0 / math.log2(2.0 + deg)
                boost = w_exp * scale * graph_signal

                if cid in by_id:
                    existing = by_id[cid]
                    base = float(existing.get("final_rerank_score", 0.0))
                    existing["final_rerank_score"] = round(max(base, ce_score) + boost, 4)
                    existing["graph_boost"] = round(boost, 4)
                    existing["confirmed_by_graph"] = True
                else:
                    item = dict(h)
                    item["final_rerank_score"] = round(ce_score + boost, 4)
                    item["graph_boost"] = round(boost, 4)
                    item["stage2_score"] = round(ce_score, 4)
                    by_id[cid] = item

            merged = sorted(
                by_id.values(),
                key=lambda x: float(x.get("final_rerank_score", 0.0)),
                reverse=True,
            )
            return merged[:60]

        # Chế độ Weighted-RRF: luôn dùng điểm thứ hạng RRF dương (1/(k+rank)) khi đã có CE
        # để tránh va chạm thang điểm giữa logit CE âm và delta RRF dương (+0.0005).
        scores: Dict[str, float] = {}
        for base_rank, c in enumerate(candidates, start=1):
            cid = _chunk_id(c)
            if not cid:
                continue
            if self.reranker is not None:
                scores[cid] = 1.0 / (rrf_k + base_rank)
            else:
                scores[cid] = float(c.get("rrf_score", 1.0 / (rrf_k + base_rank)))
        for rank, h in enumerate(exp_hits, start=1):
            cid = _chunk_id(h)
            if not cid:
                continue
            deg = max(1, int(h.get("bridge_neighbor_degree", 1)))
            deg_factor = 1.0 / math.log2(2.0 + deg)
            delta = w_exp * deg_factor * (1.0 / (rrf_k + rank))
            scores[cid] = scores.get(cid, 0.0) + delta
            if cid in by_id:
                by_id[cid]["graph_boost"] = round(float(by_id[cid].get("graph_boost", 0.0)) + delta, 6)
                by_id[cid]["confirmed_by_graph"] = True
            else:
                item = dict(h)
                item["graph_boost"] = round(delta, 6)
                by_id[cid] = item

        for cid, item in by_id.items():
            item["rrf_score"] = round(scores[cid], 6)
            item["final_rerank_score"] = round(scores[cid], 6)

        return sorted(by_id.values(), key=lambda x: float(x["final_rerank_score"]), reverse=True)[:60]

    def search_context(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Hàm tiện ích trả về danh sách ngữ cảnh phục vụ tầng sinh câu trả lời."""
        return self.retrieve(query=query, top_k=top_k)

    def close(self) -> None:
        """Giải phóng tài nguyên kết nối Neo4j (nếu đã khởi tạo)."""
        drv = getattr(self, "_neo4j_driver", None)
        if drv and hasattr(drv, "close"):
            try:
                drv.close()
            except Exception:
                pass
        logger.info("Đã giải phóng tài nguyên LegalHybridRetriever.")


LegalRetriever = LegalHybridRetriever
