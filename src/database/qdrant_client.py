"""
qdrant_client.py — Lớp giao tiếp Qdrant Vector Engine cho truy xuất dày đặc (MRL d=256).

Vai trò trong kiến trúc:
    Quản lý collection vector HNSW Cosine, tạo chỉ mục payload cho các trường lọc
    (`is_effective`, `doc_id`, `doc_number`, `macro_label`), nạp lô có retry theo
    backoff lũy thừa và truy vấn láng giềng gần nhất toàn kho hoặc giới hạn trong
    tập `doc_number` hàng xóm của đồ thị HIN.

Đầu vào / đầu ra chính:
    - `upsert_chunks`: nhận danh sách chunk có vector, cắt lát theo `vector_dim` và nạp Qdrant.
    - `search_dense`: nhận vector truy vấn, tùy chọn lọc `must_be_effective` và `doc_numbers`,
      trả về danh sách dict payload kèm `score` và `point_id`.
"""

from __future__ import annotations

import time
import uuid
import logging
from configs.logging_config import get_subsystem_logger
import warnings
from typing import List, Dict, Any, Optional

warnings.filterwarnings("ignore", category=UserWarning, module="qdrant_client")

from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams,
    Distance,
    HnswConfigDiff,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    MatchAny,
    PayloadSchemaType,
)

from configs.config import config

logger = get_subsystem_logger("database", "qdrant_client")


class QdrantClientWrapper:
    def __init__(
        self,
        host: Optional[str] = None,
        port: Optional[int] = None,
        url: Optional[str] = None,
    ):
        self.host = host or getattr(config, "QDRANT_HOST", "localhost")
        self.port = port or getattr(config, "QDRANT_PORT", 6333)
        self.default_collection = getattr(config, "QDRANT_COLLECTION_NAME", "vietlawbert_chunks")
        self.vector_dim = getattr(config, "QDRANT_VECTOR_DIM", 256)

        client_kwargs = {"timeout": 120.0}
        if url:
            self.client = QdrantClient(url=url, **client_kwargs)
        else:
            self.client = QdrantClient(host=self.host, port=self.port, **client_kwargs)

        logger.info("Kết nối Qdrant Engine thành công tại %s:%s (Timeout: 120s).", self.host, self.port)

    def init_collection(
        self,
        collection_name: Optional[str] = None,
        vector_dim: Optional[int] = None,
    ) -> None:
        """Khởi tạo collection và cấu hình Payload Index cho các trường lọc vĩ mô."""
        col_name = collection_name or self.default_collection
        dim = vector_dim or self.vector_dim

        existing = [c.name for c in self.client.get_collections().collections]
        if col_name not in existing:
            # Bật on_disk (mmap SSD NVMe) cho vector float32, HNSW và payload: giữ nguyên 100% độ chính xác
            # (0,0000 lệch điểm) nhưng giảm RAM Qdrant cho ~6,75M chunk từ ~13 GB xuống ~2–3 GB.
            self.client.create_collection(
                collection_name=col_name,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE, on_disk=True),
                hnsw_config=HnswConfigDiff(on_disk=True),
                on_disk_payload=True,
            )
            logger.info("Đã tạo mới Collection [%s] (dim=%d, on_disk=True).", col_name, dim)
        else:
            logger.info("Collection [%s] đã tồn tại và sẵn sàng.", col_name)

        # Đảm bảo Payload Indices luôn được áp dụng đầy đủ cho cả collection mới lẫn cũ
        for field, schema in [
            ("is_effective", PayloadSchemaType.BOOL),
            ("doc_id", PayloadSchemaType.KEYWORD),
            ("doc_number", PayloadSchemaType.KEYWORD),
            ("macro_label", PayloadSchemaType.KEYWORD),
        ]:
            try:
                self.client.create_payload_index(
                    collection_name=col_name,
                    field_name=field,
                    field_schema=schema,
                    wait=False,
                )
            except Exception:
                pass

    def doc_exists(self, doc_id: str, collection_name: Optional[str] = None) -> bool:
        """Kiểm tra nhanh xem doc_id đã tồn tại trong Qdrant chưa để nhảy cóc bỏ qua."""
        if not doc_id:
            return False
        col_name = collection_name or self.default_collection
        try:
            points, _ = self.client.scroll(
                collection_name=col_name,
                scroll_filter=Filter(
                    must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
                ),
                limit=1,
                with_payload=False,
                with_vectors=False,
            )
            return len(points) > 0
        except Exception:
            return False

    def count_points(self, collection_name: Optional[str] = None) -> int:
        col_name = collection_name or self.default_collection
        try:
            return self.client.count(collection_name=col_name, exact=True).count
        except Exception:
            return 0

    def upsert_batch(
        self,
        records: List[Dict[str, Any]],
        collection_name: Optional[str] = None,
        batch_size: int = 128,
        max_retries: int = 3,
    ) -> int:
        """Đẩy dữ liệu vector d=256 kèm metadata chuẩn hóa kiểu dữ liệu list[float]."""
        if not records:
            return 0

        col_name = collection_name or self.default_collection
        total_upserted = 0

        for i in range(0, len(records), batch_size):
            batch = records[i : i + batch_size]
            points: List[PointStruct] = []

            for item in batch:
                vec = item.get("embedding")
                if vec is None:
                    continue

                vec_sub = vec[: self.vector_dim]
                vec_list = vec_sub.tolist() if hasattr(vec_sub, "tolist") else [float(x) for x in vec_sub]

                meta = item.get("metadata", {})
                chunk_id = str(item.get("chunk_id") or meta.get("chunk_id") or uuid.uuid4().hex)
                doc_id = str(item.get("doc_id") or meta.get("doc_id") or "")
                doc_number = str(item.get("doc_number") or meta.get("doc_number") or "N/A")
                content = str(item.get("content") or item.get("text") or "")
                hierarchy_path = str(item.get("hierarchy_path") or meta.get("hierarchy_path") or "")
                macro_label = str(item.get("macro_label") or meta.get("macro_label") or "CHUNG")

                status_raw = str(item.get("status") or meta.get("status") or "")
                is_effective = bool(item.get("is_effective", "hết hiệu lực" not in status_raw.lower()))

                payload = {
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    "doc_number": doc_number,
                    "hierarchy_path": hierarchy_path,
                    # P3: định danh 4 tầng (doc/chương/điều/khoản) để lọc truy hồi theo Điều/Khoản.
                    "article_id": str(item.get("article_id") or meta.get("article_id") or ""),
                    "chapter_id": str(item.get("chapter_id") or meta.get("chapter_id") or ""),
                    "clause_id": str(item.get("clause_id") or meta.get("clause_id") or ""),
                    "macro_label": macro_label,
                    "is_effective": is_effective,
                    "content": content,
                    # Quan hệ cha–con phụ lục: giữ lại để lọc/truy hồi, nếu không embed xong mất liên kết.
                    "is_appendix": bool(item.get("is_appendix", meta.get("is_appendix", False))),
                    "parent_doc_id": str(item.get("parent_doc_id") or meta.get("parent_doc_id") or ""),
                    "appendix_sources": item.get("appendix_sources") or meta.get("appendix_sources") or [],
                }

                point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))
                points.append(PointStruct(id=point_id, vector=vec_list, payload=payload))

            if not points:
                continue

            success = False
            for attempt in range(1, max_retries + 1):
                try:
                    self.client.upsert(
                        collection_name=col_name,
                        points=points,
                        wait=False,
                    )
                    total_upserted += len(points)
                    success = True
                    break
                except Exception as exc:
                    logger.warning(
                        "Batch Qdrant gặp độ trễ (Thử lại %d/%d): %s. Tạm dừng %ds...",
                        attempt,
                        max_retries,
                        exc,
                        attempt * 3,
                    )
                    time.sleep(attempt * 3)

            if not success:
                logger.error("Bỏ qua batch %d điểm sau %d lần thử thất bại.", len(points), max_retries)

        logger.info("Đã nạp thành công %d bản ghi vào Qdrant [%s].", total_upserted, col_name)
        return total_upserted

    def search_dense(
        self,
        query_vector: List[float],
        collection_name: Optional[str] = None,
        top_k: int = 50,
        must_be_effective: bool = True,
        doc_numbers: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Tìm kiếm tương đồng ngữ nghĩa lát cắt d=256; hỗ trợ lọc hiệu lực và lọc theo danh sách doc_number."""
        col_name = collection_name or self.default_collection
        vec_sub = query_vector[: self.vector_dim]
        query_list = vec_sub.tolist() if hasattr(vec_sub, "tolist") else [float(x) for x in vec_sub]

        conditions = []
        if must_be_effective:
            conditions.append(FieldCondition(key="is_effective", match=MatchValue(value=True)))
        if doc_numbers:
            clean_dns = [str(d).strip() for d in doc_numbers if str(d).strip()]
            if not clean_dns:
                return []
            # Tận dụng payload index KEYWORD của doc_number để truy xuất ngữ nghĩa riêng trong hàng xóm đồ thị.
            conditions.append(FieldCondition(key="doc_number", match=MatchAny(any=clean_dns[:200])))

        query_filter = Filter(must=conditions) if conditions else None

        results = self.client.search(
            collection_name=col_name,
            query_vector=query_list,
            limit=top_k,
            query_filter=query_filter,
        )

        hits = []
        for hit in results:
            data = dict(hit.payload or {})
            data["score"] = float(hit.score)
            data["point_id"] = str(hit.id)
            hits.append(data)
        return hits

    def close(self) -> None:
        if hasattr(self.client, "close"):
            self.client.close()