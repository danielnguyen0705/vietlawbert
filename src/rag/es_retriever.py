"""
es_retriever.py — Động cơ truy xuất từ khóa thưa (BM25) trên Elasticsearch 8.x.

Vai trò trong kiến trúc:
    Đảm nhiệm nhánh Sparse Retrieval (khớp chính xác số hiệu văn bản, đường dẫn
    phân cấp và từ khóa chuyên ngành) trong tầng truy xuất lai Stage-1, đồng thời
    hỗ trợ tìm kiếm giới hạn trong tập `doc_number` phục vụ mở rộng đồ thị HIN.

Tối ưu độ trễ SLA (< 500 ms):
    - Mặc định tắt `legal_shingle` (2–3 gram) trên trường `content` (`use_shingle=False`)
      vì câu hỏi đa chặng dài 30–40 từ khi mở shingle sẽ tạo hàng trăm mệnh đề Boolean,
      từng đẩy P95 lên 800–1.360 ms trên 3,85 triệu phân đoạn. Vẫn giữ cờ `use_shingle`
      để chạy ablation khi cần đối chứng.
    - Đặt `track_total_hits=False` và phân mảnh cấu hình được (`num_shards`, mặc định 2)
      để Elasticsearch dừng sớm khi đủ Top-K.
"""

from __future__ import annotations

import logging
from configs.logging_config import get_subsystem_logger
from typing import List, Dict, Any, Optional
from elasticsearch import Elasticsearch, helpers

logger = get_subsystem_logger("rag", "es_retriever")


class LegalElasticsearchRetriever:
    def __init__(
        self,
        hosts: Optional[List[str] | str] = None,
        index_name: str = "vietlaw_sparse_idx",
        num_shards: Optional[int] = None,
        use_shingle: Optional[bool] = None,
    ):
        if hosts is None:
            raw_hosts = ["http://localhost:9200"]
        elif isinstance(hosts, str):
            raw_hosts = [hosts]
        else:
            raw_hosts = list(hosts)

        from configs.config import config

        self.hosts = raw_hosts
        self.index_name = index_name
        self.num_shards = int(num_shards if num_shards is not None else getattr(config, "ES_SHARDS", 2))
        self.use_shingle = bool(use_shingle if use_shingle is not None else getattr(config, "ES_USE_SHINGLE", False))
        self.client = Elasticsearch(hosts=self.hosts, request_timeout=60.0)
        self._ensure_index_and_analyzer()

    def _ensure_index_and_analyzer(self) -> None:
        """Khởi tạo chỉ mục Elasticsearch với bộ phân tích tiếng Việt tối ưu cho độ trễ thấp."""
        if self.client.indices.exists(index=self.index_name):
            logger.info("Elasticsearch index [%s] đã sẵn sàng.", self.index_name)
            return

        # Lọc từ dừng có dấu trước rồi mới bóc dấu thanh; chỉ bật shingle khi yêu cầu ablation.
        analyzer_filters = ["lowercase", "vietnamese_stop", "asciifolding"]
        if self.use_shingle:
            analyzer_filters.append("legal_shingle")

        settings = {
            "number_of_shards": self.num_shards,
            "number_of_replicas": 0,
            "analysis": {
                "filter": {
                    "vietnamese_stop": {
                        "type": "stop",
                        "stopwords": ["và", "hoặc", "của", "tại", "theo", "về", "các", "những", "căn", "cứ", "quy", "định"],
                    },
                    "legal_shingle": {
                        "type": "shingle",
                        "min_shingle_size": 2,
                        "max_shingle_size": 2,
                        "output_unigrams": True,
                    },
                },
                "analyzer": {
                    "vietnamese_legal_analyzer": {
                        "type": "custom",
                        "tokenizer": "standard",
                        "filter": analyzer_filters,
                    }
                },
            },
        }

        mappings = {
            "properties": {
                "chunk_id": {"type": "keyword"},
                "doc_id": {"type": "keyword"},
                "doc_number": {
                    "type": "text",
                    "analyzer": "vietnamese_legal_analyzer",
                    "fields": {"keyword": {"type": "keyword"}},
                },
                "hierarchy_path": {
                    "type": "text",
                    "analyzer": "vietnamese_legal_analyzer",
                },
                "macro_label": {"type": "keyword"},
                "content": {
                    "type": "text",
                    "analyzer": "vietnamese_legal_analyzer",
                },
                "is_effective": {"type": "boolean"},
            }
        }

        # ES 8.x: Sử dụng tham số settings và mappings trực tiếp thay vì body
        self.client.indices.create(index=self.index_name, settings=settings, mappings=mappings)
        logger.info("Đã tạo mới chỉ mục Elasticsearch [%s] với Legal Analyzer thành công.", self.index_name)

    def bulk_index_chunks(self, chunks: List[Dict[str, Any]], batch_size: int = 500) -> int:
        actions = []
        for ch in chunks:
            meta = ch.get("metadata", {})
            chunk_id = str(ch.get("chunk_id") or meta.get("chunk_id") or "")
            doc_id = str(ch.get("doc_id") or meta.get("doc_id") or "")
            doc_number = str(ch.get("doc_number") or meta.get("doc_number") or "N/A")
            hierarchy_path = str(ch.get("hierarchy_path") or meta.get("hierarchy_path") or "")
            macro_label = str(ch.get("macro_label") or meta.get("macro_label") or "CHUNG")
            content = str(ch.get("content") or ch.get("text") or "")
            is_effective = bool(ch.get("is_effective", True))

            if not chunk_id:
                continue

            action = {
                "_index": self.index_name,
                "_id": chunk_id,
                "_source": {
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    "doc_number": doc_number,
                    "hierarchy_path": hierarchy_path,
                    "macro_label": macro_label,
                    "content": content,
                    "is_effective": is_effective,
                },
            }
            actions.append(action)

        success_count, failed = helpers.bulk(self.client, actions, chunk_size=batch_size, stats_only=True)
        if failed:
            logger.warning("Có %s tài liệu gặp sự cố khi nạp vào Elasticsearch.", failed)
        logger.info("Đã nạp thành công %d văn bản vào Elasticsearch index [%s].", success_count, self.index_name)
        return success_count

    def search_sparse(
        self,
        query: str,
        top_k: int = 50,
        must_be_effective: bool = False,
        doc_numbers: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Truy xuất BM25; hỗ trợ lọc theo hiệu lực và giới hạn trong danh sách doc_number."""
        if not query or not query.strip():
            return []

        filter_clauses: List[Dict[str, Any]] = []
        if must_be_effective:
            filter_clauses.append({"term": {"is_effective": True}})
        if doc_numbers:
            clean_dns = [str(d).strip() for d in doc_numbers if str(d).strip()]
            if not clean_dns:
                return []
            filter_clauses.append({"terms": {"doc_number.keyword": clean_dns[:200]}})

        es_query = {
            "bool": {
                "must": [
                    {
                        "multi_match": {
                            "query": query,
                            "fields": [
                                "doc_number^4",
                                "hierarchy_path^3",
                                "content^1.5",
                            ],
                            "type": "best_fields",
                            "tie_breaker": 0.3,
                        }
                    }
                ],
                "filter": filter_clauses,
            }
        }

        try:
            # Tắt đếm tổng số khớp toàn kho (track_total_hits=False) để ES dừng sớm theo WAND, giảm mạnh P95.
            response = self.client.search(
                index=self.index_name,
                query=es_query,
                size=top_k,
                track_total_hits=False,
            )
            results = []
            for hit in response["hits"]["hits"]:
                src = hit["_source"]
                src["score"] = float(hit.get("_score") or 0.0)
                src["id"] = str(hit["_id"])
                src["chunk_id"] = str(src.get("chunk_id") or hit["_id"])
                results.append(src)
            return results
        except Exception as exc:
            logger.error("Lỗi truy vấn Elasticsearch: %s", exc)
            return []

    def search(
        self,
        query: str,
        top_k: int = 10,
        must_be_effective: bool = False,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """Giao diện chuẩn hóa tương thích cho các bộ evaluator và comparator."""
        return self.search_sparse(query=query, top_k=top_k, must_be_effective=must_be_effective)

    def search_bm25(
        self,
        query: str,
        top_k: int = 10,
        must_be_effective: bool = False,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """Alias tương thích ngược trỏ về search_sparse."""
        return self.search_sparse(query=query, top_k=top_k, must_be_effective=must_be_effective)

    def chunks_by_doc_number(self, doc_number: str, size: int = 5) -> List[Dict[str, Any]]:
        """Nạp các chunk THẬT của một văn bản theo doc_number (để đưa gold vào pool đánh giá
        doc-level). Hậu lọc khớp CHÍNH XÁC doc_number để tránh nhiễu do analyzer."""
        dn = str(doc_number or "").strip()
        if not dn:
            return []
        try:
            # term trên subfield .keyword = khớp CHÍNH XÁC (không qua analyzer tách "52/2014/QH13").
            resp = self.client.search(
                index=self.index_name,
                query={"term": {"doc_number.keyword": dn}},
                size=size,
            )
        except Exception as exc:
            logger.warning("Không nạp được chunk gold theo doc_number '%s': %s", dn, exc)
            return []
        out = []
        for hit in resp["hits"]["hits"]:
            src = hit["_source"]
            src["id"] = str(hit["_id"]); src["chunk_id"] = str(src.get("chunk_id") or hit["_id"])
            out.append(src)
        return out
