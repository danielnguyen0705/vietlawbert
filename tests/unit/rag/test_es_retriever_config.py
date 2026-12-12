"""
Kiểm thử đơn vị (dữ liệu tổng hợp 100%) cho cấu hình hiệu năng LegalElasticsearchRetriever.

Phạm vi kiểm chứng:
- Mặc định `use_shingle=False` để tránh phình chỉ mục 2–3 gram gây vượt ngưỡng SLA P95.
- Có thể bật lại `use_shingle=True` cho thí nghiệm đối chứng (ablation).
- `search_sparse` truyền `track_total_hits=False`, tôn trọng `must_be_effective` và hỗ trợ
  lọc chính xác theo `doc_number.keyword` khi mở rộng đồ thị.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "src"))

from rag.es_retriever import LegalElasticsearchRetriever  # noqa: E402


class _FakeESIndices:
    def __init__(self):
        self.created_settings = None
        self.created_mappings = None

    def exists(self, index):
        return False

    def create(self, index, settings=None, mappings=None, body=None):
        self.created_settings = settings or (body or {}).get("settings")
        self.created_mappings = mappings or (body or {}).get("mappings")


class _FakeESClient:
    def __init__(self):
        self.indices = _FakeESIndices()
        self.last_search_kwargs = None

    def search(self, **kwargs):
        self.last_search_kwargs = kwargs
        return {
            "hits": {
                "hits": [
                    {
                        "_id": "syn_1",
                        "_score": 12.5,
                        "_source": {
                            "chunk_id": "syn_1",
                            "doc_number": "01/2099/SYN",
                            "content": "Noi dung thu nghiem ES.",
                        },
                    }
                ]
            }
        }


def _make_retriever(use_shingle: bool = False, num_shards: int = 2):
    ret = LegalElasticsearchRetriever.__new__(LegalElasticsearchRetriever)
    ret.index_name = "test_idx"
    ret.num_shards = num_shards
    ret.use_shingle = use_shingle
    ret.client = _FakeESClient()
    return ret


def test_index_settings_default_disables_shingle():
    """Chỉ mục mặc định tắt shingle để tối ưu độ trễ P95 và đặt đúng số shard."""
    ret = _make_retriever(use_shingle=False, num_shards=2)
    ret._ensure_index_and_analyzer()
    settings = ret.client.indices.created_settings
    filters = settings["analysis"]["analyzer"]["vietnamese_legal_analyzer"]["filter"]

    assert settings["number_of_shards"] == 2
    assert "legal_shingle" not in filters


def test_index_settings_optional_shingle_for_ablation():
    """Khi chủ động bật `use_shingle=True`, bộ lọc shingle vẫn được gắn vào analyzer."""
    ret = _make_retriever(use_shingle=True, num_shards=1)
    ret._ensure_index_and_analyzer()
    settings = ret.client.indices.created_settings
    filters = settings["analysis"]["analyzer"]["vietnamese_legal_analyzer"]["filter"]

    assert settings["number_of_shards"] == 1
    assert "legal_shingle" in filters


def test_search_sparse_passes_track_total_hits_and_doc_numbers_filter():
    """`search_sparse` gửi `track_total_hits=False`, lọc `doc_number.keyword` và cờ hiệu lực chính xác."""
    ret = _make_retriever()
    hits = ret.search_sparse(
        query="cau hoi kiem thu",
        top_k=10,
        must_be_effective=False,
        doc_numbers=["01/2099/SYN", "02/2099/SYN"],
    )
    kwargs = ret.client.last_search_kwargs
    filt = kwargs["query"]["bool"]["filter"]

    assert len(hits) == 1
    assert kwargs["track_total_hits"] is False
    assert {"terms": {"doc_number.keyword": ["01/2099/SYN", "02/2099/SYN"]}} in filt
    assert {"term": {"is_effective": True}} not in filt
