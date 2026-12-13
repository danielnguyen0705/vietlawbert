"""
Kiểm thử đơn vị (dữ liệu tổng hợp 100%) cho động cơ truy xuất LegalHybridRetriever v4.

Phạm vi kiểm chứng:
- Tách sạch tập quan hệ tham chiếu (loại bỏ CAN_CU_BAN_HANH và SUA_DOI_BO_SUNG khỏi Tầng 3A).
- Mặc định `must_be_effective=False` ở Tầng 1 và khả năng bật cứng `True` cho baseline.
- Grounded-Bridge Cross-Encoder đưa văn bản bước 2 (doc B không có trong Tầng 1) vào Top-K,
  xóa bỏ trần toán học của RRF cũ.
- Bộ lọc chặn nút hub bậc cao (`max_hub_degree`).
- Chế độ ablation `weighted_rrf`.
- Toán tử hiệu lực thời gian tất định (gắn cảnh báo trên văn bản cũ A và chèn văn bản thay thế B).
- Hành vi fail-soft an toàn khi Neo4j không khả dụng.
"""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, List, Optional

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "src"))

from rag.retriever import LegalHybridRetriever  # noqa: E402


class _FakeEncoder:
    """Bộ mã hóa giả lập trả về vector đơn vị cố định."""

    def encode(self, texts, show_progress_bar=False, normalize_embeddings=False):
        return np.ones((len(texts), 256), dtype=np.float32)


class _FakeQdrant:
    """Qdrant giả lập ghi nhận cờ lọc và hỗ trợ tìm theo tập `doc_numbers`."""

    def __init__(self, all_docs: List[Dict[str, Any]], by_doc: Dict[str, List[Dict[str, Any]]]):
        self.all_docs = all_docs
        self.by_doc = by_doc
        self.last_must_be_effective: Optional[bool] = None

    def search_dense(
        self,
        query_vector,
        collection_name="",
        top_k=50,
        must_be_effective=True,
        doc_numbers=None,
    ):
        self.last_must_be_effective = must_be_effective
        if doc_numbers is not None:
            hits = []
            for dn in doc_numbers:
                hits.extend(self.by_doc.get(dn, []))
            return [dict(h) for h in hits[:top_k]]
        return [dict(h) for h in self.all_docs[:top_k]]


class _FakeESWrapper:
    """Elasticsearch wrapper giả lập hỗ trợ cả tìm toàn kho và tìm giới hạn theo `doc_numbers`."""

    def __init__(self, all_docs: List[Dict[str, Any]], by_doc: Dict[str, List[Dict[str, Any]]]):
        self.client = None
        self.all_docs = all_docs
        self.by_doc = by_doc
        self.last_must_be_effective: Optional[bool] = None

    def search_sparse(
        self,
        query: str,
        top_k: int = 50,
        must_be_effective: bool = False,
        doc_numbers: Optional[List[str]] = None,
    ):
        self.last_must_be_effective = must_be_effective
        if doc_numbers is not None:
            hits = []
            for dn in doc_numbers:
                hits.extend(self.by_doc.get(dn, []))
            return [dict(h) for h in hits[:top_k]]
        return [dict(h) for h in self.all_docs[:top_k]]


class _FakeNeo4jSession:
    def __init__(self, ref_records: List[Dict[str, Any]], temporal_records: List[Dict[str, Any]]):
        self.ref_records = ref_records
        self.temporal_records = temporal_records

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def run(self, query: str, **params):
        if "replacement_doc_number" in query:
            return list(self.temporal_records)
        if "neighbor_degree" in query:
            allowed = set(params.get("rel_types", []))
            cap = int(params.get("max_hub_degree", 500))
            return [
                r
                for r in self.ref_records
                if r.get("rel_type") in allowed and int(r.get("neighbor_degree", 1)) <= cap
            ]
        return list(self.ref_records)


class _FakeNeo4jDriver:
    def __init__(self, ref_records=None, temporal_records=None):
        self.ref_records = ref_records or []
        self.temporal_records = temporal_records or []
        self.closed = False

    def session(self):
        return _FakeNeo4jSession(self.ref_records, self.temporal_records)

    def close(self):
        self.closed = True


class _FakeCrossEncoder:
    """Cross-Encoder giả lập gán logit cao cho chunk chứa từ khóa mục tiêu tổng hợp."""

    def predict(self, pairs):
        scores = []
        for q_text, doc_text in pairs:
            if "MUC_PHAT_CHI_TIET_HOP2" in doc_text and "Căn cứ liên kết" in q_text:
                scores.append(4.2)
            elif "VAN_BAN_THAY_THE_MOI" in doc_text:
                scores.append(4.5)
            elif "MO_NEO_CHINH_A" in doc_text:
                scores.append(3.8)
            else:
                scores.append(1.0)
        return np.asarray(scores, dtype=np.float32)


def test_clean_relation_separation():
    """Đảm bảo CAN_CU_BAN_HANH bị loại khỏi Tầng 3A, còn SUA_DOI_BO_SUNG cho phép duyệt 2 chiều A <-> B."""
    assert "CAN_CU_BAN_HANH" not in LegalHybridRetriever.REFERENCE_RELATIONS
    assert "SUA_DOI_BO_SUNG" in LegalHybridRetriever.REFERENCE_RELATIONS
    assert "QUY_DINH_CHI_TIET_HUONG_DAN" in LegalHybridRetriever.REFERENCE_RELATIONS
    assert set(LegalHybridRetriever.TEMPORAL_RELATIONS) == {"THAY_THE", "BAI_BO", "SUA_DOI_BO_SUNG"}


def test_grounded_bridge_ce_lifts_hop2_and_filters_hubs():
    """Grounded-Bridge CE phải đưa văn bản hướng dẫn bước 2 vào Top-3 và bỏ qua nút hub bậc cao."""
    stage1_docs = [
        {"chunk_id": "synA_art_1", "doc_number": "01/2099/SYN-A", "content": "MO_NEO_CHINH_A quy dinh khung."},
        {"chunk_id": "synD_art_1", "doc_number": "04/2099/SYN-D", "content": "Van ban nhieu 1."},
        {"chunk_id": "synE_art_1", "doc_number": "05/2099/SYN-E", "content": "Van ban nhieu 2."},
    ]
    by_doc = {
        "02/2099/SYN-B": [
            {
                "chunk_id": "synB_art_7",
                "doc_number": "02/2099/SYN-B",
                "content": "MUC_PHAT_CHI_TIET_HOP2 huong dan thi hanh cu the.",
            }
        ],
        "99/2099/SYN-HUB": [
            {
                "chunk_id": "synHub_art_1",
                "doc_number": "99/2099/SYN-HUB",
                "content": "MUC_PHAT_CHI_TIET_HOP2 nhung la nut hub bac cao.",
            }
        ],
    }
    neo = _FakeNeo4jDriver(
        ref_records=[
            {
                "seed_dn": "01/2099/SYN-A",
                "neighbor_doc_number": "02/2099/SYN-B",
                "rel_type": "QUY_DINH_CHI_TIET_HUONG_DAN",
                "neighbor_degree": 4,
            },
            {
                "seed_dn": "01/2099/SYN-A",
                "neighbor_doc_number": "99/2099/SYN-HUB",
                "rel_type": "QUY_DINH_CHI_TIET_HUONG_DAN",
                "neighbor_degree": 9999,
            },
        ]
    )
    qdrant = _FakeQdrant(stage1_docs, by_doc)
    es = _FakeESWrapper(stage1_docs, by_doc)
    ret = LegalHybridRetriever(
        qdrant_wrapper=qdrant,
        es_retriever=es,
        encoder_model=_FakeEncoder(),
        reranker_model=_FakeCrossEncoder(),
        neo4j_driver=neo,
    )

    results = ret.retrieve(
        "Muc phat chi tiet theo van ban huong dan?",
        top_k=3,
        use_expansion=True,
        graph_exp_mode="grounded_bridge_ce",
        use_temporal_operator=False,
    )
    top_docs = [r["doc_number"] for r in results]

    assert qdrant.last_must_be_effective is False
    assert es.last_must_be_effective is False
    assert "02/2099/SYN-B" in top_docs[:2]
    assert "99/2099/SYN-HUB" not in top_docs
    hop2_item = next(r for r in results if r["doc_number"] == "02/2099/SYN-B")
    assert hop2_item["from_expansion"] is True
    assert hop2_item["bridge_seed_doc"] == "01/2099/SYN-A"


def test_deterministic_temporal_operator_annotates_and_injects_replacement():
    """Toán tử thời gian phải gắn cảnh báo trên văn bản cũ A và đưa văn bản thay thế B lên đầu bảng."""
    stage1_docs = [
        {"chunk_id": "oldA_art_5", "doc_number": "10/2090/SYN-OLD", "content": "MO_NEO_CHINH_A ban cu."},
        {"chunk_id": "other_art_1", "doc_number": "11/2090/SYN-X", "content": "Noi dung khac."},
    ]
    by_doc = {
        "88/2099/SYN-NEW": [
            {
                "chunk_id": "newB_art_5",
                "doc_number": "88/2099/SYN-NEW",
                "content": "VAN_BAN_THAY_THE_MOI dang co hieu luc.",
            }
        ]
    }
    neo = _FakeNeo4jDriver(
        temporal_records=[
            {
                "target_dn": "10/2090/SYN-OLD",
                "replacement_doc_number": "88/2099/SYN-NEW",
                "rel_type": "THAY_THE",
                "replacement_status": "Còn hiệu lực",
                "effective_from": "2099-01-01",
            }
        ]
    )
    ret = LegalHybridRetriever(
        qdrant_wrapper=_FakeQdrant(stage1_docs, by_doc),
        es_retriever=_FakeESWrapper(stage1_docs, by_doc),
        encoder_model=_FakeEncoder(),
        reranker_model=_FakeCrossEncoder(),
        neo4j_driver=neo,
    )

    results = ret.retrieve(
        "Quy dinh moi nhat thay the van ban 10/2090/SYN-OLD?",
        top_k=3,
        use_expansion=False,
        use_temporal_operator=True,
    )
    by_dn = {r["doc_number"]: r for r in results}

    assert "88/2099/SYN-NEW" in by_dn
    assert by_dn["88/2099/SYN-NEW"]["from_temporal_operator"] is True
    assert by_dn["88/2099/SYN-NEW"]["replaces_doc"] == "10/2090/SYN-OLD"
    assert "ĐÃ BỊ THAY THẾ BỞI 88/2099/SYN-NEW" in by_dn["10/2090/SYN-OLD"]["temporal_warning"]


def test_weighted_rrf_and_fail_soft_when_neo4j_unavailable():
    """Chế độ weighted_rrf chạy ổn định không cần Cross-Encoder và fail-soft khi Neo4j tắt."""
    stage1_docs = [
        {"chunk_id": "syn1_art_1", "doc_number": "01/2099/SYN", "content": "Noi dung thu nghiem 1."},
        {"chunk_id": "syn2_art_1", "doc_number": "02/2099/SYN", "content": "Noi dung thu nghiem 2."},
    ]
    qdrant = _FakeQdrant(stage1_docs, {})
    es = _FakeESWrapper(stage1_docs, {})
    ret = LegalHybridRetriever(
        qdrant_wrapper=qdrant,
        es_retriever=es,
        encoder_model=_FakeEncoder(),
        reranker_model="",
        neo4j_driver=False,
    )

    res = ret.retrieve(
        "Cau hoi kiem thu",
        top_k=2,
        must_be_effective=True,
        use_expansion=True,
        graph_exp_mode="weighted_rrf",
        use_temporal_operator=True,
    )
    assert len(res) == 2
    assert qdrant.last_must_be_effective is True
    assert es.last_must_be_effective is True


def test_graph_audit_fixes_snippet_no_cosine_leak_and_rank_tail_promotion():
    """Kiểm chứng 4 bản vá kiểm toán Graph-RAG: bỏ [META] ở snippet, không rò cosine, đôn B ngoài Top-K, không bơm chunk BAI_BO."""
    from rag.retriever import _extract_clean_snippet

    # 1) _extract_clean_snippet phải bỏ tiền tố [META] để CE đọc được nội dung thực
    meta_chunk = {
        "content": (
            "[META] Văn bản: 01/2099/SYN | Tiêu đề: Luật giả lập | Cơ quan: Quốc hội | Hiệu lực: 2099\n"
            "[HIERARCHY] Điều 5. Xử phạt vi phạm\n"
            "[CONTENT] Phạt tiền từ 5 triệu đồng đến 10 triệu đồng đối với hành vi giả lập."
        )
    }
    snip = _extract_clean_snippet(meta_chunk, max_chars=180)
    assert "[META]" not in snip
    assert "Điều 5" in snip and "Phạt tiền" in snip

    # 2) Non-graph baseline không bị rò rỉ Node2Vec cosine dù alpha > 0 và graph_cache có vector
    stage1_docs = [
        {"chunk_id": "oldA_art_5", "doc_number": "10/2090/SYN-OLD", "content": "MO_NEO_CHINH_A ban cu."},
        {"chunk_id": "mid1_art_1", "doc_number": "11/2090/SYN-1", "content": "Noi dung trung gian 1."},
        {"chunk_id": "mid2_art_1", "doc_number": "12/2090/SYN-2", "content": "Noi dung trung gian 2."},
        {"chunk_id": "newB_art_5", "doc_number": "88/2099/SYN-NEW", "content": "Noi dung thay the nam o cuoi pool."},
    ]
    by_doc = {
        "88/2099/SYN-NEW": [stage1_docs[3]],
        "77/2099/SYN-REPEAL": [{"chunk_id": "rep_1", "doc_number": "77/2099/SYN-REPEAL", "content": "Danh muc bai bo."}],
    }
    neo = _FakeNeo4jDriver(
        temporal_records=[
            {"target_dn": "10/2090/SYN-OLD", "replacement_doc_number": "88/2099/SYN-NEW", "rel_type": "THAY_THE"},
            {"target_dn": "10/2090/SYN-OLD", "replacement_doc_number": "77/2099/SYN-REPEAL", "rel_type": "BAI_BO"},
        ]
    )
    ret = LegalHybridRetriever(
        qdrant_wrapper=_FakeQdrant(stage1_docs, by_doc),
        es_retriever=_FakeESWrapper(stage1_docs, by_doc),
        encoder_model=_FakeEncoder(),
        reranker_model="",
        neo4j_driver=neo,
    )
    ret.alpha = 0.25
    ret._graph_cache_loaded = True
    ret.graph_cache = {"oldA_art_5": np.ones(128, dtype=np.float32), "mid1_art_1": np.ones(128, dtype=np.float32)}

    base_res = ret.retrieve("Cau hoi", top_k=2, use_expansion=False, use_temporal_operator=False)
    assert all(float(r.get("graph_boost", 0.0)) == 0.0 for r in base_res)

    # 3) Văn bản thay thế B kẹt ở hạng 4 (> top_k=2) phải được đôn vào Top-2; còn BAI_BO chỉ gắn cảnh báo, không chèn chunk
    temp_res = ret.retrieve("Cau hoi", top_k=2, use_expansion=False, use_temporal_operator=True)
    temp_docs = [r["doc_number"] for r in temp_res]
    assert "88/2099/SYN-NEW" in temp_docs
    assert "77/2099/SYN-REPEAL" not in temp_docs
    old_row = next(r for r in temp_res if r["doc_number"] == "10/2090/SYN-OLD")
    assert "77/2099/SYN-REPEAL" in old_row.get("temporal_warning", "")


def test_temporal_operator_abstains_cleanly_when_replacement_lacks_full_text():
    """Khi văn bản thay thế B trên Neo4j chưa có toàn văn (has_full_text=False), gắn cảnh báo trung thực và không gọi ES vô ích."""
    stage1_docs = [
        {"chunk_id": "oldA_1", "doc_number": "10/2090/SYN-OLD", "content": "Van ban cu A."},
        {"chunk_id": "other_1", "doc_number": "11/2090/SYN-X", "content": "Van ban khac."},
    ]
    neo = _FakeNeo4jDriver(
        temporal_records=[
            {
                "target_dn": "10/2090/SYN-OLD",
                "replacement_doc_number": "99/2099/SYN-EMPTY",
                "rel_type": "THAY_THE",
                "replacement_status": "Còn hiệu lực",
                "effective_from": "2099-01-01",
                "replacement_has_full_text": False,
            }
        ]
    )
    ret = LegalHybridRetriever(
        qdrant_wrapper=_FakeQdrant(stage1_docs, {}),
        es_retriever=_FakeESWrapper(stage1_docs, {}),
        encoder_model=_FakeEncoder(),
        reranker_model="",
        neo4j_driver=neo,
    )
    res = ret.retrieve("Hoi van ban cu", top_k=2, use_expansion=False, use_temporal_operator=True)
    old_row = next(r for r in res if r["doc_number"] == "10/2090/SYN-OLD")
    assert "99/2099/SYN-EMPTY" in old_row["temporal_warning"]
    assert "chưa có toàn văn trong kho" in old_row["temporal_warning"]
    assert old_row["superseded_by"][0]["has_full_text"] is False


def test_hin_builder_preserves_empty_doc_metadata_and_relations_without_chunks(tmp_path):
    """HINGraphBuilder phải giữ metadata (has_full_text=False) và cạnh Lược đồ của bản EMPTY nhưng không cắt Chunk."""
    import json
    from database.build_hin_graph import HINGraphBuilder

    class _MockNeoClient:
        def __init__(self):
            self.docs, self.rels, self.chunks = [], [], []
            self._dropped_total = 0

        def execute_batch(self, cypher, batch, batch_size=500):
            if "MERGE (d:LawDocument" in cypher and "d.has_full_text" in cypher:
                self.docs.extend(batch)
            elif "LEGAL_RELATION" in cypher:
                self.rels.extend(batch)
            elif "MERGE (c:Chunk" in cypher:
                self.chunks.extend(batch)
            return len(batch)

    shard = tmp_path / "syn_empty_shard.jsonl"
    rec = {
        "doc_id": "999001",
        "doc_number": "12/2099/SYN-EMPTY",
        "title": "Quyet dinh gia lap chua co toan van",
        "html_status": "EMPTY",
        "full_text": "",
        "relationships": [
            {"target_id": "999002", "edge_type": "THAY_THE", "direction": "OUTGOING"},
        ],
    }
    shard.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")

    mock_cli = _MockNeoClient()
    builder = HINGraphBuilder(neo4j_client=mock_cli)
    builder.build_from_stream(shard, parse_chunks=True, id_map={"999002": "01/2090/SYN-OLD"}, latest_vbhn={})

    assert len(mock_cli.docs) == 1
    assert mock_cli.docs[0]["doc_number"] == "12/2099/SYN-EMPTY"
    assert mock_cli.docs[0]["has_full_text"] is False
    assert len(mock_cli.rels) == 1
    assert mock_cli.rels[0]["relation_type"] == "THAY_THE"
    assert len(mock_cli.chunks) == 0


def test_sigmoid_scale_preserves_top_anchors_and_blocks_low_ce_noise():
    """Kiểm định thang điểm Sigmoid [0, 1] của bge-reranker-v2-m3: bảo vệ mỏ neo mạnh và chặn hàng xóm/thay thế nhiễu."""

    class _FakeSigmoidCE:
        def predict(self, pairs, **_kwargs):
            out = []
            for _q, doc_text in pairs:
                if "ANCHOR_A" in doc_text:
                    out.append(0.85)
                elif "ANCHOR_C" in doc_text:
                    out.append(0.60)
                elif "HOP2_RELEVANT" in doc_text:
                    out.append(0.72)
                elif "NOISE_NEIGHBOR" in doc_text or "NOISE_REPLACE" in doc_text:
                    out.append(0.02)
                else:
                    out.append(0.10)
            return np.asarray(out, dtype=np.float32)

    stage1_docs = [
        {"chunk_id": "a1", "doc_number": "01/2099/SYN-A", "content": "ANCHOR_A quy dinh goc."},
        {"chunk_id": "c1", "doc_number": "03/2099/SYN-C", "content": "ANCHOR_C quy dinh lien quan."},
    ]
    by_doc = {
        "02/2099/SYN-BREL": [{"chunk_id": "b1", "doc_number": "02/2099/SYN-BREL", "content": "HOP2_RELEVANT chi tiet."}],
        "04/2099/SYN-BNOISE": [{"chunk_id": "n1", "doc_number": "04/2099/SYN-BNOISE", "content": "NOISE_NEIGHBOR lac de."}],
        "05/2099/SYN-TNOISE": [{"chunk_id": "t1", "doc_number": "05/2099/SYN-TNOISE", "content": "NOISE_REPLACE lac de."}],
    }
    neo = _FakeNeo4jDriver(
        ref_records=[
            {"seed_dn": "01/2099/SYN-A", "neighbor_doc_number": "02/2099/SYN-BREL", "rel_type": "QUY_DINH_CHI_TIET_HUONG_DAN", "neighbor_degree": 3},
            {"seed_dn": "01/2099/SYN-A", "neighbor_doc_number": "04/2099/SYN-BNOISE", "rel_type": "QUY_DINH_CHI_TIET_HUONG_DAN", "neighbor_degree": 3},
        ],
        temporal_records=[
            {"target_dn": "01/2099/SYN-A", "replacement_doc_number": "05/2099/SYN-TNOISE", "rel_type": "THAY_THE", "replacement_status": "Còn hiệu lực"},
        ],
    )
    ret = LegalHybridRetriever(
        qdrant_wrapper=_FakeQdrant(stage1_docs, by_doc),
        es_retriever=_FakeESWrapper(stage1_docs, by_doc),
        encoder_model=_FakeEncoder(),
        reranker_model=_FakeSigmoidCE(),
        neo4j_driver=neo,
    )

    res = ret.retrieve(
        "Cau hoi kiem dinh thang Sigmoid",
        top_k=3,
        use_expansion=True,
        graph_exp_mode="grounded_bridge_ce",
        graph_exp_weight=0.5,
        use_temporal_operator=True,
    )
    docs = [r["doc_number"] for r in res]
    assert docs[0] == "01/2099/SYN-A"
    assert docs[1] == "02/2099/SYN-BREL"
    assert docs[2] == "03/2099/SYN-C"
    assert "04/2099/SYN-BNOISE" not in docs
    assert "05/2099/SYN-TNOISE" not in docs


