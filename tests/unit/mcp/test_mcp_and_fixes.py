"""
Kiểm thử đơn vị (dữ liệu tổng hợp 100%) cho tầng MCP chuẩn hóa và các bản sửa lỗi trọng yếu.

Phạm vi kiểm chứng:
- `legal_retrieval_mcp`: chuyển tiếp `domain`, `use_graph`, phơi bày cảnh báo thời gian v4
  và xử lý lỗi có cấu trúc.
- `legal_graph_mcp`: duyệt BFS đa bước (`max_hops=2`), loại bỏ cạnh hub `CAN_CU_BAN_HANH`
  mặc định và chống chu trình.
- `legal_validator_mcp`: thẩm định hiệu lực theo mốc lịch sử `target_date` (bỏ qua văn bản
  thay thế chỉ mới có hiệu lực sau mốc xét).
- `llm_judge`: khi API lỗi, gắn cờ `judge_failed=True` và KHÔNG chèn điểm giả 0,50 vào trung bình.
- `logging_config`: tách namespace theo `log_filename` để tránh ghi chéo FileHandler.
- `ocr_clean`: giữ nguyên điều luật chứa cụm từ "chức vụ" / "chữ ký số" không có dấu hai chấm.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "src"))

from benchmark.llm_judge import LegalLLMJudge  # noqa: E402
from configs.logging_config import get_subsystem_logger  # noqa: E402
from mcp_servers.legal_graph_mcp import TraceLineageInput, trace_legal_lineage  # noqa: E402
from mcp_servers.legal_retrieval_mcp import SearchLegalClausesInput, search_legal_clauses  # noqa: E402
from mcp_servers.legal_validator_mcp import CheckStatusInput, check_document_status  # noqa: E402
from preprocess.ocr_clean import clean_ocr_text  # noqa: E402


class _StubRetriever:
    def __init__(self):
        self.last_query = ""
        self.last_kwargs = {}

    def retrieve(self, query, top_k=5, must_be_effective=None, use_expansion=True, use_temporal_operator=True):
        self.last_query = query
        self.last_kwargs = {
            "top_k": top_k,
            "must_be_effective": must_be_effective,
            "use_expansion": use_expansion,
            "use_temporal_operator": use_temporal_operator,
        }
        return [
            {
                "chunk_id": "syn_1",
                "doc_number": "10/2099/SYN",
                "hierarchy_path": "Dieu 1",
                "content": "Noi dung thu nghiem MCP.",
                "final_rerank_score": 3.21,
                "temporal_warning": "[ĐÃ BỊ THAY THẾ BỞI 99/2099/SYN]",
                "from_temporal_operator": False,
                "bridge_seed_doc": "01/2099/SYN",
            }
        ]


def test_mcp_retrieval_wires_domain_and_v4_metadata():
    stub = _StubRetriever()
    out = search_legal_clauses(
        SearchLegalClausesInput(query="Muc phat vi pham?", domain="giao thông", top_k=3, use_graph=True),
        stub,
    )
    assert "[giao thông]" in stub.last_query
    assert stub.last_kwargs["use_expansion"] is True
    assert stub.last_kwargs["use_temporal_operator"] is True
    assert len(out.hits) == 1
    assert out.hits[0].temporal_warning == "[ĐÃ BỊ THAY THẾ BỞI 99/2099/SYN]"
    assert out.hits[0].bridge_seed_doc == "01/2099/SYN"


def test_mcp_graph_multihop_bfs_and_hub_exclusion():
    adj = {
        "01/2099/SYN-A": [
            {"rel_type": "CAN_CU_BAN_HANH", "neighbor_doc_number": "00/2090/HUB", "direction": "out"},
            {"rel_type": "QUY_DINH_CHI_TIET_HUONG_DAN", "neighbor_doc_number": "02/2099/SYN-B", "direction": "in"},
        ],
        "02/2099/SYN-B": [
            {"rel_type": "DAN_CHIEU", "neighbor_doc_number": "03/2099/SYN-C", "direction": "out"},
            {"rel_type": "DAN_CHIEU", "neighbor_doc_number": "01/2099/SYN-A", "direction": "out"},
        ],
    }

    def _run(doc_number: str):
        return adj.get(doc_number, [])

    out = trace_legal_lineage(TraceLineageInput(doc_number="01/2099/SYN-A", max_hops=2, exclude_hubs=True), _run)
    rel_docs = {(r.neighbor_doc_number, r.hop) for r in out.relations}
    assert ("00/2090/HUB", 1) not in rel_docs
    assert ("02/2099/SYN-B", 1) in rel_docs
    assert ("03/2099/SYN-C", 2) in rel_docs


def test_mcp_validator_respects_target_date():
    def _run(doc_number: str):
        return [
            {"rel_type": "THAY_THE", "neighbor_doc_number": "99/2099/NĐ-CP", "effective_from": "2025-01-01"}
        ]

    # Tại mốc năm 2022 (trước khi văn bản thay thế 2025 có hiệu lực), văn bản cũ vẫn còn hiệu lực.
    res_past = check_document_status(
        CheckStatusInput(doc_number="10/2019/NĐ-CP", target_date="2022-06-01"),
        _run,
    )
    assert res_past.status == "CON_HIEU_LUC"

    # Tại mốc năm 2026 (sau khi văn bản thay thế có hiệu lực), văn bản cũ đã hết hiệu lực.
    res_now = check_document_status(
        CheckStatusInput(doc_number="10/2019/NĐ-CP", target_date="2026-06-01"),
        _run,
    )
    assert res_now.status == "HET_HIEU_LUC"
    assert res_now.superseded_by == "99/2099/NĐ-CP"


def test_llm_judge_does_not_poison_mean_with_fake_050(tmp_path):
    class _FailingCompletions:
        def create(self, **kwargs):
            raise RuntimeError("Synthetic API timeout")

    class _FailingChat:
        completions = _FailingCompletions()

    class _FailingClient:
        chat = _FailingChat()

    judge = LegalLLMJudge.__new__(LegalLLMJudge)
    judge.model = "mock"
    judge.client = _FailingClient()

    summary = judge.evaluate_benchmark_results(
        [{"query": "Cau hoi?", "answer": "Tra loi.", "retrieved_contexts": [{"content": "Can cu."}]}],
        output_csv=tmp_path / "judge.csv",
    )
    assert summary["Valid_Judge_Samples"] == 0
    assert summary["Failed_Judge_Samples"] == 1
    assert summary["Mean_Faithfulness"] == 0.0


def test_logging_config_isolates_subsystem_loggers():
    log_a = get_subsystem_logger("unit_iso", "module_a")
    log_b = get_subsystem_logger("unit_iso", "module_b")
    assert log_a is not log_b
    assert log_a.name != log_b.name


def test_ocr_clean_preserves_statutory_clause_with_chuc_vu():
    text = (
        "Cơ quan phát hành: VĂN PHÒNG CHÍNH PHỦ\n"
        "Điều 5. Trách nhiệm của người có chức vụ, quyền hạn khi ký chữ ký số trong giao dịch điện tử.\n"
    )
    cleaned, stats = clean_ocr_text(text)
    assert stats["dropped_signature"] == 1
    assert "Điều 5. Trách nhiệm của người có chức vụ" in cleaned
