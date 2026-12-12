"""
Kiểm thử đơn vị (dữ liệu tổng hợp 100%) cho chống rò rỉ splits, thống kê IR và đối soát RRF.

Phạm vi kiểm chứng:
- `stratified_group_split` + `verify_zero_leakage`: không để trùng bất kỳ văn bản gold nào
  giữa `dev` và `test`, kể cả khi các câu hỏi đa bước liên kết thành chuỗi tài liệu.
- `is_ground_truth_match`: chặn triệt để lỗi so khớp chuỗi con ('15/2099/NĐ-CP' không được
  khớp nhầm với '115/2099/NĐ-CP').
- `evaluate_query`: tính chính xác `Set_Recall@K` và `Completeness@K` cho bài toán đa căn cứ.
- `stats_utils`: kiểm định `paired_permutation_test`, `wilcoxon_signed_rank`,
  `mcnemar_exact_test`, `bootstrap_ci`, `holm_bonferroni` và ghi `results_ledger.csv`.
"""

from __future__ import annotations

import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "src"))

from benchmark.evaluate_rrf import evaluate_query, is_ground_truth_match  # noqa: E402
from benchmark.splits import stratified_group_split, verify_zero_leakage  # noqa: E402
from benchmark.stats_utils import (  # noqa: E402
    append_to_results_ledger,
    bootstrap_ci,
    holm_bonferroni,
    mcnemar_exact_test,
    paired_permutation_test,
    wilcoxon_signed_rank,
)


def test_stratified_group_split_zero_doc_overlap_on_multihop_chains():
    """Các câu hỏi chia sẻ văn bản qua chuỗi A-B, B-C phải nằm cùng một phía dev hoặc test."""
    samples = [
        {"query": "q1", "hop_type": "reference", "ground_truth_docs": [{"doc_number": "01/2099/SYN"}, {"doc_number": "02/2099/SYN"}]},
        {"query": "q2", "hop_type": "reference", "ground_truth_docs": [{"doc_number": "02/2099/SYN"}, {"doc_number": "03/2099/SYN"}]},
    ]
    for i in range(4, 24):
        ht = "temporal" if i % 2 == 0 else "reference"
        samples.append(
            {
                "query": f"q{i}",
                "hop_type": ht,
                "ground_truth_docs": [{"doc_number": f"{i:02d}/2099/SYN"}],
            }
        )

    dev, test = stratified_group_split(samples, dev_ratio=0.25, seed=42)
    report = verify_zero_leakage(dev, test, strict=True)

    assert report["ok"] is True
    assert report["dev_test_overlap_count"] == 0
    assert len(dev) > 0 and len(test) > 0
    assert len(dev) + len(test) == len(samples)


def test_exact_doc_number_matching_blocks_substring_false_positive():
    """Số hiệu '15/2099/NĐ-CP' không được khớp nhầm với '115/2099/NĐ-CP'."""
    cand_wrong = {"chunk_id": "c1", "doc_number": "115/2099/NĐ-CP", "content": "Noi dung gia lap."}
    cand_right = {"chunk_id": "c2", "doc_number": "15/2099/nđ-cp", "content": "Noi dung gia lap."}

    assert is_ground_truth_match(cand_wrong, "15/2099/NĐ-CP", "", match_level="document") is False
    assert is_ground_truth_match(cand_right, "15/2099/NĐ-CP", "", match_level="document") is True


def test_evaluate_query_set_recall_and_completeness():
    """Đo chính xác Set_Recall@K và Completeness@K khi tìm đủ hoặc thiếu căn cứ đa bước."""
    sample = {
        "query": "Cau hoi hai van ban",
        "ground_truth_docs": [
            {"doc_number": "10/2099/SYN-A", "article": ""},
            {"doc_number": "20/2099/SYN-B", "article": ""},
        ],
    }
    ranked_partial = [
        {"chunk_id": "a1", "doc_number": "10/2099/SYN-A"},
        {"chunk_id": "x1", "doc_number": "99/2099/SYN-X"},
    ]
    m_partial = evaluate_query(ranked_partial, sample, [1, 5], match_level="document")
    assert m_partial["Hit@5"] == 1.0
    assert m_partial["Set_Recall@5"] == 0.5
    assert m_partial["Completeness@5"] == 0.0

    ranked_full = [
        {"chunk_id": "a1", "doc_number": "10/2099/SYN-A"},
        {"chunk_id": "b1", "doc_number": "20/2099/SYN-B"},
    ]
    m_full = evaluate_query(ranked_full, sample, [1, 5], match_level="document")
    assert m_full["Set_Recall@1"] == 0.5
    assert m_full["Completeness@1"] == 0.0
    assert m_full["Set_Recall@5"] == 1.0
    assert m_full["Completeness@5"] == 1.0


def test_stats_utils_tests_and_ledger_append(tmp_path):
    """Kiểm định phi tham số phân biệt rõ cặp khác biệt vs giống hệt và ghi ledger đúng chuẩn."""
    base = [0.20, 0.25, 0.15, 0.30, 0.22, 0.18, 0.24, 0.21, 0.19, 0.26] * 3
    better = [v + 0.25 for v in base]

    p_diff = paired_permutation_test(better, base, n_resamples=2000, seed=42)
    p_same = paired_permutation_test(base, base, n_resamples=1000, seed=42)
    assert p_diff < 0.01
    assert p_same == 1.0

    assert wilcoxon_signed_rank(better, base) < 0.01
    assert wilcoxon_signed_rank(base, base) == 1.0

    bin_base = [0] * 15 + [1] * 5
    bin_better = [1] * 18 + [0] * 2
    assert mcnemar_exact_test(bin_better, bin_base) < 0.01
    assert mcnemar_exact_test(bin_base, bin_base) == 1.0

    mean_v, lo, hi = bootstrap_ci(better, n_resamples=1000, seed=42)
    assert lo <= mean_v <= hi

    adj = holm_bonferroni([0.001, 0.04, 0.20])
    assert adj[0] == 0.003
    assert adj[1] == 0.08
    assert adj[2] == 0.20

    ledger = tmp_path / "results_ledger.csv"
    append_to_results_ledger(
        [
            {
                "experiment": "unit_check",
                "dataset": "synthetic",
                "split": "test",
                "mode": "hybrid_graph",
                "n_samples": 30,
                "NDCG@10": 0.6543,
            }
        ],
        ledger_path=ledger,
    )
    with open(ledger, "r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["experiment"] == "unit_check"
    assert rows[0]["NDCG@10"] == "0.6543"
    assert rows[0]["timestamp_utc"] != ""
