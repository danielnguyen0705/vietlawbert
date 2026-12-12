"""
Bộ hàm kiểm định thống kê phi tham số cho Truy xuất Thông tin (IR) và sổ cái kết quả thống nhất.

Trong đánh giá IR (NDCG@K, MRR@K, Hit@K, Set-Recall@K, Completeness@K), phân phối điểm
theo từng truy vấn bị lệch mạnh và bị chặn trong đoạn [0, 1], không thỏa giả định chuẩn
của paired t-test thuần túy. Module này cung cấp đầy đủ bộ kiểm định tiêu chuẩn hội nghị
SIGIR/ACL/EMNLP chỉ bằng NumPy và SciPy:
- `paired_permutation_test`: kiểm định hoán vị ghép cặp (2 phía, hiệu chỉnh Phipson-Smyth).
- `wilcoxon_signed_rank`: kiểm định hạng có dấu Wilcoxon ghép cặp.
- `mcnemar_exact_test`: kiểm định McNemar chính xác cho chỉ số nhị phân (Hit@K, Completeness@K).
- `bootstrap_ci`: khoảng tin cậy 95% theo phương pháp bootstrap.
- `holm_bonferroni`: hiệu chỉnh p-value khi kiểm định đồng thời nhiều giả thuyết.
- `append_to_results_ledger`: ghi kết quả thực nghiệm vào tệp `results_ledger.csv` làm
  nguồn sự thật duy nhất (single source of truth) khi viết khóa luận.
"""

from __future__ import annotations

import csv
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

from configs.paths import BENCHMARK_DIR


LEDGER_COLUMNS: List[str] = [
    "timestamp_utc",
    "git_commit",
    "experiment",
    "dataset",
    "split",
    "mode",
    "n_samples",
    "must_be_effective",
    "reranker",
    "graph_mode",
    "temporal_operator",
    "Hit@1",
    "Hit@5",
    "Hit@10",
    "MRR@10",
    "NDCG@10",
    "MAP@10",
    "Set_Recall@10",
    "Completeness@10",
    "Latency_P95_ms",
    "NDCG10_CI95",
    "p_perm_vs_base",
    "p_wilcoxon_vs_base",
    "p_mcnemar_hit10",
    "notes",
]


def _to_1d_float(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(list(values), dtype=np.float64)
    return arr.reshape(-1)


def paired_permutation_test(
    a: Sequence[float],
    b: Sequence[float],
    n_resamples: int = 10000,
    seed: int = 42,
) -> float:
    """Kiểm định hoán vị ghép cặp hai phía (Paired Randomization Test — Smucker et al., CIKM 2007).

    So sánh hệ thống `a` với `b` trên cùng tập truy vấn. Trả về p-value theo ước lượng
    Phipson-Smyth `(exceed + 1) / (n_resamples + 1)` để tránh p = 0 giả tạo.
    """
    xa, xb = _to_1d_float(a), _to_1d_float(b)
    if len(xa) != len(xb) or len(xa) < 2:
        return 1.0
    diffs = xa - xb
    obs = abs(float(np.mean(diffs)))
    if obs <= 1e-12:
        return 1.0

    rng = np.random.default_rng(seed)
    # Vector hóa theo khối để vừa nhanh vừa tiết kiệm RAM khi n_resamples lớn.
    chunk = 2000
    exceed = 0
    done = 0
    while done < n_resamples:
        cur = min(chunk, n_resamples - done)
        signs = rng.choice((-1.0, 1.0), size=(cur, len(diffs)))
        perm_means = np.abs(np.mean(signs * diffs[None, :], axis=1))
        exceed += int(np.sum(perm_means >= obs - 1e-12))
        done += cur

    return float((exceed + 1) / (n_resamples + 1))


def wilcoxon_signed_rank(a: Sequence[float], b: Sequence[float]) -> float:
    """Kiểm định Wilcoxon Signed-Rank hai phía, xử lý an toàn trường hợp mọi hiệu số bằng 0."""
    xa, xb = _to_1d_float(a), _to_1d_float(b)
    if len(xa) != len(xb) or len(xa) < 2:
        return 1.0
    diffs = xa - xb
    if np.all(np.abs(diffs) <= 1e-12):
        return 1.0
    try:
        res = stats.wilcoxon(xa, xb, zero_method="wilcox", alternative="two-sided")
        p = float(res.pvalue)
        return 1.0 if np.isnan(p) else p
    except ValueError:
        return 1.0


def mcnemar_exact_test(a_binary: Sequence[float], b_binary: Sequence[float]) -> float:
    """Kiểm định McNemar chính xác (binomial hai phía) cho chỉ số nhị phân (Hit@K, Completeness@K).

    Đếm hai ô lệch nhau:
    - `n10`: hệ thống A đúng, hệ thống B sai.
    - `n01`: hệ thống A sai, hệ thống B đúng.
    """
    xa = (_to_1d_float(a_binary) > 0.5).astype(int)
    xb = (_to_1d_float(b_binary) > 0.5).astype(int)
    if len(xa) != len(xb) or len(xa) == 0:
        return 1.0

    n10 = int(np.sum((xa == 1) & (xb == 0)))
    n01 = int(np.sum((xa == 0) & (xb == 1)))
    discordant = n10 + n01
    if discordant == 0:
        return 1.0

    p = stats.binomtest(min(n10, n01), n=discordant, p=0.5, alternative="two-sided").pvalue
    return float(p)


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Tính giá trị trung bình và khoảng tin cậy bootstrap `(mean, ci_low, ci_high)`."""
    x = _to_1d_float(values)
    if len(x) == 0:
        return 0.0, 0.0, 0.0
    mean_val = float(np.mean(x))
    if len(x) == 1:
        return mean_val, mean_val, mean_val

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_resamples, len(x)))
    boot_means = np.mean(x[idx], axis=1)
    alpha = (1.0 - ci) / 2.0
    low = float(np.quantile(boot_means, alpha))
    high = float(np.quantile(boot_means, 1.0 - alpha))
    return mean_val, low, high


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Hiệu chỉnh Holm-Bonferroni cho bài toán so sánh nhiều cặp hệ thống cùng lúc."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda t: t[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        scaled = min(1.0, p_val * (m - rank))
        # Bảo toàn tính đơn điệu tăng theo bước step-down của Holm.
        running_max = max(running_max, scaled)
        adjusted[orig_idx] = running_max
    return adjusted


def compare_paired_metrics(
    name_a: str,
    vals_a: Sequence[float],
    name_b: str,
    vals_b: Sequence[float],
    is_binary: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Tổng hợp đầy đủ kiểm định thống kê khi so sánh hai hệ thống trên cùng tập câu hỏi."""
    xa, xb = _to_1d_float(vals_a), _to_1d_float(vals_b)
    mean_a, lo_a, hi_a = bootstrap_ci(xa, seed=seed)
    mean_b, lo_b, hi_b = bootstrap_ci(xb, seed=seed)
    delta_mean, d_lo, d_hi = bootstrap_ci(xa - xb, seed=seed) if len(xa) == len(xb) and len(xa) > 0 else (0.0, 0.0, 0.0)

    out: Dict[str, Any] = {
        "system_a": name_a,
        "system_b": name_b,
        "n": min(len(xa), len(xb)),
        "mean_a": round(mean_a, 4),
        "ci95_a": f"[{lo_a:.4f}, {hi_a:.4f}]",
        "mean_b": round(mean_b, 4),
        "ci95_b": f"[{lo_b:.4f}, {hi_b:.4f}]",
        "delta": round(delta_mean, 4),
        "delta_ci95": f"[{d_lo:.4f}, {d_hi:.4f}]",
        "p_perm": paired_permutation_test(xa, xb, seed=seed),
        "p_wilcoxon": wilcoxon_signed_rank(xa, xb),
        "p_mcnemar": mcnemar_exact_test(xa, xb) if is_binary else None,
    }
    return out


def _current_git_commit() -> str:
    """Lấy mã commit ngắn hiện tại để gắn dấu vết truy nguồn (fail-soft nếu không phải repo git)."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            timeout=3,
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def append_to_results_ledger(
    rows: Iterable[Dict[str, Any]],
    ledger_path: Optional[str | Path] = None,
) -> Path:
    """Ghi nối tiếp các dòng kết quả chuẩn hóa vào tệp sổ cái `results_ledger.csv`.

    Tự động điền `timestamp_utc` và `git_commit` nếu chưa có; giữ ổn định danh sách cột
    `LEDGER_COLUMNS` để bảng kết quả từ nhiều lần chạy luôn ghép thẳng được vào khóa luận.
    """
    target = Path(ledger_path) if ledger_path is not None else (Path(BENCHMARK_DIR) / "results_ledger.csv")
    target.parent.mkdir(parents=True, exist_ok=True)
    file_exists = target.exists() and target.stat().st_size > 0

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    commit = _current_git_commit()

    with open(target, "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=LEDGER_COLUMNS)
        if not file_exists:
            writer.writeheader()
        for row in rows:
            record = {col: row.get(col, "") for col in LEDGER_COLUMNS}
            if not record["timestamp_utc"]:
                record["timestamp_utc"] = now_iso
            if not record["git_commit"]:
                record["git_commit"] = commit
            writer.writerow(record)
    return target
