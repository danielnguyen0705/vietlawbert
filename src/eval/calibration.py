#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Công cụ hiệu chuẩn chấm mù bởi người thật cho LLM-as-a-Judge (RQ4 — Bảng 4.12).

Hỗ trợ trọn quy trình 2 bước (mặc định 5 người chấm × 30 câu = 150 lượt, đúng 3 người/câu):
1. `split`: Chia ngẫu nhiên cân bằng (Balanced Incomplete Block Design) bộ 50 câu từ
   `rq4_llm_judge_sample_details.csv` thành 5 phiếu chấm mù (`annotator_01.csv`..`05.csv`),
   ẩn hoàn toàn điểm và lý do của LLM, kèm tệp hướng dẫn `RUBRIC_HUONG_DAN_CHAM.md`.
2. `score`: Gom các phiếu đã chấm tay, tính:
   - Krippendorff's alpha (thang thứ bậc) trên toàn bộ nhóm người chấm
   - Weighted Cohen's kappa (bậc hai) trung bình giữa các cặp người chấm
   - Tương quan Spearman rho (kèm p-value và 95% CI Fisher-z) & Weighted Cohen's kappa
     giữa điểm đồng thuận người chấm (trung vị 3 người) và LLM-as-a-Judge
   - Xuất `human_calibration_summary.csv` và `human_vs_llm_disagreements.csv`.

Cách dùng:
    PYTHONPATH=src python3 -m eval.calibration split --input outputs/benchmark/results/rq4_llm_judge_sample_details.csv
    PYTHONPATH=src python3 -m eval.calibration verify --llm-csv outputs/benchmark/results/rq4_llm_judge_sample_details.csv
    PYTHONPATH=src python3 -m eval.calibration score --sheets-dir outputs/calibration/sheets --llm-csv outputs/benchmark/results/rq4_llm_judge_sample_details.csv
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LLM_CSV = ROOT / "outputs" / "benchmark" / "results" / "rq4_llm_judge_sample_details.csv"
DEFAULT_SHEETS_DIR = ROOT / "outputs" / "calibration" / "sheets"
DEFAULT_OUT_DIR = ROOT / "outputs" / "calibration" / "results"

RUBRIC_MD = """# Hướng dẫn Chấm mù Hiệu chuẩn Hệ thống Hỏi đáp Pháp lý VietLawBERT

Mỗi phiếu gồm **30 câu hỏi** (trộn ngẫu nhiên thứ tự). Với mỗi câu, đọc kỹ **Câu hỏi (`Query`)**, **5 đoạn Ngữ cảnh truy xuất (`Retrieved_Contexts`, gồm cả cảnh báo hiệu lực Neo4j nếu có)** và **Câu trả lời của hệ thống (`Generated_Answer`)**, rồi điền đúng thang **3 mức: `0`, `0.5`, hoặc `1`** vào 3 cột điểm:

| Cột cần điền | `1` (Đạt hoàn toàn) | `0.5` (Đạt một phần) | `0` (Không đạt) |
| --- | --- | --- | --- |
| **`Human_Faithfulness`** | Mọi luận điểm và cảnh báo hiệu lực bám sát hoàn toàn ngữ cảnh cung cấp, không bịa điều luật, không đọc nhầm ngày hiệu lực. | Phần lõi bám sát ngữ cảnh nhưng có 1 chi tiết suy diễn ngoài tài liệu hoặc ghi nhầm nhẹ siêu dữ liệu. | Bịa điều luật/số hiệu không có trong ngữ cảnh hoặc mâu thuẫn trực tiếp với nội dung trích dẫn. |
| **`Human_Relevance`** | Trả lời trực tiếp, đầy đủ và cô đọng đúng trọng tâm câu hỏi người dùng. | Trả lời được một phần trọng tâm, còn thiếu ý hoặc trình bày lan man sang văn bản ít liên quan. | Lạc đề hoàn toàn, hoặc từ chối trả lời dù ngữ cảnh có đủ thông tin. |
| **`Human_Precision`** | Đa số ngữ cảnh (từ 4/5 đoạn trở lên) liên quan trực tiếp và hữu ích để trả lời câu hỏi. | Khoảng 2–3/5 đoạn hữu ích, còn lại nhiễu hoặc cắt cụt. | 0–1/5 đoạn hữu ích (ngữ cảnh gần như lạc đề hoàn toàn). |

### Cột tùy chọn
- **`Human_Error_Tags`**: Ghi `NONE` nếu không lỗi, hoặc ghi mã lỗi (phân cách bởi `;`): `E1` Sai cấp TW/ĐP | `E2` Sai mức phạt | `E3` Sai điều/khoản | `E4` Sai phiên bản/sửa đổi | `E5` Lệch lĩnh vực | `E6` Sai loại VB | `E7` Sai ngày/hiệu lực | `E8` Sai loại yêu cầu | `E9` Cắt cụt/thiếu ý | `E10` Không truy hồi được.
- **`Human_Note`**: Ghi chú ngắn 1 câu nếu gặp ca đặc biệt.

> **Nguyên tắc chấm mù:** Chấm độc lập, không trao đổi điểm với cộng tác viên khác trước khi nộp phiếu.
"""

METRICS = [
    ("Faithfulness", "Human_Faithfulness", "Faithfulness"),
    ("Answer_Relevance", "Human_Relevance", "Answer_Relevance"),
    ("Context_Precision", "Human_Precision", "Context_Precision"),
]


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _parse_float(val: Optional[str]) -> Optional[float]:
    if val is None:
        return None
    s = str(val).strip().replace(",", ".")
    if not s:
        return None
    try:
        x = float(s)
    except ValueError:
        return None
    return None if (math.isnan(x) or math.isinf(x)) else x


def _discretize_3level(x: float) -> int:
    """Ánh xạ điểm liên tục [0, 1] sang thang thứ bậc 3 mức {0, 1, 2} tương ứng {0.0, 0.5, 1.0}."""
    if x < 0.35:
        return 0
    if x <= 0.75:
        return 1
    return 2


def weighted_cohen_kappa(y1: Sequence[int], y2: Sequence[int], n_classes: int = 3) -> float:
    """Tính Weighted Cohen's kappa (trọng số bậc hai) cho thang thứ bậc `0..n_classes-1`."""
    n = len(y1)
    if n == 0:
        return float("nan")
    O = np.zeros((n_classes, n_classes), dtype=float)
    for a, b in zip(y1, y2):
        O[int(a), int(b)] += 1.0
    O /= n
    r_marg = O.sum(axis=1)
    c_marg = O.sum(axis=0)
    E = np.outer(r_marg, c_marg)
    W = np.zeros((n_classes, n_classes), dtype=float)
    denom_w = float((n_classes - 1) ** 2)
    for i in range(n_classes):
        for j in range(n_classes):
            W[i, j] = ((i - j) ** 2) / denom_w
    exp_d = float((W * E).sum())
    if exp_d <= 1e-12:
        return 1.0 if float((W * O).sum()) <= 1e-12 else 0.0
    return float(1.0 - (W * O).sum() / exp_d)


def krippendorff_alpha_ordinal(matrix: np.ndarray) -> float:
    """Tính Krippendorff's alpha thang khoảng/thứ bậc (trọng số bình phương) trên ma trận (n_raters, n_items) có NaN."""
    # Chuẩn hóa về ma trận đồng xuất hiện giá trị rời rạc {0, 1, 2} (tương ứng 0.0, 0.5, 1.0)
    n_items = matrix.shape[1]
    levels = [0, 1, 2]
    k = len(levels)
    coinc = np.zeros((k, k), dtype=float)

    for u in range(n_items):
        vals = [int(v) for v in matrix[:, u] if not np.isnan(v)]
        m_u = len(vals)
        if m_u < 2:
            continue
        for i in range(m_u):
            for j in range(m_u):
                if i == j:
                    continue
                coinc[vals[i], vals[j]] += 1.0 / (m_u - 1.0)

    n_total = float(coinc.sum())
    if n_total <= 1.0:
        return float("nan")
    n_c = coinc.sum(axis=1)

    D_o = 0.0
    D_e = 0.0
    for c in range(k):
        for d in range(c + 1, k):
            diff2 = float((c - d) ** 2)
            D_o += coinc[c, d] * diff2
            D_e += n_c[c] * n_c[d] * diff2

    if D_e <= 1e-12:
        return 1.0 if D_o <= 1e-12 else 0.0
    return float(1.0 - (n_total - 1.0) * D_o / D_e)


def spearman_rho_with_ci(x: Sequence[float], y: Sequence[float]) -> Tuple[float, float, Tuple[float, float]]:
    """Tính Spearman rho, p-value (xấp xỉ t-test hai đuôi) và 95% CI Fisher-z."""
    arr_x = np.asarray(x, dtype=float)
    arr_y = np.asarray(y, dtype=float)
    n = len(arr_x)
    if n < 4 or np.std(arr_x) < 1e-12 or np.std(arr_y) < 1e-12:
        return float("nan"), float("nan"), (float("nan"), float("nan"))

    def _avg_ranks(a: np.ndarray) -> np.ndarray:
        order = np.argsort(a, kind="mergesort")
        ranks = np.empty(n, dtype=float)
        i = 0
        while i < n:
            j = i
            while j + 1 < n and a[order[j + 1]] == a[order[i]]:
                j += 1
            avg_r = 0.5 * (i + j) + 1.0
            for t in range(i, j + 1):
                ranks[order[t]] = avg_r
            i = j + 1
        return ranks

    rx, ry = _avg_ranks(arr_x), _avg_ranks(arr_y)
    rho = float(np.corrcoef(rx, ry)[0, 1])
    rho_clip = max(-0.999999, min(0.999999, rho))

    # p-value từ phân phối t (df = n - 2) dùng scipy nếu có, ngược lại xấp xỉ chuẩn
    t_stat = abs(rho_clip) * math.sqrt((n - 2) / max(1e-12, 1.0 - rho_clip ** 2))
    try:
        from scipy import stats

        p_val = float(2.0 * stats.t.sf(t_stat, df=n - 2))
    except Exception:
        p_val = float(math.erfc(t_stat / math.sqrt(2.0)))

    z = 0.5 * math.log((1.0 + rho_clip) / (1.0 - rho_clip))
    se = 1.0 / math.sqrt(max(1, n - 3))
    lo = math.tanh(z - 1.96 * se)
    hi = math.tanh(z + 1.96 * se)
    return rho, p_val, (lo, hi)


def cmd_split(args: argparse.Namespace) -> None:
    """Chia N câu hỏi thành `num_annotators` phiếu chấm mù theo thiết kế khối cân bằng (BIBD)."""
    rows = _read_csv(Path(args.input))
    if not rows:
        raise ValueError(f"Tệp đầu vào rỗng: {args.input}")

    num_ann = int(args.num_annotators)
    k_raters = int(args.raters_per_item)
    if not (1 <= k_raters <= num_ann):
        raise ValueError("raters-per-item phải nằm trong [1, num-annotators].")

    combos = list(itertools.combinations(range(num_ann), k_raters))
    rng = random.Random(int(args.seed))
    rng.shuffle(combos)

    # Phân tầng theo (Dataset, Drift_Status) trước khi rải đều qua các tổ hợp BIBD
    rows_sorted = sorted(
        rows,
        key=lambda r: (
            str(r.get("Dataset", "")),
            str(r.get("Drift_Status", "")),
            str(r.get("Sample_ID", "")),
        ),
    )
    buckets: Dict[int, List[Dict[str, str]]] = {a: [] for a in range(num_ann)}
    for idx, row in enumerate(rows_sorted):
        assigned = combos[idx % len(combos)]
        for ann_idx in assigned:
            buckets[ann_idx].append(row)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    blind_fields = [
        "Sample_ID",
        "QID",
        "Dataset",
        "Drift_Status",
        "Query",
        "Retrieved_Contexts",
        "Generated_Answer",
        "Human_Faithfulness",
        "Human_Relevance",
        "Human_Precision",
        "Human_Error_Tags",
        "Human_Note",
    ]

    for ann_idx in range(num_ann):
        ann_rows = list(buckets[ann_idx])
        rng.shuffle(ann_rows)
        out_csv = out_dir / f"annotator_{ann_idx + 1:02d}.csv"
        with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=blind_fields)
            w.writeheader()
            for r in ann_rows:
                w.writerow(
                    {
                        "Sample_ID": r.get("Sample_ID", ""),
                        "QID": r.get("QID", r.get("Sample_ID", "")),
                        "Dataset": r.get("Dataset", ""),
                        "Drift_Status": r.get("Drift_Status", ""),
                        "Query": r.get("Query", ""),
                        "Retrieved_Contexts": r.get("Retrieved_Contexts", ""),
                        "Generated_Answer": r.get("Generated_Answer", ""),
                        "Human_Faithfulness": "",
                        "Human_Relevance": "",
                        "Human_Precision": "",
                        "Human_Error_Tags": "",
                        "Human_Note": "",
                    }
                )
        print(f"[OK] Xuất phiếu chấm mù: {out_csv} ({len(ann_rows)} câu)")

    rubric_path = out_dir / "RUBRIC_HUONG_DAN_CHAM.md"
    rubric_path.write_text(RUBRIC_MD, encoding="utf-8")
    print(f"[OK] Xuất hướng dẫn rubric: {rubric_path}")


def cmd_verify(args: argparse.Namespace) -> None:
    """Kiểm toán cứng tính toàn vẹn bộ minh chứng (CSV + JSON) và 5 phiếu chấm mù trước khi rời Cloud."""
    llm_csv = Path(args.llm_csv)
    llm_json = Path(args.llm_json) if args.llm_json else llm_csv.with_suffix(".json")
    sheets_dir = Path(args.sheets_dir)
    expected_n = int(args.expected_samples)
    num_ann = int(args.num_annotators)
    k_raters = int(args.raters_per_item)

    errors: List[str] = []

    if not llm_csv.exists():
        errors.append(f"Thiếu tệp CSV minh chứng: {llm_csv}")
        llm_rows: List[Dict[str, str]] = []
    else:
        llm_rows = _read_csv(llm_csv)
        if len(llm_rows) != expected_n:
            errors.append(f"CSV minh chứng có {len(llm_rows)} dòng (kỳ vọng {expected_n}).")
        req_cols = {
            "Sample_ID", "QID", "Dataset", "Drift_Status", "Query",
            "Retrieved_Contexts", "Generated_Answer",
            "Faithfulness", "Answer_Relevance", "Context_Precision",
            "Faithfulness_Reason", "Relevance_Reason", "Precision_Reason",
            "Error_Tags", "Judge_Failed", "Judge_Reasoning",
        }
        missing_cols = req_cols - set(llm_rows[0].keys()) if llm_rows else req_cols
        if missing_cols:
            errors.append(f"CSV minh chứng thiếu cột: {sorted(missing_cols)}")

        for r in llm_rows:
            sid = r.get("Sample_ID", "?")
            q = str(r.get("Query") or "").strip()
            ctx = str(r.get("Retrieved_Contexts") or "").strip()
            ans = str(r.get("Generated_Answer") or "").strip()
            drift = str(r.get("Drift_Status") or "").strip()
            if not q or (len(q) <= 85 and q.endswith("...")):
                errors.append(f"Sample {sid}: Query trống hoặc bị cắt cụt ('{q[:40]}').")
            if not ctx:
                errors.append(f"Sample {sid}: Retrieved_Contexts trống.")
            if not ans or ans.startswith("[GENERATION_UNAVAILABLE]"):
                errors.append(f"Sample {sid}: Generated_Answer trống hoặc lỗi sinh.")
            if not drift:
                errors.append(f"Sample {sid}: Thiếu Drift_Status.")
            if str(r.get("Judge_Failed", "")).strip().lower() == "true":
                errors.append(f"Sample {sid}: Judge_Failed=True.")

    if not llm_json.exists():
        errors.append(f"Thiếu tệp JSON minh chứng: {llm_json}")
    else:
        try:
            payload = json.loads(llm_json.read_text(encoding="utf-8"))
            samples = payload.get("samples") if isinstance(payload, dict) else None
            if not isinstance(samples, list) or len(samples) != expected_n:
                errors.append(f"JSON minh chứng có {len(samples) if isinstance(samples, list) else 'invalid'} mẫu (kỳ vọng {expected_n}).")
            else:
                for s in samples:
                    j = s.get("judge") or {}
                    for k in ("faithfulness", "faithfulness_reason", "answer_relevance", "relevance_reason",
                              "context_precision", "precision_reason", "error_tags"):
                        if k not in j:
                            errors.append(f"JSON Sample {s.get('sample_id')}: thiếu trường judge.{k}")
                            break
        except Exception as exc:
            errors.append(f"Lỗi đọc JSON minh chứng {llm_json}: {exc}")

    sheet_paths = sorted(sheets_dir.glob("annotator_*.csv"))
    if len(sheet_paths) != num_ann:
        errors.append(f"Tìm thấy {len(sheet_paths)} phiếu annotator_*.csv trong {sheets_dir} (kỳ vọng {num_ann}).")

    forbidden_cols = {
        "Faithfulness", "Answer_Relevance", "Context_Precision",
        "Faithfulness_Reason", "Relevance_Reason", "Precision_Reason",
        "Error_Tags", "Judge_Reasoning", "Judge_Failed",
    }
    item_raters: Dict[str, List[str]] = defaultdict(list)
    rater_items: Dict[str, set] = {}
    expected_per_sheet = (expected_n * k_raters) // num_ann

    for sp in sheet_paths:
        srows = _read_csv(sp)
        if not srows:
            errors.append(f"{sp.name}: tệp rỗng.")
            continue
        leaked = forbidden_cols & set(srows[0].keys())
        if leaked:
            errors.append(f"{sp.name}: RÒ RỈ cột AI sang phiếu chấm mù: {sorted(leaked)}")
        if len(srows) != expected_per_sheet:
            errors.append(f"{sp.name}: có {len(srows)} câu (kỳ vọng {expected_per_sheet}).")
        seen = set()
        for r in srows:
            sid = str(r.get("Sample_ID", ""))
            seen.add(sid)
            item_raters[sid].append(sp.name)
            if not str(r.get("Query") or "").strip() or not str(r.get("Retrieved_Contexts") or "").strip() or not str(r.get("Generated_Answer") or "").strip():
                errors.append(f"{sp.name} / Sample {sid}: thiếu Query/Retrieved_Contexts/Generated_Answer.")
        rater_items[sp.name] = seen

    if len(item_raters) != expected_n:
        errors.append(f"Tổng số câu xuất hiện trong các phiếu là {len(item_raters)} (kỳ vọng {expected_n}).")
    for sid, rlist in item_raters.items():
        if len(rlist) != k_raters or len(set(rlist)) != k_raters:
            errors.append(f"Sample {sid} được gán cho {rlist} (kỳ vọng đúng {k_raters} người khác nhau).")

    if not (sheets_dir / "RUBRIC_HUONG_DAN_CHAM.md").exists():
        errors.append(f"Thiếu tệp hướng dẫn rubric trong {sheets_dir}.")

    if errors:
        print(f"[FAIL] Kiểm toán RQ4 + phiếu chấm mù phát hiện {len(errors)} lỗi:")
        for err in errors[:30]:
            print(f"  - {err}")
        sys.exit(1)

    pair_overlaps = [
        len(rater_items[a] & rater_items[b])
        for a, b in itertools.combinations(sorted(rater_items), 2)
    ]
    print(
        f"[PASS] Kiểm toán toàn vẹn 100%: {expected_n} mẫu CSV+JSON đầy đủ, 0 lỗi sinh/judge, "
        f"{num_ann} phiếu × {expected_per_sheet} câu (0 rò rỉ AI, giao nhau/cặp = {min(pair_overlaps)}..{max(pair_overlaps)})."
    )


def cmd_score(args: argparse.Namespace) -> None:
    """Tính Krippendorff's alpha, pairwise Weighted Kappa, Spearman rho và xuất báo cáo lệch."""
    llm_rows = _read_csv(Path(args.llm_csv))
    llm_by_id = {str(r["Sample_ID"]): r for r in llm_rows}

    # ratings[metric_key][sample_id][annotator_name] = float
    ratings: Dict[str, Dict[str, Dict[str, float]]] = {m[0]: defaultdict(dict) for m in METRICS}
    ann_set: set[str] = set()

    gs_csv = str(getattr(args, "google_sheet_csv", "") or "").strip()
    if gs_csv:
        for r in _read_csv(Path(gs_csv)):
            ann = str(r.get("MaNguoiCham") or r.get("Annotator") or "").strip().upper()
            sid = str(r.get("Sample_ID", "")).strip()
            if not ann or not sid:
                continue
            ann_set.add(ann)
            for m_key, human_col, _ in METRICS:
                val = _parse_float(r.get(human_col))
                if val is not None:
                    ratings[m_key][sid][ann] = val
        ann_names = sorted(ann_set)
        if not ann_names:
            raise ValueError(f"Không tìm thấy dữ liệu hợp lệ (cột MaNguoiCham + Sample_ID) trong {gs_csv}")
    else:
        sheet_paths = sorted(Path(args.sheets_dir).glob("annotator_*.csv"))
        if not sheet_paths:
            raise FileNotFoundError(f"Không tìm thấy tệp annotator_*.csv trong {args.sheets_dir}")
        ann_names = [p.stem for p in sheet_paths]
        for sp in sheet_paths:
            ann = sp.stem
            for r in _read_csv(sp):
                sid = str(r.get("Sample_ID", "")).strip()
                if not sid:
                    continue
                for m_key, human_col, _ in METRICS:
                    val = _parse_float(r.get(human_col))
                    if val is not None:
                        ratings[m_key][sid][ann] = val

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: List[Dict[str, object]] = []
    disagreement_rows: List[Dict[str, object]] = []

    all_sids = sorted(llm_by_id.keys(), key=lambda s: int(s) if s.isdigit() else s)

    for m_key, _, llm_col in METRICS:
        # 1. Ma trận (n_ann x n_items) cho Krippendorff's alpha
        mat = np.full((len(ann_names), len(all_sids)), np.nan, dtype=float)
        for j, sid in enumerate(all_sids):
            for i, ann in enumerate(ann_names):
                if ann in ratings[m_key].get(sid, {}):
                    mat[i, j] = float(_discretize_3level(ratings[m_key][sid][ann]))
        k_alpha = krippendorff_alpha_ordinal(mat)

        # 2. Pairwise Weighted Cohen's kappa trung bình giữa các cặp người chấm có chung >= 3 câu
        pair_kappas: List[float] = []
        for i in range(len(ann_names)):
            for j in range(i + 1, len(ann_names)):
                mask = ~np.isnan(mat[i]) & ~np.isnan(mat[j])
                if int(mask.sum()) >= 3:
                    pair_kappas.append(weighted_cohen_kappa(mat[i, mask].astype(int), mat[j, mask].astype(int)))
        mean_pair_kappa = float(np.mean(pair_kappas)) if pair_kappas else float("nan")

        # 3. So đồng thuận người chấm (trung vị) với LLM-as-a-Judge
        hum_meds: List[float] = []
        llm_vals: List[float] = []
        hum_disc: List[int] = []
        llm_disc: List[int] = []
        for sid in all_sids:
            h_map = ratings[m_key].get(sid, {})
            l_val = _parse_float(llm_by_id[sid].get(llm_col))
            if not h_map or l_val is None:
                continue
            med = float(np.median(list(h_map.values())))
            hum_meds.append(med)
            llm_vals.append(l_val)
            hum_disc.append(_discretize_3level(med))
            llm_disc.append(_discretize_3level(l_val))
            diff = abs(med - l_val)
            if diff >= 0.25:
                disagreement_rows.append(
                    {
                        "Metric": m_key,
                        "Sample_ID": sid,
                        "Query": llm_by_id[sid].get("Query", "")[:120],
                        "Human_Median": round(med, 3),
                        "LLM_Score": round(l_val, 3),
                        "Abs_Diff": round(diff, 3),
                        "N_Raters": len(h_map),
                    }
                )

        rho, p_val, (ci_lo, ci_hi) = spearman_rho_with_ci(hum_meds, llm_vals)
        hl_kappa = weighted_cohen_kappa(hum_disc, llm_disc)
        mae = float(np.mean(np.abs(np.asarray(hum_meds) - np.asarray(llm_vals)))) if hum_meds else float("nan")

        row = {
            "Metric": m_key,
            "N_Items_Scored": len(hum_meds),
            "N_Annotators": len(ann_names),
            "Human_Krippendorff_Alpha": round(k_alpha, 4) if not math.isnan(k_alpha) else "",
            "Human_Pairwise_Weighted_Kappa": round(mean_pair_kappa, 4) if not math.isnan(mean_pair_kappa) else "",
            "Human_vs_LLM_Spearman_Rho": round(rho, 4) if not math.isnan(rho) else "",
            "Spearman_p_value": f"{p_val:.4e}" if not math.isnan(p_val) else "",
            "Spearman_CI95": f"[{ci_lo:.4f}, {ci_hi:.4f}]" if not math.isnan(ci_lo) else "",
            "Human_vs_LLM_Weighted_Kappa": round(hl_kappa, 4) if not math.isnan(hl_kappa) else "",
            "Human_vs_LLM_MAE": round(mae, 4) if not math.isnan(mae) else "",
        }
        summary_rows.append(row)
        print(
            f"[{m_key:17s}] N={len(hum_meds):2d} | Alpha={row['Human_Krippendorff_Alpha']} | "
            f"PairKappa={row['Human_Pairwise_Weighted_Kappa']} | "
            f"Spearman={row['Human_vs_LLM_Spearman_Rho']} {row['Spearman_CI95']} (p={row['Spearman_p_value']}) | "
            f"H-LLM Kappa={row['Human_vs_LLM_Weighted_Kappa']}"
        )

    sum_csv = out_dir / "human_calibration_summary.csv"
    with sum_csv.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    dis_csv = out_dir / "human_vs_llm_disagreements.csv"
    disagreement_rows.sort(key=lambda r: float(r["Abs_Diff"]), reverse=True)
    with dis_csv.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["Metric", "Sample_ID", "Query", "Human_Median", "LLM_Score", "Abs_Diff", "N_Raters"],
        )
        w.writeheader()
        w.writerows(disagreement_rows)

    print(f"[OK] Đã xuất: {sum_csv} và {dis_csv}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Chia phiếu chấm mù cân bằng và tính hiệu chuẩn Người vs. LLM-Judge.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_split = sub.add_parser("split", help="Chia N câu thành K phiếu chấm mù cân bằng (BIBD).")
    p_split.add_argument("--input", default=str(DEFAULT_LLM_CSV))
    p_split.add_argument("--out-dir", default=str(DEFAULT_SHEETS_DIR))
    p_split.add_argument("--num-annotators", type=int, default=5)
    p_split.add_argument("--raters-per-item", type=int, default=3)
    p_split.add_argument("--seed", type=int, default=42)

    p_score = sub.add_parser("score", help="Tính Krippendorff alpha, Weighted Kappa và Spearman rho.")
    p_score.add_argument("--sheets-dir", default=str(DEFAULT_SHEETS_DIR))
    p_score.add_argument("--google-sheet-csv", default="", help="Tệp CSV tải trực tiếp từ tab KetQuaChamTay trên Google Sheet")
    p_score.add_argument("--llm-csv", default=str(DEFAULT_LLM_CSV))
    p_score.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))

    p_ver = sub.add_parser("verify", help="Kiểm toán toàn vẹn bộ CSV/JSON minh chứng và các phiếu chấm mù.")
    p_ver.add_argument("--llm-csv", default=str(DEFAULT_LLM_CSV))
    p_ver.add_argument("--llm-json", default="")
    p_ver.add_argument("--sheets-dir", default=str(DEFAULT_SHEETS_DIR))
    p_ver.add_argument("--expected-samples", type=int, default=50)
    p_ver.add_argument("--num-annotators", type=int, default=5)
    p_ver.add_argument("--raters-per-item", type=int, default=3)

    args = ap.parse_args()
    if args.cmd == "split":
        cmd_split(args)
    elif args.cmd == "verify":
        cmd_verify(args)
    else:
        cmd_score(args)


if __name__ == "__main__":
    main()
