"""
Phân chia tập dev/test chống rò rỉ dữ liệu theo định danh văn bản (Group-Stratified Split).

Tệp này giải quyết trực tiếp hai rủi ro thực nghiệm thường gặp trong truy xuất pháp lý:
1. Rò rỉ văn bản (Document Leakage): nhiều câu hỏi cùng tham chiếu tới một văn bản
   pháp luật; nếu chia ngẫu nhiên theo câu hỏi, cùng một số hiệu văn bản sẽ xuất hiện
   ở cả tập chỉnh tham số (dev) lẫn tập đánh giá độc lập (test). Module dùng cấu trúc
   Union-Find để gom toàn bộ các câu hỏi có chung ít nhất một số hiệu văn bản gold vào
   cùng một thành phần liên thông trước khi phân tập.
2. Lệch phân phối nhóm (Stratification Drift): bảo toàn tỷ lệ các tầng quan trọng
   (ví dụ `stable`/`drifted` trên VLQA hoặc `TEMPORAL`/`REFERENCE` trên Multi-hop)
   giữa hai tập dev và test.

Đầu vào: danh sách mẫu câu hỏi chuẩn hóa (có `ground_truth_docs`, `ground_truth_doc_number`
hoặc `relevant_laws`).
Đầu ra: hai danh sách `(dev_samples, test_samples)` không giao nhau về văn bản gold,
kèm hàm kiểm toán `verify_zero_leakage` và lệnh CLI xuất tệp JSONL cố định.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from configs.logging_config import get_subsystem_logger
from configs.paths import BENCHMARK_DIR

logger = get_subsystem_logger("benchmark", "splits")


def normalize_doc_key(raw: Any) -> str:
    """Chuẩn hóa số hiệu văn bản về khóa đối sánh nhất quán (không phụ thuộc hoa/thường)."""
    if raw is None:
        return ""
    text = str(raw).strip()
    if not text or text.lower() in ("n/a", "none", "null"):
        return ""
    try:
        from configs.global_id import normalize_doc_number

        norm = normalize_doc_number(text)
        if norm and norm.upper() != "N/A":
            return norm.lower()
    except Exception:
        pass
    return re.sub(r"\s+", "", text).lower()


def extract_sample_doc_keys(sample: Dict[str, Any]) -> Set[str]:
    """Rút trích toàn bộ khóa số hiệu văn bản gold của một mẫu câu hỏi."""
    keys: Set[str] = set()

    gt_docs = sample.get("ground_truth_docs")
    if isinstance(gt_docs, list):
        for item in gt_docs:
            if isinstance(item, dict):
                k = normalize_doc_key(item.get("doc_number") or item.get("doc_no") or item.get("doc_id"))
            else:
                k = normalize_doc_key(item)
            if k:
                keys.add(k)

    for field in ("ground_truth_doc_numbers", "relevant_laws"):
        vals = sample.get(field)
        if isinstance(vals, list):
            for v in vals:
                k = normalize_doc_key(v)
                if k:
                    keys.add(k)

    single = normalize_doc_key(sample.get("ground_truth_doc_number"))
    if single:
        keys.add(single)

    return keys


def default_stratum_label(sample: Dict[str, Any]) -> str:
    """Tự động suy ra nhãn tầng phân nhóm từ siêu dữ liệu của mẫu câu hỏi."""
    for key in ("drift_status", "hop_type", "relation_group", "category", "source_type"):
        val = sample.get(key)
        if val is not None and str(val).strip():
            return str(val).strip().lower()
    if "is_drifted" in sample:
        return "drifted" if sample["is_drifted"] else "stable"
    return "default"


def _build_connected_components(
    samples: Sequence[Dict[str, Any]],
    group_fn: Optional[Callable[[Dict[str, Any]], Set[str]]] = None,
) -> List[List[int]]:
    """Gom chỉ số câu hỏi thành các thành phần liên thông theo số hiệu văn bản gold dùng chung."""
    n = len(samples)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    doc_to_first_idx: Dict[str, int] = {}
    extractor = group_fn or extract_sample_doc_keys

    for idx, sample in enumerate(samples):
        keys = extractor(sample)
        for doc_key in keys:
            if doc_key in doc_to_first_idx:
                union(idx, doc_to_first_idx[doc_key])
            else:
                doc_to_first_idx[doc_key] = idx

    groups: Dict[int, List[int]] = defaultdict(list)
    for idx in range(n):
        groups[find(idx)].append(idx)
    return list(groups.values())


def stratified_group_split(
    samples: Sequence[Dict[str, Any]],
    dev_ratio: float = 0.2,
    seed: int = 42,
    group_fn: Optional[Callable[[Dict[str, Any]], Set[str]]] = None,
    stratify_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Chia tập mẫu thành `(dev, test)` có phân tầng và khóa chặt không trùng văn bản gold.

    Tham số:
    - `dev_ratio`: tỷ lệ mục tiêu của tập dev trong khoảng (0, 1).
    - `seed`: hạt giống cố định giúp tái lập 100% giữa mọi hệ điều hành.
    - `group_fn`: hàm rút trích tập khóa nhóm (mặc định là toàn bộ số hiệu văn bản gold).
    - `stratify_fn`: hàm trả về nhãn tầng để cân bằng tỷ lệ giữa dev và test.
    """
    if not samples:
        return [], []
    if not (0.0 < dev_ratio < 1.0):
        raise ValueError(f"dev_ratio phải nằm trong (0, 1), nhận được: {dev_ratio}")

    strat = stratify_fn or default_stratum_label
    components = _build_connected_components(samples, group_fn=group_fn)

    # Nếu toàn bộ dữ liệu rơi vào đúng 1 thành phần liên thông duy nhất, đưa hết sang test để không bịa phân tách giả.
    if len(components) == 1:
        logger.warning("Toàn bộ %d mẫu thuộc cùng 1 thành phần liên thông văn bản; trả về dev=[] và test=all.", len(samples))
        return [], list(samples)

    # Nhóm từng thành phần liên thông theo nhãn tầng chiếm đa số trong thành phần đó.
    buckets: Dict[str, List[List[int]]] = defaultdict(list)
    for comp in components:
        labels = Counter(strat(samples[i]) for i in comp)
        majority_label = labels.most_common(1)[0][0]
        buckets[majority_label].append(comp)

    rng = random.Random(seed)
    dev_indices: List[int] = []
    test_indices: List[int] = []

    for label in sorted(buckets.keys()):
        comps = buckets[label]
        rng.shuffle(comps)
        # Xếp thành phần nhỏ xen kẽ ổn định giúp đạt sát tỷ lệ mục tiêu mà không thiên vị kích thước.
        total_in_bucket = sum(len(c) for c in comps)
        target_dev = max(1, round(total_in_bucket * dev_ratio)) if len(comps) > 1 else 0
        cur_dev = 0

        for comp in comps:
            # Luôn chừa lại ít nhất 1 thành phần cho test trong mỗi tầng có >= 2 thành phần.
            remaining_for_test = total_in_bucket - (cur_dev + len(comp))
            if cur_dev < target_dev and remaining_for_test > 0:
                dev_indices.extend(comp)
                cur_dev += len(comp)
            else:
                test_indices.extend(comp)

    # Bảo toàn thứ tự tương đối ban đầu để dễ đối chiếu per-query khi gỡ lỗi.
    dev_set = set(dev_indices)
    dev_samples = [samples[i] for i in range(len(samples)) if i in dev_set]
    test_samples = [samples[i] for i in range(len(samples)) if i not in dev_set]
    return dev_samples, test_samples


def verify_zero_leakage(
    dev_samples: Sequence[Dict[str, Any]],
    test_samples: Sequence[Dict[str, Any]],
    train_doc_numbers: Optional[Iterable[str]] = None,
    strict: bool = False,
) -> Dict[str, Any]:
    """Kiểm toán chồng lấn văn bản gold giữa các tập train / dev / test.

    Khi `strict=True`, hàm chủ động ném `ValueError` nếu phát hiện bất kỳ văn bản nào
    lọt sang cả hai phía.
    """
    dev_docs: Set[str] = set()
    for s in dev_samples:
        dev_docs.update(extract_sample_doc_keys(s))

    test_docs: Set[str] = set()
    for s in test_samples:
        test_docs.update(extract_sample_doc_keys(s))

    train_docs: Set[str] = set()
    if train_doc_numbers is not None:
        for d in train_doc_numbers:
            k = normalize_doc_key(d)
            if k:
                train_docs.add(k)

    dev_test_overlap = sorted(dev_docs & test_docs)
    train_dev_overlap = sorted(train_docs & dev_docs) if train_docs else []
    train_test_overlap = sorted(train_docs & test_docs) if train_docs else []

    ok = (not dev_test_overlap) and (not train_dev_overlap) and (not train_test_overlap)
    report = {
        "ok": ok,
        "dev_samples": len(dev_samples),
        "test_samples": len(test_samples),
        "dev_unique_docs": len(dev_docs),
        "test_unique_docs": len(test_docs),
        "dev_test_overlap_count": len(dev_test_overlap),
        "dev_test_overlap_docs": dev_test_overlap[:20],
        "train_dev_overlap_count": len(train_dev_overlap),
        "train_test_overlap_count": len(train_test_overlap),
    }

    if strict and not ok:
        raise ValueError(
            f"Phát hiện rò rỉ dữ liệu văn bản: dev∩test={len(dev_test_overlap)}, "
            f"train∩dev={len(train_dev_overlap)}, train∩test={len(train_test_overlap)}"
        )
    return report


def select_split(
    samples: Sequence[Dict[str, Any]],
    split: str = "all",
    dev_ratio: float = 0.2,
    seed: int = 42,
    stratify_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
) -> List[Dict[str, Any]]:
    """Chọn nhanh tập con `dev`, `test` hoặc `all` từ danh sách câu hỏi gốc."""
    mode = str(split or "all").strip().lower()
    if mode == "all":
        return list(samples)
    dev_part, test_part = stratified_group_split(
        samples,
        dev_ratio=dev_ratio,
        seed=seed,
        stratify_fn=stratify_fn,
    )
    if mode == "dev":
        return dev_part
    if mode == "test":
        return test_part
    raise ValueError(f"Giá trị split không hợp lệ: {split!r}. Chỉ nhận 'all', 'dev' hoặc 'test'.")


def _write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def export_splits(
    benchmark_dir: str | Path = BENCHMARK_DIR,
    out_dir: Optional[str | Path] = None,
    vlqa_dev_ratio: float = 0.2,
    mh_dev_ratio: float = 0.25,
    seed: int = 42,
) -> Dict[str, Any]:
    """Sinh và đóng băng các tệp JSONL dev/test độc lập văn bản kèm báo cáo kiểm toán."""
    from benchmark.evaluate_rrf import load_benchmark

    b_dir = Path(benchmark_dir)
    target_dir = Path(out_dir) if out_dir is not None else (b_dir / "splits")
    target_dir.mkdir(parents=True, exist_ok=True)

    datasets = load_benchmark(b_dir)
    audit: Dict[str, Any] = {"seed": seed}

    vlqa = datasets.get("vietlawbench_vlqa", [])
    if vlqa:
        v_dev, v_test = stratified_group_split(vlqa, dev_ratio=vlqa_dev_ratio, seed=seed)
        rep = verify_zero_leakage(v_dev, v_test, strict=True)
        _write_jsonl(target_dir / "vlqa_dev.jsonl", v_dev)
        _write_jsonl(target_dir / "vlqa_test.jsonl", v_test)
        audit["vlqa"] = rep
        logger.info("VLQA split: dev=%d, test=%d, overlap=%d", len(v_dev), len(v_test), rep["dev_test_overlap_count"])

    mh_temp = [{**s, "hop_type": s.get("hop_type") or "temporal"} for s in datasets.get("multihop_temporal", [])]
    mh_ref = [{**s, "hop_type": s.get("hop_type") or "reference"} for s in datasets.get("multihop_reference", [])]
    multihop = mh_temp + mh_ref
    if multihop:
        m_dev, m_test = stratified_group_split(multihop, dev_ratio=mh_dev_ratio, seed=seed)
        rep = verify_zero_leakage(m_dev, m_test, strict=True)
        _write_jsonl(target_dir / "multihop_dev.jsonl", m_dev)
        _write_jsonl(target_dir / "multihop_test.jsonl", m_test)
        audit["multihop"] = rep
        logger.info("Multi-hop split: dev=%d, test=%d, overlap=%d", len(m_dev), len(m_test), rep["dev_test_overlap_count"])

    audit_path = target_dir / "split_audit.json"
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Đã lưu báo cáo kiểm toán chống rò rỉ tại: %s", audit_path)
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Chia tập dev/test khóa theo doc_number chống rò rỉ.")
    parser.add_argument("--benchmark-dir", default=str(BENCHMARK_DIR))
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--vlqa-dev-ratio", type=float, default=0.2)
    parser.add_argument("--mh-dev-ratio", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    res = export_splits(
        benchmark_dir=args.benchmark_dir,
        out_dir=args.out_dir,
        vlqa_dev_ratio=args.vlqa_dev_ratio,
        mh_dev_ratio=args.mh_dev_ratio,
        seed=args.seed,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
