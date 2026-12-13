"""
Bộ công cụ đánh giá chuẩn xác các chỉ số truy xuất thông tin pháp lý (IR Evaluation).

Tệp chịu trách nhiệm đối soát ứng viên truy xuất với nhãn chuẩn (ground truth) ở 3 mức
độ hạt (`clause`, `article`, `document`) và tính toán trọn bộ chỉ số:
- `Hit@K`, `MRR@K`, `NDCG@K`, `MAP@K` (có Target Deduplication đảm bảo DCG <= IDCG).
- `Set_Recall@K`: tỷ lệ căn cứ pháp lý duy nhất tìm thấy trong Top-K.
- `Completeness@K`: bằng 1.0 chỉ khi tìm đủ toàn bộ căn cứ gold trong Top-K (đo năng lực đa bước).
- `Evidence_Coverage`: độ phủ căn cứ trên toàn bộ danh sách ứng viên trả về.

Điểm sửa quan trọng: đối soát số hiệu văn bản sử dụng so khớp chính xác sau chuẩn hóa
`normalize_doc_number` thay vì phép chứa chuỗi con, loại bỏ triệt để dương tính giả
kiểu '15/2020/nđ-cp' khớp nhầm với '115/2020/nđ-cp'.
"""

from __future__ import annotations

import re
import json
import math
import argparse
import logging
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional, Set

from configs.paths import ROOT_DIR, BENCHMARK_DIR, BENCHMARK_RESULTS_DIR
from configs.logging_config import get_subsystem_logger

logger = get_subsystem_logger("benchmark", "eval_rrf")


def extract_doc_number_from_text(text: Optional[str]) -> str:
    """Rút trích số hiệu văn bản từ khối [META] nếu thuộc tính doc_number bị khuyết."""
    if not text:
        return ""
    match = re.search(r"\[META\]\s*Văn bản:\s*([^|\n]+)", text, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return ""


def canonical_doc_number(text: Optional[str]) -> str:
    """Chuẩn hóa số hiệu văn bản về dạng chính tắc duy nhất để đối soát chính xác tuyệt đối."""
    if not text:
        return ""
    raw = str(text).strip()
    if not raw or raw.lower() in ("n/a", "none", "null"):
        return ""
    try:
        from configs.global_id import normalize_doc_number

        norm = normalize_doc_number(raw)
        if norm and norm.upper() != "N/A":
            return norm.lower()
    except Exception:
        pass
    return re.sub(r"\s+", "", raw).lower()


def normalize_legal_identifier(text: Optional[str]) -> str:
    """Chuẩn hóa chuỗi định danh văn bản / Điều / Khoản phục vụ đối soát."""
    if not text:
        return ""
    norm = text.strip().lower()
    norm = re.sub(r"\s+", " ", norm)
    norm = re.sub(r"\bđiều\s+0*(\d+)\b", r"điều \1", norm)
    norm = re.sub(r"\bkhoản\s+0*(\d+)\b", r"khoản \1", norm)
    return norm


def extract_article_number(article_str: Optional[str]) -> Optional[str]:
    """Trích xuất chính xác số thứ tự Điều luật (e.g., 'Điều 15' -> '15', 'Điều 15a' -> '15a')."""
    if not article_str:
        return None
    match = re.search(r"\bđiều\s+(\d+[a-zA-Z]?)", article_str.lower())
    return match.group(1) if match else None


def is_ground_truth_match(
    candidate: Dict[str, Any], 
    gt_doc_num: str, 
    gt_article: str,
    gt_chunk_id: Optional[str] = None,
    match_level: str = "clause"
) -> bool:
    """
    Kiểm tra ứng viên truy xuất khớp chính xác số hiệu văn bản, điều luật hoặc chunk_id.
    - match_level='clause': Bắt buộc khớp chính xác chunk ID (bao gồm cả Khoản).
    - match_level='article': Khớp chính xác đến cấp Điều luật.
    """
    cand_chunk = str(candidate.get("chunk_id", "") or candidate.get("id", "")).strip()
    gt_chunk = str(gt_chunk_id or "").strip()

    # 1. Đối soát trực tiếp theo chunk_id
    if gt_chunk and cand_chunk:
        if match_level == "clause":
            if cand_chunk.lower() == gt_chunk.lower():
                return True
        elif match_level == "article":
            # Tách định danh cấp điều bằng regex biên để tránh doc_art_1 khớp doc_art_10
            cand_art_match = re.search(r"(_art_\d+[a-zA-Z]?)", cand_chunk.lower())
            gt_art_match = re.search(r"(_art_\d+[a-zA-Z]?)", gt_chunk.lower())
            if cand_art_match and gt_art_match and cand_art_match.group(1) == gt_art_match.group(1):
                # Kiểm tra thêm doc prefix
                cand_doc_prefix = cand_chunk.lower().split("_art_")[0]
                gt_doc_prefix = gt_chunk.lower().split("_art_")[0]
                if cand_doc_prefix == gt_doc_prefix:
                    return True

    # 2. Đối soát theo Metadata nếu không có chunk_id
    cand_doc_raw = candidate.get("doc_number")
    if not cand_doc_raw or str(cand_doc_raw).strip().lower() in ("n/a", "none", ""):
        cand_doc_raw = (
            extract_doc_number_from_text(candidate.get("content"))
            or candidate.get("source_doc")
            or candidate.get("doc_id")
            or ""
        )

    cand_doc = canonical_doc_number(str(cand_doc_raw))
    cand_art_str = candidate.get("hierarchy_path") or candidate.get("article") or candidate.get("content") or ""
    cand_art = normalize_legal_identifier(str(cand_art_str))

    target_doc = canonical_doc_number(gt_doc_num)
    target_art = normalize_legal_identifier(gt_article)

    # Đối soát chính xác tuyệt đối sau chuẩn hóa (không dùng `in` để chặn lỗi '15/2020' khớp '115/2020').
    if not target_doc or target_doc == "n/a" or not cand_doc:
        doc_matched = False
    else:
        doc_matched = (target_doc == cand_doc)

    if not target_art or target_art == "điều khoản liên quan":
        art_matched = False
    else:
        target_num = extract_article_number(target_art)
        cand_num = extract_article_number(cand_art)
        if target_num and cand_num:
            art_matched = (target_num == cand_num)
        else:
            art_matched = False

    # Gold cấp VĂN BẢN (VLQA/multihop: không điều/khoản) hoặc match_level='document'
    # -> đối sánh theo doc_number, không đòi khớp điều luật (nếu đòi thì luôn trượt).
    if match_level == "document" or (not gt_chunk and (not gt_article or str(gt_article).strip() == "")):
        return doc_matched

    return doc_matched and art_matched


def evaluate_query(
    ranked_candidates: List[Dict[str, Any]],
    sample: Dict[str, Any],
    k_thresholds: List[int],
    match_level: str = "clause"
) -> Dict[str, Any]:
    """
    Tính toán các chỉ số Information Retrieval cho một truy vấn đơn lẻ.
    Áp dụng Target Deduplication chuẩn mực quốc tế:
    Mỗi ground truth target chỉ được tính điểm 1 lần duy nhất để bảo đảm DCG <= IDCG.
    """
    gt_chunk_id = sample.get("ground_truth_chunk", "")
    gt_doc_num = sample.get("ground_truth_doc_number", "")
    gt_article = sample.get("ground_truth_article", "")
    gt_docs = sample.get("ground_truth_docs", [])

    # Xây dựng danh sách mục tiêu chuẩn (target list)
    target_targets: List[Dict[str, str]] = []
    if gt_docs and isinstance(gt_docs, list):
        for doc in gt_docs:
            target_targets.append({
                "doc_number": doc.get("doc_number", ""),
                "article": doc.get("article", ""),
                "chunk_id": doc.get("chunk_id", "")
            })
    elif gt_chunk_id or gt_doc_num:
        target_targets.append({
            "doc_number": gt_doc_num,
            "article": gt_article,
            "chunk_id": gt_chunk_id
        })

    # Nếu câu hỏi không có ground-truth hợp lệ, trả về 0 toàn bộ để không làm phình điểm.
    if not target_targets:
        return {
            **{f"Hit@{k}": 0.0 for k in k_thresholds},
            **{f"MRR@{k}": 0.0 for k in k_thresholds},
            **{f"NDCG@{k}": 0.0 for k in k_thresholds},
            **{f"MAP@{k}": 0.0 for k in k_thresholds},
            **{f"Set_Recall@{k}": 0.0 for k in k_thresholds},
            **{f"Completeness@{k}": 0.0 for k in k_thresholds},
            "Evidence_Coverage": 0.0,
            "is_valid_query": False,
        }

    num_candidates = len(ranked_candidates)
    relevance_vector = [0] * num_candidates
    first_hit_rank: Optional[int] = None
    matched_targets: Set[int] = set()
    # Lưu hạng xuất hiện đầu tiên của từng target duy nhất để tính Set-Recall@K và Completeness@K chính xác.
    target_first_rank: Dict[int, int] = {}

    for idx, cand in enumerate(ranked_candidates):
        rank = idx + 1
        for t_idx, target in enumerate(target_targets):
            # Target Deduplication: mỗi target chỉ được tính điểm 1 lần ở vị trí cao nhất.
            if t_idx in matched_targets:
                continue
            if is_ground_truth_match(
                candidate=cand,
                gt_doc_num=target["doc_number"],
                gt_article=target["article"],
                gt_chunk_id=target["chunk_id"],
                match_level=match_level,
            ):
                matched_targets.add(t_idx)
                target_first_rank[t_idx] = rank
                relevance_vector[idx] = 1
                if first_hit_rank is None:
                    first_hit_rank = rank
                break

    total_targets = len(target_targets)
    query_metrics: Dict[str, Any] = {"is_valid_query": True}
    for k in k_thresholds:
        sub_rel = relevance_vector[:k]
        query_metrics[f"Hit@{k}"] = 1.0 if any(sub_rel) else 0.0

        if first_hit_rank is not None and first_hit_rank <= k:
            query_metrics[f"MRR@{k}"] = 1.0 / float(first_hit_rank)
        else:
            query_metrics[f"MRR@{k}"] = 0.0

        dcg = sum(rel / math.log2(idx + 2) for idx, rel in enumerate(sub_rel))
        num_relevant = min(total_targets, k)
        idcg = sum(1.0 / math.log2(idx + 2) for idx in range(num_relevant))
        query_metrics[f"NDCG@{k}"] = min(1.0, (dcg / idcg)) if idcg > 0 else 0.0

        running_hits = 0
        precisions = []
        for idx, rel in enumerate(sub_rel):
            if rel == 1:
                running_hits += 1
                precisions.append(running_hits / (idx + 1))
        query_metrics[f"MAP@{k}"] = (sum(precisions) / num_relevant) if num_relevant > 0 and precisions else 0.0

        # Chỉ số đa căn cứ cho truy vấn multi-hop (NitiBench / EMNLP 2025).
        found_at_k = sum(1 for r in target_first_rank.values() if r <= k)
        query_metrics[f"Set_Recall@{k}"] = found_at_k / float(total_targets)
        query_metrics[f"Completeness@{k}"] = 1.0 if found_at_k == total_targets else 0.0

    # Evidence Coverage: tỷ lệ căn cứ duy nhất tìm được trên toàn bộ danh sách ứng viên.
    query_metrics["Evidence_Coverage"] = len(matched_targets) / float(total_targets)
    return query_metrics


def load_benchmark(benchmark_dir: str | Path) -> Dict[str, List[Dict[str, Any]]]:
    """Nạp dữ liệu kiểm chuẩn từ thư mục benchmark."""
    datasets = {}
    b_path = Path(benchmark_dir)

    for filename in ["vietlawbench_vlqa.jsonl", "multihop_temporal.jsonl", "multihop_reference.jsonl"]:
        file_path = b_path / filename
        if not file_path.exists():
            continue

        samples = []
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                clean_line = line.strip()
                if clean_line:
                    try:
                        samples.append(json.loads(clean_line))
                    except json.JSONDecodeError:
                        continue

        if not samples:
            logger.warning("Bỏ qua tệp kiểm chuẩn rỗng '%s' (0 câu hỏi).", filename)
            continue
        ds_name = filename.replace(".jsonl", "")
        datasets[ds_name] = [_normalize_sample(s) for s in samples]
        logger.info("✓ Đã nạp thành công '%s': %d câu hỏi.", filename, len(samples))

    return datasets


def _normalize_sample(s: Dict[str, Any]) -> Dict[str, Any]:
    """Chuẩn hoá về schema chung cho mọi bộ (VLQA doc-level + multihop):
    bảo đảm có 'query' và 'ground_truth_docs' = [{doc_number, article}]."""
    if not s.get("query"):
        s["query"] = s.get("question", "")
    if not s.get("ground_truth_docs"):
        dns = (
            s.get("ground_truth_doc_numbers")
            or ([s["ground_truth_doc_number"]] if s.get("ground_truth_doc_number") else [])
            or s.get("relevant_laws")
            or []
        )
        if dns:
            s["ground_truth_docs"] = [{"doc_number": dn, "article": ""} for dn in dns]
    return s


def retrieve_by_mode(
    retriever: Any,
    query: str,
    top_k: int,
    mode: str,
    must_be_effective: Optional[bool] = None,
    **retrieve_kwargs: Any,
) -> List[Dict[str, Any]]:
    """Thực thi truy xuất theo chế độ bóc tách thành phần (Ablation Mode)."""
    if mode == "dense_only":
        if must_be_effective is not None:
            return retriever._search_dense(query, top_k=top_k, must_be_effective=must_be_effective)
        return retriever._search_dense(query, top_k=top_k)
    if mode == "sparse_only":
        if must_be_effective is not None:
            return retriever._search_sparse_es(query, top_k=top_k, must_be_effective=must_be_effective)
        return retriever._search_sparse_es(query, top_k=top_k)
    if must_be_effective is not None:
        retrieve_kwargs["must_be_effective"] = must_be_effective
    return retriever.retrieve(query, top_k=top_k, **retrieve_kwargs)


def run_benchmark_evaluation(
    benchmark_dir: str | Path = BENCHMARK_DIR,
    output_dir: Optional[str | Path] = BENCHMARK_RESULTS_DIR,
    k_list: Optional[List[int]] = None,
    mode: str = "hybrid",
    retriever_instance: Optional[Any] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    k_thresholds = sorted(list(set(k_list or [1, 3, 5, 10])))
    max_k = max(k_thresholds)

    if retriever_instance is not None:
        retriever = retriever_instance
    else:
        from database.qdrant_client import QdrantClientWrapper
        from rag.es_retriever import LegalElasticsearchRetriever
        from rag.retriever import LegalHybridRetriever
        from sentence_transformers import SentenceTransformer
        from configs.config import config

        qdrant = QdrantClientWrapper(host=config.QDRANT_HOST, port=config.QDRANT_PORT)
        es = LegalElasticsearchRetriever(hosts=[config.ES_HOST], index_name=config.ES_INDEX_NAME)
        encoder = SentenceTransformer(config.BASE_MODEL_NAME, device=config.EMBED_DEVICE)
        retriever = LegalHybridRetriever(qdrant_wrapper=qdrant, es_retriever=es, encoder_model=encoder)

    datasets = load_benchmark(benchmark_dir)
    all_dataset_results = {}
    sample_level_metrics = {}

    for ds_name, samples in datasets.items():
        if ds_name == "vietlawbench_1000" and ("single_hop" in datasets and "multi_hop" in datasets):
            continue

        dataset_query_scores: List[Dict[str, Any]] = []
        for sample in samples:
            query = sample.get("query", "")
            if not query:
                continue

            retrieved_docs = retrieve_by_mode(retriever, query, top_k=max_k, mode=mode)
            metrics = evaluate_query(retrieved_docs, sample, k_thresholds)
            if metrics.get("is_valid_query", True):
                dataset_query_scores.append(metrics)

        total_samples = len(dataset_query_scores)
        aggregated_metrics = {"Total_Samples": total_samples, "Evaluation_Mode": mode}
        if total_samples > 0:
            for metric_key in dataset_query_scores[0].keys():
                if metric_key == "is_valid_query":
                    continue
                mean_val = sum(score[metric_key] for score in dataset_query_scores) / total_samples
                aggregated_metrics[f"Mean_{metric_key}"] = round(mean_val, 4)

        all_dataset_results[ds_name] = aggregated_metrics
        sample_level_metrics[ds_name] = dataset_query_scores

    if output_dir:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        summary_file = out_path / f"rrf_summary_{mode}.json"
        with open(summary_file, "w", encoding="utf-8") as f:
            json.dump(all_dataset_results, f, ensure_ascii=False, indent=2)

    return all_dataset_results, sample_level_metrics


def main():
    parser = argparse.ArgumentParser(description="Chương trình kiểm chuẩn truy xuất VietLawBERT-MRL")
    parser.add_argument("--benchmark-dir", default=str(BENCHMARK_DIR))
    parser.add_argument("--output-dir", default=str(BENCHMARK_RESULTS_DIR))
    parser.add_argument("--k-list", nargs="+", type=int, default=[1, 3, 5, 10])
    parser.add_argument("--mode", choices=["hybrid", "dense_only", "sparse_only"], default="hybrid")
    args = parser.parse_args()

    run_benchmark_evaluation(
        benchmark_dir=args.benchmark_dir,
        output_dir=args.output_dir,
        k_list=args.k_list,
        mode=args.mode,
    )


if __name__ == "__main__":
    main()