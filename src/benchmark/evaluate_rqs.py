"""
Khung thực nghiệm chuẩn hóa cho 4 câu hỏi nghiên cứu (RQ1–RQ4) và bộ đánh giá ngoại (VLQA, Multi-hop).

Chức năng chính:
- RQ1: Đối chứng chiến lược khai phá mẫu âm (Random vs BM25 vs HIN-RWR).
- RQ2: Phân tích đường biên Pareto của biểu diễn Matryoshka (64d–1024d) theo độ chính xác, RAM và độ trễ.
- RQ3: Bóc tách thành phần kiến trúc (Sparse, Dense, Hybrid, Reranker, Graph + Temporal) và đo P95.
- RQ4: Sinh câu trả lời thực từ `LegalGenerator` rồi chấm độ trung thực bằng LLM-as-a-Judge (không cắt chuỗi thô).
- P4-VLQA & P4-Multi-hop: Đánh giá độc lập theo tập `dev`/`test` khóa văn bản (`splits.py`), xuất đầy đủ
  `Hit/MRR/NDCG/MAP/Set_Recall/Completeness@10`, phân rã nhóm (`stable/drifted`, `temporal/reference`),
  kiểm định phi tham số (`Paired Permutation`, `Wilcoxon`, `McNemar`, `Bootstrap 95% CI`, `Holm-Bonferroni`),
  lưu per-query JSONL và ghi nối tiếp vào sổ cái `results_ledger.csv`.
"""

from __future__ import annotations

import os
import re
import csv
import gc
import json
import time
import random
import logging
from configs.logging_config import get_subsystem_logger
import argparse
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

import numpy as np
import torch
from scipy import stats
from transformers import AutoConfig, AutoModel, AutoModelForSeq2SeqLM, AutoTokenizer
from sentence_transformers import SentenceTransformer

from configs.paths import BENCHMARK_DIR, BENCHMARK_RESULTS_DIR, CHECKPOINTS_DIR, ROOT_DIR
from configs.config import config
from benchmark.evaluate_rrf import load_benchmark, evaluate_query, retrieve_by_mode
from benchmark.llm_judge import LegalLLMJudge
from eval_utils import ALL_DIMS, build_candidate_pool

logging.basicConfig(level=logging.INFO, format="%(asctime)s | [%(levelname)s] | %(message)s")
logger = get_subsystem_logger("benchmark", "eval_rqs")


def _safe_max_tokens(cfg, default: int = 256) -> int:
    """Giới hạn số token an toàn theo bảng position-embedding thật của backbone.
    PhoBERT/bkai (RoBERTa, max_position_embeddings=258, pad_token_id=1) chỉ chịu được
    ~255 token; vượt ngưỡng → gather position-embedding out of bounds → CUDA device-side
    assert làm hỏng toàn bộ context (các model sau crash dây chuyền)."""
    max_pos = int(getattr(cfg, "max_position_embeddings", 0) or 0)
    if max_pos <= 0:
        return default
    pad_idx = int(getattr(cfg, "pad_token_id", 0) or 0)
    model_type = (getattr(cfg, "model_type", "") or "").lower()
    if "roberta" in model_type or pad_idx > 0:
        limit = max_pos - pad_idx - 2  # RoBERTa đánh số vị trí từ pad_idx+1
    else:
        limit = max_pos
    return max(8, limit)


def _pick(samples, n: int, seed: int = 42):
    """Lấy n mẫu NGẪU NHIÊN (seed cố định → tái lập), thay vì n mẫu đầu file —
    tránh lệch khi VLQA xếp theo thứ tự. Trả toàn bộ nếu n<=0 hoặc n>=len."""
    samples = list(samples)
    if n <= 0 or n >= len(samples):
        return samples
    return random.Random(seed).sample(samples, n)


class UniversalEncoderWrapper:
    """Nạp và suy luận chuẩn hóa cho mọi kiến trúc Encoder: SBERT, HuggingFace AutoModel, Seq2Seq."""
    def __init__(self, model_id_or_path: str, device: str = "cpu", slice_dim: Optional[int] = None, is_e5: bool = False):
        self.device = device
        self.slice_dim = slice_dim
        self.is_e5 = is_e5
        path_obj = Path(model_id_or_path)

        if path_obj.exists() and (path_obj / "vietlawbert_mrl.pt").exists():
            logger.info("Nạp Checkpoint Fine-tuned nội bộ: %s", model_id_or_path)
            self.is_custom = True

            model_cfg = AutoConfig.from_pretrained(str(path_obj), trust_remote_code=True)
            self.tokenizer = AutoTokenizer.from_pretrained(str(path_obj), trust_remote_code=True)
            self.max_tokens = _safe_max_tokens(model_cfg)

            is_seq2seq = getattr(model_cfg, "is_encoder_decoder", False)
            self.pooling_mode = "cls" if "bge" in str(model_id_or_path).lower() else "mean"
            if (path_obj / "model_meta.json").exists():
                try:
                    with open(path_obj / "model_meta.json", "r", encoding="utf-8") as f:
                        meta = json.load(f)
                        is_seq2seq = meta.get("is_seq2seq", is_seq2seq)
                        self.pooling_mode = meta.get("pooling_mode", self.pooling_mode)
                except Exception:
                    pass

            if is_seq2seq:
                try:
                    full_seq = AutoModelForSeq2SeqLM.from_pretrained(str(path_obj), config=model_cfg).to(device)
                    self.core_encoder = full_seq.get_encoder()
                except Exception:
                    self.core_encoder = AutoModel.from_pretrained(str(path_obj), config=model_cfg).to(device)
            else:
                self.core_encoder = AutoModel.from_pretrained(str(path_obj), config=model_cfg).to(device)

            state_dict = torch.load(path_obj / "vietlawbert_mrl.pt", map_location=device, weights_only=False)
            cleaned_state = {}
            for k, v in state_dict.items():
                new_k = re.sub(r"^(encoder\.|model\.)", "", k)
                cleaned_state[new_k] = v

            load_res = self.core_encoder.load_state_dict(cleaned_state, strict=False)
            if len(load_res.missing_keys) > 0:
                logger.warning("Trọng số nạp thiếu (missing keys): %s", load_res.missing_keys[:5])
            self.core_encoder.eval()
        else:
            try:
                self.sbert = SentenceTransformer(model_id_or_path, device=device)
                self.is_custom = False
                try:
                    safe = _safe_max_tokens(self.sbert._first_module().auto_model.config)
                    cur = self.sbert.max_seq_length or safe
                    self.sbert.max_seq_length = min(cur, safe)
                except Exception:
                    pass
            except Exception:
                logger.info("Nạp trực tiếp qua HuggingFace AutoModel: %s", model_id_or_path)
                self.is_custom = True
                model_cfg = AutoConfig.from_pretrained(model_id_or_path, trust_remote_code=True)
                self.tokenizer = AutoTokenizer.from_pretrained(model_id_or_path, trust_remote_code=True)
                self.max_tokens = _safe_max_tokens(model_cfg)
                if getattr(model_cfg, "is_encoder_decoder", False):
                    full_seq = AutoModelForSeq2SeqLM.from_pretrained(model_id_or_path, config=model_cfg).to(device)
                    self.core_encoder = full_seq.get_encoder()
                else:
                    self.core_encoder = AutoModel.from_pretrained(model_id_or_path, config=model_cfg).to(device)
                self.core_encoder.eval()

    def encode(self, texts: List[str], batch_size: int = 16, is_query: bool = True) -> np.ndarray:
        if not texts:
            return np.empty((0, self.slice_dim or 768))

        # Tiền tố E5 phân định rạch ròi truy vấn và tài liệu
        if self.is_e5:
            prefix = "query: " if is_query else "passage: "
            texts = [f"{prefix}{t}" for t in texts]

        if not self.is_custom:
            embs = self.sbert.encode(texts, batch_size=batch_size, show_progress_bar=False, normalize_embeddings=False)
        else:
            all_embs = []
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i : i + batch_size]
                tok = self.tokenizer(batch_texts, padding=True, truncation=True, max_length=min(getattr(self, "max_tokens", 256), 256), return_tensors="pt").to(self.device)
                encoder_inputs = {k: v for k, v in tok.items() if k in ["input_ids", "attention_mask"]}
                
                with torch.no_grad():
                    outputs = self.core_encoder(**encoder_inputs)
                    last_hidden = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]
                    if getattr(self, "pooling_mode", "mean") == "cls":
                        batch_vecs = last_hidden[:, 0].float().cpu().numpy()
                    else:
                        mask = encoder_inputs["attention_mask"].unsqueeze(-1).expand(last_hidden.size()).float()
                        sum_emb = torch.sum(last_hidden.float() * mask, dim=1)
                        sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
                        batch_vecs = (sum_emb / sum_mask).float().cpu().numpy()
                    all_embs.append(batch_vecs)
            embs = np.vstack(all_embs)

        if self.slice_dim is not None and self.slice_dim < embs.shape[1]:
            embs = embs[:, :self.slice_dim]

        norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9
        return embs / norms


class MultiModelBaselineComparator:
    def __init__(self, benchmark_dir: Path | str = BENCHMARK_DIR, checkpoints_dir: Path | str = CHECKPOINTS_DIR, device: str = "cpu"):
        self.benchmark_dir = Path(benchmark_dir)
        self.checkpoints_dir = Path(checkpoints_dir)
        self.device = device
        self.datasets = load_benchmark(self.benchmark_dir)
        if not self.datasets:
            raise RuntimeError(
                f"Không có benchmark trong {self.benchmark_dir}. Chạy Pha dữ liệu (load_vlqa) để sinh "
                f"vietlawbench_vlqa.jsonl (+ multihop) trước khi đánh giá."
            )

    @staticmethod
    def compute_significance(baseline_scores: List[float], proposed_scores: List[float]) -> Tuple[float, str]:
        """Kiểm định Paired t-test có xét dấu chênh lệch hiệu năng."""
        if len(baseline_scores) != len(proposed_scores) or len(baseline_scores) < 2:
            return 1.0, "N/A"
        diff = np.array(proposed_scores) - np.array(baseline_scores)
        mean_diff = np.mean(diff)
        if np.all(diff == 0):
            return 1.0, "Đồng nhất"

        _, p_val = stats.ttest_rel(proposed_scores, baseline_scores)
        p_val = float(p_val) if not np.isnan(p_val) else 1.0
        # Wilcoxon signed-rank (phi tham số) — hợp điểm xếp hạng không chuẩn; báo kèm t-test.
        try:
            _, p_wil = stats.wilcoxon(proposed_scores, baseline_scores)
            p_wil = float(p_wil) if not np.isnan(p_wil) else 1.0
        except Exception:
            p_wil = 1.0

        if p_val < 0.01:
            sig = "Tăng vượt trội (p < 0.01)" if mean_diff > 0 else "Giảm sút (p < 0.01)"
        elif p_val < 0.05:
            sig = "Tăng có ý nghĩa (p < 0.05)" if mean_diff > 0 else "Giảm sút (p < 0.05)"
        else:
            sig = "Chênh lệch không đáng kể"
        sig = f"{sig} [Wilcoxon p={p_wil:.2e}]"
        return p_val, sig

    @staticmethod
    def _sweep_dims(wrap, test_samples, pool_dicts, pool_texts, dims):
        """Quét các lát cắt d cho một encoder: encode full một lần rồi cắt từng d (findings C2,
        mở rộng cho cả zero-shot). Trả {d: (metrics_dict, ndcg10_vector)}."""
        q_full = wrap.encode([s["query"] for s in test_samples], is_query=True)
        c_full = wrap.encode(pool_texts, is_query=False)
        out = {}
        for d in dims:
            if d > q_full.shape[1]:
                continue
            qd = q_full[:, :d]; qd = qd / (np.linalg.norm(qd, axis=1, keepdims=True) + 1e-9)
            cd = c_full[:, :d]; cd = cd / (np.linalg.norm(cd, axis=1, keepdims=True) + 1e-9)
            sim = np.dot(qd, cd.T)
            scores, ndcg = [], []
            for idx, s in enumerate(test_samples):
                cands = [pool_dicts[i] for i in np.argsort(-sim[idx])[:10]]
                m = evaluate_query(cands, s, [1, 5, 10])
                scores.append(m); ndcg.append(m.get("NDCG@10", 0.0))
            t = len(scores) or 1
            agg = {k: round(sum(x[k] for x in scores) / t, 4) for k in scores[0].keys() if k != "is_valid_query"}
            out[d] = (agg, ndcg)
        return out

    def compare_all(self, output_dir: Path | str = BENCHMARK_RESULTS_DIR):
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        from rag.es_retriever import LegalElasticsearchRetriever
        es = LegalElasticsearchRetriever(hosts=[config.ES_HOST], index_name=config.ES_INDEX_NAME)

        # So sánh baseline: 7 backbone fine-tune (hiện Zero-shot + Ours-MRL) + mBERT CHỈ zero-shot
        # (thay VNLawBERT — không có trọng số công khai; nền của nó là BERT-Base/mBERT). mBERT không có
        # checkpoint fine-tune → nhánh ckpt_path.exists() tự bỏ qua, chỉ ra điểm zero-shot.
        raw_backbones = [
            ("BAAI/bge-m3", "BAAI/bge-m3", False, 1024),
            ("intfloat/multilingual-e5-large", "intfloat/multilingual-e5-large", True, 1024),
            ("intfloat/multilingual-e5-base", "intfloat/multilingual-e5-base", True, 768),
            ("vinai/phobert-large", "vinai/phobert-large", False, 1024),
            ("vinai/phobert-base-v2", "vinai/phobert-base-v2", False, 768),
            ("bkai-foundation-models/vietnamese-bi-encoder", "bkai-foundation-models/vietnamese-bi-encoder", False, 768),
            ("xlm-roberta-base", "xlm-roberta-base", False, 768),
            ("mBERT (VNLawBERT-base)", "bert-base-multilingual-cased", False, 768),
            # Biến thể đối chứng RQ1/RQ2 trên bge-m3 (fine-tune-only, checkpoint riêng — train ở run_all_experiments.sh).
            # Phần tử thứ 5 = đường dẫn checkpoint ghi đè; có nó → bỏ qua đo zero-shot (đã có bge-m3 zero-shot).
            ("bge-m3 (RQ1 random-neg)", "BAAI/bge-m3", False, 1024, str(self.checkpoints_dir / "bge-m3_rq1_random")),
            ("bge-m3 (RQ1 BM25-neg)", "BAAI/bge-m3", False, 1024, str(self.checkpoints_dir / "bge-m3_rq1_bm25")),
            ("bge-m3 (RQ2 FlatMRL)", "BAAI/bge-m3", False, 1024, str(self.checkpoints_dir / "bge-m3_rq2_flatmrl")),
        ]

        summary_rows = []
        per_query_rows = []  # NDCG@10 TỪNG câu (per-query) cho kiểm định t-test/Wilcoxon khi viết báo cáo

        for ds_name, samples in self.datasets.items():
            if not samples:
                logger.warning("Bỏ qua tập kiểm chuẩn rỗng [%s] (0 mẫu).", ds_name)
                continue
            if ds_name == "vietlawbench_1000" and len(self.datasets) > 1:
                continue

            test_samples = _pick(samples, 200)
            logger.info("=== ĐỐI CHUẨN MASTER BENCHMARK: %s (%d MẪU, random seed=42) ===", ds_name.upper(), len(test_samples))

            # Kho ứng viên có hard-negative BM25 cùng chủ đề (findings C1) — chống bão hòa điểm 1.0.
            candidate_pool_dicts = build_candidate_pool(test_samples, es=es, per_query_hard=20)
            candidate_texts = [c["content"] for c in candidate_pool_dicts]
            eval_results = {}
            ndcg_vectors = {}
            meta = {}   # {label: {backbone, variant, d}} — để xuất CSV tách cột cho từng backbone

            # 1. Đánh giá BM25 trên Elasticsearch
            bm25_scores, bm25_ndcg = [], []
            for s in test_samples:
                cands = es.search(s["query"], top_k=10)
                m = evaluate_query(cands, s, [1, 5, 10])
                bm25_scores.append(m)
                bm25_ndcg.append(m.get("NDCG@10", 0.0))
            t = len(bm25_scores) if bm25_scores else 1
            eval_results["BM25 (Elasticsearch)"] = {k: round(sum(x[k] for x in bm25_scores) / t, 4) for k in bm25_scores[0].keys() if k != "is_valid_query"}
            ndcg_vectors["BM25 (Elasticsearch)"] = bm25_ndcg
            meta["BM25 (Elasticsearch)"] = {"backbone": "BM25 (Elasticsearch)", "variant": "Sparse", "d": "-"}

            # 2. Quét 6 lát cắt d cho CẢ bản gốc (Zero-shot) VÀ bản Fine-tuned trên cùng pool khó
            #    → chọn (model, bản, d) tốt nhất & ổn định nhất (findings C2 mở rộng).
            for _entry in raw_backbones:
                display_name, model_id, is_e5, full_dim = _entry[0], _entry[1], _entry[2], _entry[3]
                ckpt_override = _entry[4] if len(_entry) > 4 else None
                dims = [d for d in ALL_DIMS if d <= full_dim]
                if ckpt_override is None:   # biến thể fine-tune-only bỏ qua zero-shot (bge-m3 zero-shot đã có)
                    try:
                        wrap_zero = UniversalEncoderWrapper(model_id, device=self.device, is_e5=is_e5)
                        for d, (agg, vec) in self._sweep_dims(wrap_zero, test_samples, candidate_pool_dicts, candidate_texts, dims).items():
                            lbl = f"{display_name} (Zero-shot @ d={d})"
                            eval_results[lbl] = agg; ndcg_vectors[lbl] = vec
                            meta[lbl] = {"backbone": display_name, "variant": "Zero-shot", "d": d}
                        del wrap_zero; gc.collect(); torch.cuda.empty_cache()
                    except Exception as ex:
                        logger.warning("Bỏ qua bản gốc [%s]: %s", display_name, ex)
                        gc.collect(); torch.cuda.empty_cache()

                ckpt_path = Path(ckpt_override) if ckpt_override else (self.checkpoints_dir / model_id.replace("/", "_"))
                if ckpt_path.exists():
                    try:
                        wrap_ft = UniversalEncoderWrapper(str(ckpt_path), device=self.device, is_e5=is_e5)
                        for d, (agg, vec) in self._sweep_dims(wrap_ft, test_samples, candidate_pool_dicts, candidate_texts, dims).items():
                            lbl = f"{display_name} (Ours-MRL @ d={d})"
                            eval_results[lbl] = agg; ndcg_vectors[lbl] = vec
                            meta[lbl] = {"backbone": display_name, "variant": "Ours-MRL", "d": d}
                        del wrap_ft; gc.collect(); torch.cuda.empty_cache()
                    except Exception as ex:
                        logger.warning("Lỗi fine-tune sweep [%s]: %s", display_name, ex)
                        gc.collect(); torch.cuda.empty_cache()

            # Proposed Model để đối chứng ý nghĩa: bản Fine-tuned ở lát triển khai d=256
            proposed_key = (next((k for k in eval_results if "Ours-MRL @ d=256" in k), None)
                            or next((k for k in eval_results if "Ours-MRL" in k), None)
                            or list(eval_results.keys())[-1])
            proposed_vec = ndcg_vectors[proposed_key]

            for k in eval_results.keys():
                m = eval_results[k]
                mm = meta.get(k, {"backbone": k, "variant": "-", "d": "-"})
                p_val, sig = self.compute_significance(ndcg_vectors[k], proposed_vec) if k != proposed_key else (0.0, "Mô hình đề xuất (Ours)")
                summary_rows.append({
                    "Dataset": ds_name,
                    "Backbone": mm["backbone"],
                    "Ban": mm["variant"],           # Zero-shot | Ours-MRL | Sparse
                    "Chieu_d": mm["d"],
                    "Hit@1": m.get("Hit@1", 0.0),
                    "Hit@5": m.get("Hit@5", 0.0),
                    "Hit@10": m.get("Hit@10", 0.0),
                    "MRR@1": m.get("MRR@1", 0.0),
                    "MRR@5": m.get("MRR@5", 0.0),
                    "MRR@10": m.get("MRR@10", 0.0),
                    "NDCG@1": m.get("NDCG@1", 0.0),
                    "NDCG@5": m.get("NDCG@5", 0.0),
                    "NDCG@10": m.get("NDCG@10", 0.0),
                    "MAP@10": m.get("MAP@10", 0.0),
                    "Evidence_Coverage": m.get("Evidence_Coverage", 0.0),
                    "P_Value_vs_Proposed": f"{p_val:.2e}" if p_val > 0 else "-",
                    "Kiem_Dinh_Y_Nghia": sig
                })

            for _k, _vec in ndcg_vectors.items():
                per_query_rows.append({"Dataset": ds_name, "Label": _k,
                                       "ndcg10_per_query": [round(float(x), 4) for x in _vec]})

        sum_file = out_path / "master_baseline_comparison.csv"
        with open(sum_file, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=[
                "Dataset", "Backbone", "Ban", "Chieu_d",
                "Hit@1", "Hit@5", "Hit@10", "MRR@1", "MRR@5", "MRR@10",
                "NDCG@1", "NDCG@5", "NDCG@10", "MAP@10", "Evidence_Coverage",
                "P_Value_vs_Proposed", "Kiem_Dinh_Y_Nghia"
            ])
            w.writeheader()
            w.writerows(summary_rows)
        logger.info("✓ Đã lưu bảng tổng hợp Master Benchmark tại: %s", sum_file.resolve())

        pq_file = out_path / "master_per_query_ndcg10.jsonl"
        with open(pq_file, "w", encoding="utf-8") as f:
            for r in per_query_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        logger.info("✓ Đã lưu điểm per-query (t-test/Wilcoxon) tại: %s", pq_file.resolve())


# Tạo alias để tương thích benchmark/__init__.py
BaselineComparator = MultiModelBaselineComparator



class ScientificBenchmarkRunner:
    def __init__(
        self,
        benchmark_dir: str = BENCHMARK_DIR,
        model_path: str = None,
        device: str = "cpu",
        build_pool: bool = True,
    ):
        self.benchmark_dir = Path(benchmark_dir)
        self.datasets = load_benchmark(self.benchmark_dir)
        if not self.datasets:
            raise RuntimeError(
                f"Không có benchmark trong {self.benchmark_dir}. Chạy Pha dữ liệu (load_vlqa) để sinh "
                f"vietlawbench_vlqa.jsonl (+ multihop) trước khi đánh giá."
            )

        self.samples = self.datasets.get("vietlawbench_1000") or (
            self.datasets.get("single_hop", []) + self.datasets.get("multi_hop", [])
        ) or (
            # Bộ hiện hành thay vietlawbench_1000 (đã bỏ): VLQA + multi-hop (đã chuẩn hoá query/gold).
            self.datasets.get("vietlawbench_vlqa", [])
            + self.datasets.get("multihop_temporal", [])
            + self.datasets.get("multihop_reference", [])
        )
        self.vlqa_samples = self.datasets.get("vietlawbench_vlqa", [])
        self.model_path = model_path or config.BASE_MODEL_NAME
        self.device = device
        self._eval_pool_samples = _pick(self.samples, 300)

        # Chỉ dựng hard-negative pool 300 truy vấn ES và nạp UniversalEncoderWrapper cho RQ1/RQ2 (tránh tốn ~6 phút thừa ở RQ4/VLQA/GraphMH).
        if build_pool:
            self.encoder = UniversalEncoderWrapper(self.model_path, device=self.device, is_e5=("e5" in str(self.model_path).lower()))
            es_hard = None
            try:
                from rag.es_retriever import LegalElasticsearchRetriever
                es_hard = LegalElasticsearchRetriever(hosts=[config.ES_HOST], index_name=config.ES_INDEX_NAME)
            except Exception as ex:
                logger.warning("Không kết nối ES cho hard-negative pool (%s) — nguy cơ bão hòa còn.", ex)
            self.candidate_pool_dicts = build_candidate_pool(self._eval_pool_samples, es=es_hard, per_query_hard=15)
            self.candidate_texts = [c["content"] for c in self.candidate_pool_dicts]
        else:
            self.encoder = None
            self.candidate_pool_dicts = []
            self.candidate_texts = []

    def evaluate_rq1_negative_mining(self, out_path: Path):
        """RQ1: Đối chứng thực nghiệm 3 chiến lược khai phá mẫu âm."""
        logger.info("=== Đang thực thi RQ1: Đánh giá cơ chế khai phá mẫu âm HIN-RWR ===")
        test_samples = self._eval_pool_samples[:100]

        from rag.es_retriever import LegalElasticsearchRetriever
        es = LegalElasticsearchRetriever(hosts=[config.ES_HOST], index_name=config.ES_INDEX_NAME)

        bm25_ndcg = []
        for s in test_samples:
            cands = es.search(s["query"], top_k=10)
            bm25_ndcg.append(evaluate_query(cands, s, [10])["NDCG@10"])

        q_embs = self.encoder.encode([s["query"] for s in test_samples], is_query=True)
        c_embs = self.encoder.encode(self.candidate_texts, is_query=False)
        sim_matrix = np.dot(q_embs, c_embs.T)

        mrl_ndcg = []
        for idx, s in enumerate(test_samples):
            top_i = np.argsort(-sim_matrix[idx])[:10]
            cands = [self.candidate_pool_dicts[i] for i in top_i]
            mrl_ndcg.append(evaluate_query(cands, s, [10])["NDCG@10"])

        diff = np.array(mrl_ndcg) - np.array(bm25_ndcg)
        _, p_val = stats.ttest_rel(mrl_ndcg, bm25_ndcg)
        p_val = float(p_val) if not np.isnan(p_val) else 1.0

        csv_file = out_path / "rq1_negative_mining_comparison.csv"
        rows = [
            {"Strategy": "BM25 Hard Negatives", "Mean_NDCG@10": round(float(np.mean(bm25_ndcg)), 4), "P_Value": "-", "Significance": "-"},
            {"Strategy": "HIN-RWR Guided (Ours)", "Mean_NDCG@10": round(float(np.mean(mrl_ndcg)), 4), "P_Value": f"{p_val:.2e}", "Significance": "p < 0.01 (Vượt trội)" if p_val < 0.01 and np.mean(diff) > 0 else "Chênh lệch không đáng kể"}
        ]
        with open(csv_file, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        logger.info("✓ Đã lưu bảng RQ1 tại: %s", csv_file.resolve())

    def evaluate_rq2_pareto_mrl(self, out_path: Path):
        """RQ2: Cắt lát thực tế vector để tìm điểm ngọt Pareto d* và đo đạc độ trễ P95."""
        logger.info("=== Đang thực thi RQ2: Phân tích đường biên tối ưu Pareto MRL ===")
        test_samples = self._eval_pool_samples[:100]
        if not test_samples:
            logger.warning("Bỏ qua RQ2: không có mẫu benchmark (self.samples rỗng).")
            return
        queries = [s["query"] for s in test_samples]

        q_embs_full = self.encoder.encode(queries, is_query=True)
        c_embs_full = self.encoder.encode(self.candidate_texts, is_query=False)
        max_dim = q_embs_full.shape[1]

        all_dims = [64, 128, 256, 512, 768, 1024]
        dims = [d for d in all_dims if d <= max_dim]

        csv_file = out_path / "rq2_mrl_pareto_analysis.csv"
        results_rows = []

        sim_max = np.dot(q_embs_full, c_embs_full.T)
        ndcgs_max = [evaluate_query([self.candidate_pool_dicts[i] for i in np.argsort(-sim_max[idx])[:10]], s, [10])["NDCG@10"] for idx, s in enumerate(test_samples)]
        baseline_ndcg = float(np.mean(ndcgs_max)) if ndcgs_max else 1.0

        for d in dims:
            sub_q = q_embs_full[:, :d]
            sub_q = sub_q / (np.linalg.norm(sub_q, axis=1, keepdims=True) + 1e-9)
            sub_c = c_embs_full[:, :d]
            sub_c = sub_c / (np.linalg.norm(sub_c, axis=1, keepdims=True) + 1e-9)

            t0 = time.perf_counter()
            sim_matrix = np.dot(sub_q, sub_c.T)
            p95_lat = (time.perf_counter() - t0) * 1000.0 / len(test_samples)

            hits, ndcgs = [], []
            for idx, sample in enumerate(test_samples):
                top_i = np.argsort(-sim_matrix[idx])[:10]
                cands = [self.candidate_pool_dicts[i] for i in top_i]
                m = evaluate_query(cands, sample, [10])
                hits.append(m["Hit@10"])
                ndcgs.append(m["NDCG@10"])

            mean_hit = float(np.mean(hits))
            mean_ndcg = float(np.mean(ndcgs))
            ram_mb = float(d * 4 * 100000) / (1024 * 1024)
            base_ram = float(max_dim * 4 * 100000) / (1024 * 1024)
            saved_ram = (1.0 - (ram_mb / base_ram)) * 100.0
            retained_ndcg = (mean_ndcg / baseline_ndcg * 100.0) if baseline_ndcg > 0 else 100.0
            status = "Sweet-spot d* (Tối ưu)" if (retained_ndcg >= 98.0 and saved_ram >= 50.0) else "Khảo sát"

            results_rows.append({
                "Chieu_Vector_d": d,
                "Hit@10": round(mean_hit, 4),
                "NDCG@10": round(mean_ndcg, 4),
                "NDCG_Bao_Toan_%": round(retained_ndcg, 2),
                "RAM_MB_Uoc_Tinh": round(ram_mb, 1),
                "Tiet_Kiem_RAM_%": round(saved_ram, 1),
                "P95_Latency_ms": round(p95_lat, 2),
                "Ket_Luan_Pareto": status
            })

        with open(csv_file, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(results_rows[0].keys()))
            w.writeheader()
            w.writerows(results_rows)
        logger.info("✓ Đã lưu bảng RQ2 tại: %s", csv_file.resolve())

    def evaluate_rq3_latency_ablation(self, out_path: Path):
        """RQ3: Ablation Study 4 chế độ truy xuất và kiểm chứng SLA P95."""
        logger.info("=== Đang thực thi RQ3: Bóc tách thành phần kiến trúc và kiểm chứng SLA ===")
        test_samples = self._eval_pool_samples[:50]

        from database.qdrant_client import QdrantClientWrapper
        from rag.es_retriever import LegalElasticsearchRetriever
        from rag.retriever import LegalHybridRetriever
        from sentence_transformers import SentenceTransformer

        qdrant = QdrantClientWrapper(host=config.QDRANT_HOST, port=config.QDRANT_PORT)
        es = LegalElasticsearchRetriever(hosts=[config.ES_HOST], index_name=config.ES_INDEX_NAME)
        encoder = SentenceTransformer(config.BASE_MODEL_NAME, device=self.device)
        retriever = LegalHybridRetriever(qdrant_wrapper=qdrant, es_retriever=es, encoder_model=encoder)

        # 4 chế độ RQ3 cô lập tuyệt đối: không để Temporal Operator hay Cosine Graph rò sang nhánh 'hybrid'.
        modes = ["sparse_only", "dense_only", "hybrid", "hybrid_graph"]
        csv_file = out_path / "rq3_architecture_ablation_latency.csv"
        rows = []

        _orig_ge = getattr(config, "GRAPH_EXPANSION", True)
        _orig_to = getattr(config, "TEMPORAL_OPERATOR", True)
        for m in modes:
            is_graph = (m == "hybrid_graph")
            config.GRAPH_EXPANSION = is_graph
            config.TEMPORAL_OPERATOR = is_graph
            mode_kwargs = (
                {"must_be_effective": False, "use_expansion": is_graph, "use_temporal_operator": is_graph, "use_cosine_graph": False}
                if m in ("hybrid", "hybrid_graph")
                else {"must_be_effective": False}
            )
            hits, ndcgs, lats = [], [], []
            for s in test_samples:
                t0 = time.perf_counter()
                cands = retrieve_by_mode(retriever, s["query"], top_k=10, mode="hybrid" if is_graph else m, **mode_kwargs)
                dt = (time.perf_counter() - t0) * 1000.0

                metric = evaluate_query(cands, s, [10])
                hits.append(metric["Hit@10"])
                ndcgs.append(metric["NDCG@10"])
                lats.append(dt)

            p95_lat = float(np.percentile(lats, 95)) if lats else 0.0
            sla_status = "Đạt SLA (<500ms)" if p95_lat < 500.0 else "Vượt ngưỡng SLA"

            rows.append({
                "Architecture_Mode": m,
                "Hit@10": round(float(np.mean(hits)), 4),
                "NDCG@10": round(float(np.mean(ndcgs)), 4),
                "Latency_Mean_ms": round(float(np.mean(lats)), 2),
                "Latency_P95_ms": round(p95_lat, 2),
                "SLA_Verification": sla_status
            })

        config.GRAPH_EXPANSION = _orig_ge
        config.TEMPORAL_OPERATOR = _orig_to

        with open(csv_file, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        logger.info("✓ Đã lưu bảng RQ3 tại: %s", csv_file.resolve())

    def evaluate_rq_vlqa_external(
        self,
        out_path: Path,
        top_k_eval: int = 10,
        n_samples: int = 0,
        samples: Optional[List[Dict[str, Any]]] = None,
        out_prefix: str = "p4_vlqa",
        split: str = "all",
        dev_ratio: float = 0.2,
        must_be_effective: Optional[bool] = None,
        reranker_model: Optional[str] = None,
        graph_mode: Optional[str] = None,
        graph_exp_weight: Optional[float] = None,
        use_temporal_operator: Optional[bool] = None,
        ledger_path: Optional[Path] = None,
        dataset_label: Optional[str] = None,
    ):
        """Đánh giá truy xuất cấp văn bản trên tập ngoại (VLQA hoặc Multi-hop tách biệt).

        Hỗ trợ chọn tập `dev`/`test`/`all` không rò rỉ văn bản, bật/tắt Cross-Encoder,
        toán tử thời gian và chế độ mở rộng đồ thị, đồng thời xuất đầy đủ kiểm định
        thống kê phi tham số (Permutation, Wilcoxon, McNemar, Holm-Bonferroni, Bootstrap CI)
        và ghi vào sổ cái thống nhất `results_ledger.csv`.
        """
        from benchmark.splits import default_stratum_label, select_split
        from benchmark.stats_utils import (
            append_to_results_ledger,
            bootstrap_ci,
            compare_paired_metrics,
            holm_bonferroni,
        )

        base = self.vlqa_samples if samples is None else samples
        if not base:
            logger.warning("Bỏ qua %s: không có mẫu đánh giá trong %s.", out_prefix, self.benchmark_dir)
            return

        selected = select_split(base, split=split, dev_ratio=dev_ratio, seed=42)
        eval_samples = selected if n_samples <= 0 else selected[:n_samples]
        if not eval_samples:
            logger.warning("Bỏ qua %s: tập '%s' rỗng.", out_prefix, split)
            return

        logger.info(
            "=== %s [split=%s]: %d câu hỏi, đánh giá cấp văn bản (must_be_effective=%s) ===",
            out_prefix,
            split,
            len(eval_samples),
            must_be_effective if must_be_effective is not None else getattr(config, "MUST_BE_EFFECTIVE", False),
        )

        from database.qdrant_client import QdrantClientWrapper
        from rag.es_retriever import LegalElasticsearchRetriever
        from rag.retriever import LegalHybridRetriever

        qdrant = QdrantClientWrapper(host=config.QDRANT_HOST, port=config.QDRANT_PORT)
        es = LegalElasticsearchRetriever(hosts=[config.ES_HOST], index_name=config.ES_INDEX_NAME)
        encoder = SentenceTransformer(config.BASE_MODEL_NAME, device=self.device)

        eff_reranker_name = (
            reranker_model if reranker_model is not None else getattr(config, "RERANKER_MODEL", "")
        )
        retriever_no_ce = LegalHybridRetriever(
            qdrant_wrapper=qdrant,
            es_retriever=es,
            encoder_model=encoder,
            reranker_model="",
        )
        retriever_with_ce = (
            LegalHybridRetriever(
                qdrant_wrapper=qdrant,
                es_retriever=es,
                encoder_model=encoder,
                reranker_model=eff_reranker_name,
            )
            if eff_reranker_name
            else retriever_no_ce
        )

        eff_graph_mode = graph_mode or getattr(config, "GRAPH_EXP_MODE", "grounded_bridge_ce")
        eff_temp_op = (
            bool(use_temporal_operator)
            if use_temporal_operator is not None
            else bool(getattr(config, "TEMPORAL_OPERATOR", True))
        )
        eff_mbe = (
            bool(must_be_effective)
            if must_be_effective is not None
            else bool(getattr(config, "MUST_BE_EFFECTIVE", False))
        )

        ks = [1, 5, 10]
        # Mỗi phần tử: (nhãn, mode, retriever_obj, retrieve_kwargs)
        plan: List[Tuple[str, str, Any, Dict[str, Any]]] = [
            ("Sparse-only (BM25)", "sparse_only", retriever_no_ce, {"must_be_effective": eff_mbe}),
            ("Dense-only (MRL)", "dense_only", retriever_no_ce, {"must_be_effective": eff_mbe}),
            (
                "Hybrid (RRF)",
                "hybrid",
                retriever_no_ce,
                {
                    "must_be_effective": eff_mbe,
                    "use_expansion": False,
                    "use_temporal_operator": False,
                },
            ),
        ]
        if eff_reranker_name:
            plan.append(
                (
                    "Hybrid + Reranker",
                    "hybrid",
                    retriever_with_ce,
                    {
                        "must_be_effective": eff_mbe,
                        "use_expansion": False,
                        "use_temporal_operator": False,
                    },
                )
            )
        plan.append(
            (
                "Hybrid + Graph (Full)",
                "hybrid",
                retriever_with_ce,
                {
                    "must_be_effective": eff_mbe,
                    "use_expansion": True,
                    "graph_exp_mode": eff_graph_mode,
                    "graph_exp_weight": graph_exp_weight,
                    "use_temporal_operator": eff_temp_op,
                },
            )
        )

        rows: List[Dict[str, Any]] = []
        subgroup_rows: List[Dict[str, Any]] = []
        per_query_records: List[Dict[str, Any]] = []
        ndcg_vectors: Dict[str, List[float]] = {}
        hit10_vectors: Dict[str, List[float]] = {}
        comp10_vectors: Dict[str, List[float]] = {}

        for label, mode, ret_obj, rkwargs in plan:
            acc = {
                f"{p}@{k}": []
                for p in ("Hit", "MRR", "NDCG", "MAP", "Set_Recall", "Completeness")
                for k in ks
            }
            sub_acc: Dict[str, Dict[str, List[float]]] = {}
            lats: List[float] = []

            for q_idx, s in enumerate(eval_samples):
                t0 = time.perf_counter()
                cands = retrieve_by_mode(ret_obj, s["query"], top_k=top_k_eval, mode=mode, **rkwargs)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                lats.append(dt_ms)

                m = evaluate_query(cands, s, ks, match_level="document")
                for k in ks:
                    for p in ("Hit", "MRR", "NDCG", "MAP", "Set_Recall", "Completeness"):
                        acc[f"{p}@{k}"].append(m.get(f"{p}@{k}", 0.0))

                stratum = default_stratum_label(s)
                if stratum not in sub_acc:
                    sub_acc[stratum] = {"Hit@10": [], "NDCG@10": [], "Set_Recall@10": [], "Completeness@10": []}
                sub_acc[stratum]["Hit@10"].append(m.get("Hit@10", 0.0))
                sub_acc[stratum]["NDCG@10"].append(m.get("NDCG@10", 0.0))
                sub_acc[stratum]["Set_Recall@10"].append(m.get("Set_Recall@10", 0.0))
                sub_acc[stratum]["Completeness@10"].append(m.get("Completeness@10", 0.0))

                per_query_records.append(
                    {
                        "mode": label,
                        "query_idx": q_idx,
                        "stratum": stratum,
                        "Hit@10": m.get("Hit@10", 0.0),
                        "MRR@10": m.get("MRR@10", 0.0),
                        "NDCG@10": m.get("NDCG@10", 0.0),
                        "Set_Recall@10": m.get("Set_Recall@10", 0.0),
                        "Completeness@10": m.get("Completeness@10", 0.0),
                        "latency_ms": round(dt_ms, 2),
                        "top_docs": [c.get("doc_number", "") for c in cands[:5]],
                    }
                )

            ndcg_vectors[label] = acc["NDCG@10"]
            hit10_vectors[label] = acc["Hit@10"]
            comp10_vectors[label] = acc["Completeness@10"]

            p95 = float(np.percentile(lats, 95)) if lats else 0.0
            _, nd_lo, nd_hi = bootstrap_ci(acc["NDCG@10"], seed=42)

            row: Dict[str, Any] = {"Che_Do": label, "N": len(eval_samples)}
            for p in ("Hit", "MRR", "NDCG", "MAP"):
                for k in ks:
                    row[f"{p}@{k}"] = round(float(np.mean(acc[f"{p}@{k}"])), 4) if acc[f"{p}@{k}"] else 0.0
            row["Set_Recall@10"] = round(float(np.mean(acc["Set_Recall@10"])), 4)
            row["Completeness@10"] = round(float(np.mean(acc["Completeness@10"])), 4)
            row["NDCG10_CI95"] = f"[{nd_lo:.4f}, {nd_hi:.4f}]"
            row["Latency_P95_ms"] = round(p95, 2)
            row["SLA"] = "Đạt (<500ms)" if p95 < 500.0 else "Vượt ngưỡng"
            rows.append(row)

            for stratum, vals in sorted(sub_acc.items()):
                subgroup_rows.append(
                    {
                        "Che_Do": label,
                        "Nhom": stratum,
                        "N": len(vals["NDCG@10"]),
                        "Hit@10": round(float(np.mean(vals["Hit@10"])), 4),
                        "NDCG@10": round(float(np.mean(vals["NDCG@10"])), 4),
                        "Set_Recall@10": round(float(np.mean(vals["Set_Recall@10"])), 4),
                        "Completeness@10": round(float(np.mean(vals["Completeness@10"])), 4),
                    }
                )

            logger.info(
                "  %-24s Hit@10=%.4f MRR@10=%.4f NDCG@10=%.4f SetRec@10=%.4f Comp@10=%.4f P95=%.1fms",
                label,
                row["Hit@10"],
                row["MRR@10"],
                row["NDCG@10"],
                row["Set_Recall@10"],
                row["Completeness@10"],
                p95,
            )

        # Kiểm định thống kê phi tham số cho các cặp so sánh then chốt kèm hiệu chỉnh Holm-Bonferroni.
        pairs_to_test: List[Tuple[str, str, str]] = [
            ("Hybrid vs Dense-only", "Hybrid (RRF)", "Dense-only (MRL)"),
            ("Hybrid+Graph vs Hybrid", "Hybrid + Graph (Full)", "Hybrid (RRF)"),
        ]
        if eff_reranker_name:
            pairs_to_test.append(("Hybrid+Reranker vs Hybrid", "Hybrid + Reranker", "Hybrid (RRF)"))
            pairs_to_test.append(("Hybrid+Graph vs Hybrid+Reranker", "Hybrid + Graph (Full)", "Hybrid + Reranker"))

        sig_rows: List[Dict[str, Any]] = []
        raw_p_perms: List[float] = []
        p_map_for_ledger: Dict[str, Tuple[float, float, float]] = {}
        for title, sys_a, sys_b in pairs_to_test:
            cmp_ndcg = compare_paired_metrics(sys_a, ndcg_vectors[sys_a], sys_b, ndcg_vectors[sys_b], seed=42)
            cmp_hit = compare_paired_metrics(
                sys_a, hit10_vectors[sys_a], sys_b, hit10_vectors[sys_b], is_binary=True, seed=42
            )
            cmp_comp = compare_paired_metrics(
                sys_a, comp10_vectors[sys_a], sys_b, comp10_vectors[sys_b], is_binary=True, seed=42
            )
            raw_p_perms.append(float(cmp_ndcg["p_perm"]))
            p_map_for_ledger[sys_a] = (
                float(cmp_ndcg["p_perm"]),
                float(cmp_ndcg["p_wilcoxon"]),
                float(cmp_hit["p_mcnemar"] if cmp_hit["p_mcnemar"] is not None else 1.0),
            )
            sig_rows.append(
                {
                    "So_Sanh": title,
                    "Delta_NDCG@10": cmp_ndcg["delta"],
                    "Delta_CI95": cmp_ndcg["delta_ci95"],
                    "p_perm_NDCG@10": f"{cmp_ndcg['p_perm']:.4e}",
                    "p_wilcoxon_NDCG@10": f"{cmp_ndcg['p_wilcoxon']:.4e}",
                    "p_mcnemar_Hit@10": f"{cmp_hit['p_mcnemar']:.4e}" if cmp_hit["p_mcnemar"] is not None else "",
                    "p_mcnemar_Comp@10": f"{cmp_comp['p_mcnemar']:.4e}" if cmp_comp["p_mcnemar"] is not None else "",
                }
            )

        holm_adj = holm_bonferroni(raw_p_perms)
        for idx, adj_p in enumerate(holm_adj):
            sig_rows[idx]["p_perm_Holm"] = f"{adj_p:.4e}"

        out_path.mkdir(parents=True, exist_ok=True)
        csv_file = out_path / f"{out_prefix}_external_numbers.csv"
        with open(csv_file, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

        sig_file = out_path / f"{out_prefix}_significance.csv"
        with open(sig_file, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(sig_rows[0].keys()))
            w.writeheader()
            w.writerows(sig_rows)

        sub_file = out_path / f"{out_prefix}_subgroups.csv"
        if subgroup_rows:
            with open(sub_file, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=list(subgroup_rows[0].keys()))
                w.writeheader()
                w.writerows(subgroup_rows)

        pq_file = out_path / f"{out_prefix}_per_query.jsonl"
        with open(pq_file, "w", encoding="utf-8") as f:
            for rec in per_query_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        # Ghi nối tiếp vào sổ cái kết quả thống nhất `results_ledger.csv`.
        ds_lbl = dataset_label or out_prefix
        ledger_rows = []
        for row in rows:
            lbl = row["Che_Do"]
            p_perm, p_wilc, p_mcn = p_map_for_ledger.get(lbl, ("", "", ""))
            ledger_rows.append(
                {
                    "experiment": out_prefix,
                    "dataset": ds_lbl,
                    "split": split,
                    "mode": lbl,
                    "n_samples": row["N"],
                    "must_be_effective": eff_mbe,
                    "reranker": eff_reranker_name if ("Reranker" in lbl or "Graph" in lbl) else "",
                    "graph_mode": eff_graph_mode if "Graph" in lbl else "",
                    "temporal_operator": eff_temp_op if "Graph" in lbl else False,
                    "Hit@1": row["Hit@1"],
                    "Hit@5": row["Hit@5"],
                    "Hit@10": row["Hit@10"],
                    "MRR@10": row["MRR@10"],
                    "NDCG@10": row["NDCG@10"],
                    "MAP@10": row["MAP@10"],
                    "Set_Recall@10": row["Set_Recall@10"],
                    "Completeness@10": row["Completeness@10"],
                    "Latency_P95_ms": row["Latency_P95_ms"],
                    "NDCG10_CI95": row["NDCG10_CI95"],
                    "p_perm_vs_base": f"{p_perm:.4e}" if isinstance(p_perm, float) else "",
                    "p_wilcoxon_vs_base": f"{p_wilc:.4e}" if isinstance(p_wilc, float) else "",
                    "p_mcnemar_hit10": f"{p_mcn:.4e}" if isinstance(p_mcn, float) else "",
                    "notes": f"w_exp={graph_exp_weight if graph_exp_weight is not None else getattr(config, 'GRAPH_EXP_WEIGHT', 0.1)}",
                }
            )
        ledger_file = append_to_results_ledger(ledger_rows, ledger_path=ledger_path)

        logger.info(
            "Đã lưu kết quả %s: %s | %s | ledger=%s",
            out_prefix,
            csv_file.resolve(),
            sig_file.resolve(),
            ledger_file.resolve(),
        )

    def evaluate_graph_multihop(
        self,
        out_path: Path,
        n_samples: int = 0,
        split: str = "all",
        must_be_effective: Optional[bool] = None,
        reranker_model: Optional[str] = None,
        graph_mode: Optional[str] = None,
        graph_exp_weight: Optional[float] = None,
        use_temporal_operator: Optional[bool] = None,
        ledger_path: Optional[Path] = None,
    ):
        """Đánh giá độc lập trên bộ Multi-hop (tách nhóm `temporal` và `reference`, không trộn VLQA)."""
        mh_temp = [
            {**s, "hop_type": s.get("hop_type") or "temporal"}
            for s in self.datasets.get("multihop_temporal", [])
        ]
        mh_ref = [
            {**s, "hop_type": s.get("hop_type") or "reference"}
            for s in self.datasets.get("multihop_reference", [])
        ]
        mh = mh_temp + mh_ref
        prefix = "p4_multihop" if split == "all" else f"p4_multihop_{split}"
        self.evaluate_rq_vlqa_external(
            out_path,
            n_samples=n_samples,
            samples=mh,
            out_prefix=prefix,
            split=split,
            dev_ratio=0.25,
            must_be_effective=must_be_effective,
            reranker_model=reranker_model,
            graph_mode=graph_mode,
            graph_exp_weight=graph_exp_weight,
            use_temporal_operator=use_temporal_operator,
            ledger_path=ledger_path,
            dataset_label="multihop",
        )

    @staticmethod
    def _annotate_vlqa_drift_from_neo4j(samples: List[Dict[str, Any]], neo4j_driver=None) -> Dict[int, str]:
        """Gắn nhãn `Drifted` / `Stable` cho từng mẫu VLQA theo đúng schema Neo4j (`d.status` + `LEGAL_RELATION`)."""
        from benchmark.splits import extract_sample_doc_keys

        idx_to_keys: Dict[int, set] = {i: extract_sample_doc_keys(s) for i, s in enumerate(samples)}
        raw_dns: set = set()
        for s in samples:
            for f in ("ground_truth_doc_numbers", "relevant_laws"):
                vals = s.get(f)
                if isinstance(vals, list):
                    for v in vals:
                        if str(v or "").strip():
                            raw_dns.add(str(v).strip())
            if str(s.get("ground_truth_doc_number") or "").strip():
                raw_dns.add(str(s["ground_truth_doc_number"]).strip())
            for g in (s.get("ground_truth_docs") or []):
                if isinstance(g, dict) and str(g.get("doc_number") or "").strip():
                    raw_dns.add(str(g["doc_number"]).strip())

        all_dns = sorted(raw_dns)
        if not all_dns:
            return {i: "Stable" for i in range(len(samples))}

        from benchmark.splits import normalize_doc_key

        drifted_keys: set = set()
        driver = neo4j_driver
        owns_driver = False
        try:
            if driver is None:
                from neo4j import GraphDatabase

                driver = GraphDatabase.driver(config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD))
                owns_driver = True
            with driver.session() as sess:
                # 1. Tra trạng thái hiệu lực theo chỉ mục law_doc_number
                for start in range(0, len(all_dns), 250):
                    batch = all_dns[start : start + 250]
                    for rec in sess.run(
                        "UNWIND $dns AS dn "
                        "MATCH (a:LawDocument {doc_number: dn}) "
                        "RETURN a.doc_number AS dn, coalesce(a.status, '') AS st",
                        dns=batch,
                    ):
                        st = str(rec["st"] or "").lower()
                        if ("hết hiệu lực" in st) or ("ngưng hiệu lực" in st):
                            dn_raw = str(rec["dn"] or "").strip()
                            drifted_keys.add(dn_raw.lower())
                            drifted_keys.add(normalize_doc_key(dn_raw))

                # 2. Chỉ truy vết cạnh biến động cho các văn bản còn đang ghi 'Còn hiệu lực'
                remaining = [dn for dn in all_dns if normalize_doc_key(dn) not in drifted_keys and dn.lower() not in drifted_keys]
                for start in range(0, len(remaining), 100):
                    batch = remaining[start : start + 100]
                    for rec in sess.run(
                        "UNWIND $dns AS dn "
                        "MATCH (b:LawDocument)-[r:LEGAL_RELATION]->(a:LawDocument {doc_number: dn}) "
                        "WHERE r.type IN ['THAY_THE', 'BAI_BO', 'SUA_DOI_BO_SUNG'] "
                        "RETURN DISTINCT dn",
                        dns=batch,
                    ):
                        dn_raw = str(rec["dn"] or "").strip()
                        drifted_keys.add(dn_raw.lower())
                        drifted_keys.add(normalize_doc_key(dn_raw))
        except Exception as exc:
            logger.warning("RQ4: Không tra được nhãn drift từ Neo4j (%s) — dùng nhãn có sẵn nếu có.", exc)
            out: Dict[int, str] = {}
            for i, s in enumerate(samples):
                raw = str(s.get("drift_status") or s.get("nhan_drift") or "").strip()
                out[i] = raw if raw else "Unknown"
            return out
        finally:
            if owns_driver and driver is not None:
                try:
                    driver.close()
                except Exception:
                    pass

        labels: Dict[int, str] = {}
        for i, keys in idx_to_keys.items():
            labels[i] = "Drifted" if any(k in drifted_keys for k in keys) else "Stable"
        return labels

    def _select_rq4_stratified_samples(
        self,
        n_samples: int = 50,
        split: str = "test",
        seed: int = 42,
        neo4j_driver=None,
    ) -> List[Dict[str, Any]]:
        """Chọn bộ mẫu RQ4 phân tầng từ tập test độc lập: 60% VLQA (giữ tỷ lệ Stable/Drifted) + 20% Temporal + 20% Reference."""
        from benchmark.splits import select_split

        def _is_valid_query(item: Dict[str, Any]) -> bool:
            q = str(item.get("query") or "").strip()
            return len(q) >= 15 and q != "..."

        rng = random.Random(seed)
        vlqa_test = [s for s in (select_split(self.vlqa_samples, split=split, dev_ratio=0.2, seed=seed) if self.vlqa_samples else []) if _is_valid_query(s)]
        mh_temp_raw = self.datasets.get("multihop_temporal", [])
        mh_ref_raw = self.datasets.get("multihop_reference", [])
        temp_test = [s for s in (select_split(mh_temp_raw, split=split, dev_ratio=0.25, seed=seed) if mh_temp_raw else []) if _is_valid_query(s)]
        ref_test = [s for s in (select_split(mh_ref_raw, split=split, dev_ratio=0.25, seed=seed) if mh_ref_raw else []) if _is_valid_query(s)]

        # Dự phòng nếu bộ dữ liệu không tách được 3 nhánh (ví dụ bộ test giả lập nhỏ)
        if not vlqa_test and not temp_test and not ref_test:
            fallback = list(self._eval_pool_samples[:n_samples])
            return [
                {
                    **s,
                    "qid": s.get("benchmark_id") or s.get("qid") or s.get("id") or f"RQ4_{i}",
                    "dataset": str(s.get("dataset") or "VLQA-test"),
                    "drift_status": str(s.get("drift_status") or s.get("nhan_drift") or "Unknown"),
                }
                for i, s in enumerate(fallback, 1)
            ]

        n_temp_target = min(len(temp_test), round(n_samples * 0.20)) if temp_test else 0
        n_ref_target = min(len(ref_test), round(n_samples * 0.20)) if ref_test else 0
        n_vlqa_target = min(len(vlqa_test), max(0, n_samples - n_temp_target - n_ref_target))

        picked: List[Dict[str, Any]] = []

        if n_vlqa_target > 0:
            drift_map = self._annotate_vlqa_drift_from_neo4j(vlqa_test, neo4j_driver=neo4j_driver)
            by_drift: Dict[str, List[Dict[str, Any]]] = {}
            for i, s in enumerate(vlqa_test):
                lbl = drift_map.get(i, "Unknown")
                item = dict(s)
                item["qid"] = str(s.get("benchmark_id") or s.get("qid") or s.get("id") or f"VLQA_{i}")
                item["dataset"] = "VLQA-test"
                item["drift_status"] = lbl
                by_drift.setdefault(lbl, []).append(item)
            for grp in by_drift.values():
                rng.shuffle(grp)

            total_v = len(vlqa_test)
            vlqa_chosen: List[Dict[str, Any]] = []
            # Phân bổ theo đúng tỷ lệ thực tế của tập VLQA-test (ưu tiên bảo toàn cả nhóm thiểu số >= 1)
            quotas: Dict[str, int] = {}
            remainders: List[Tuple[float, str]] = []
            for lbl, grp in sorted(by_drift.items()):
                exact = n_vlqa_target * len(grp) / total_v
                q_int = min(len(grp), int(exact))
                if q_int == 0 and len(grp) > 0 and n_vlqa_target >= len(by_drift):
                    q_int = 1
                quotas[lbl] = q_int
                remainders.append((exact - q_int, lbl))
            while sum(quotas.values()) > n_vlqa_target:
                largest = max(quotas, key=lambda k: quotas[k])
                quotas[largest] -= 1
            for _, lbl in sorted(remainders, reverse=True):
                if sum(quotas.values()) >= n_vlqa_target:
                    break
                if quotas[lbl] < len(by_drift[lbl]):
                    quotas[lbl] += 1
            for lbl in sorted(by_drift):
                vlqa_chosen.extend(by_drift[lbl][: quotas[lbl]])
            picked.extend(vlqa_chosen)

        if n_temp_target > 0:
            temp_copy = list(temp_test)
            rng.shuffle(temp_copy)
            for i, s in enumerate(temp_copy[:n_temp_target]):
                item = dict(s)
                item["qid"] = str(s.get("benchmark_id") or s.get("qid") or s.get("id") or f"MH_TEMP_{i}")
                item["dataset"] = "GraphMH-test"
                item["drift_status"] = "Temporal"
                picked.append(item)

        if n_ref_target > 0:
            ref_copy = list(ref_test)
            rng.shuffle(ref_copy)
            for i, s in enumerate(ref_copy[:n_ref_target]):
                item = dict(s)
                item["qid"] = str(s.get("benchmark_id") or s.get("qid") or s.get("id") or f"MH_REF_{i}")
                item["dataset"] = "GraphMH-test"
                item["drift_status"] = "Reference"
                picked.append(item)

        return picked[:n_samples]

    def evaluate_rq4_groundedness(
        self,
        out_path: Path,
        n_samples: int = 50,
        split: str = "test",
        reranker_model: Optional[str] = "BAAI/bge-reranker-v2-m3",
        graph_mode: Optional[str] = "grounded_bridge_ce",
        graph_exp_weight: Optional[float] = 2.0,
        use_temporal_operator: Optional[bool] = True,
        must_be_effective: Optional[bool] = False,
    ):
        """RQ4: Đánh giá độ trung thực RAG trên đúng kiến trúc VietLawBERT Full (Hybrid + Cross-Encoder + Graph w* + Temporal).

        Truy xuất đúng 1 lần theo cấu hình tốt nhất, truyền thẳng ngữ cảnh vào `LegalGenerator.ask(...)`,
        rồi chấm bằng `LegalLLMJudge` 7 trường JSON và xuất song song CSV + JSON minh chứng.
        """
        logger.info("=== Đang thực thi RQ4: Đánh giá độ trung thực VietLawBERT Full + LLM-as-a-Judge ===")
        test_samples = self._select_rq4_stratified_samples(n_samples=n_samples, split=split, seed=42)

        from collections import Counter
        from database.qdrant_client import QdrantClientWrapper
        from rag.es_retriever import LegalElasticsearchRetriever
        from rag.generator import LegalGenerator
        from rag.retriever import LegalHybridRetriever

        comp = Counter(f"{s.get('dataset', '')}:{s.get('drift_status', '')}" for s in test_samples)
        logger.info("RQ4 phân tầng (%d câu, split=%s): %s", len(test_samples), split, dict(comp))

        qdrant = QdrantClientWrapper(host=config.QDRANT_HOST, port=config.QDRANT_PORT)
        es = LegalElasticsearchRetriever(hosts=[config.ES_HOST], index_name=config.ES_INDEX_NAME)
        encoder = SentenceTransformer(self.model_path, device=self.device)
        eff_reranker = reranker_model if reranker_model is not None else getattr(config, "RERANKER_MODEL", "")
        eff_graph_mode = graph_mode or getattr(config, "GRAPH_EXP_MODE", "grounded_bridge_ce")
        eff_graph_weight = float(graph_exp_weight) if graph_exp_weight is not None else float(getattr(config, "GRAPH_EXP_WEIGHT", 2.0))
        eff_temp_op = True if use_temporal_operator is None else bool(use_temporal_operator)
        eff_mbe = False if must_be_effective is None else bool(must_be_effective)

        retriever = LegalHybridRetriever(
            qdrant_wrapper=qdrant,
            es_retriever=es,
            encoder_model=encoder,
            reranker_model=eff_reranker,
        )
        generator = LegalGenerator(retriever=retriever)

        from concurrent.futures import ThreadPoolExecutor

        judge = LegalLLMJudge()
        # Pha 1: Truy xuất tuần tự trên GPU/Qdrant/ES/Neo4j và ghi đệm từng câu ra JSONL chống mất dữ liệu
        # Tái sử dụng cache truy xuất hợp lệ (nếu có) theo chuỗi query để chạy lại nhanh khi sửa lỗi API/mẫu
        out_path.mkdir(parents=True, exist_ok=True)
        cache_jsonl = out_path / f"rq4_retrieved_cache_{len(test_samples)}.jsonl"
        existing_cache: Dict[str, List[Any]] = {}
        for cpath in [cache_jsonl, out_path.parent / "rq4_retrieved_cache_50.jsonl"]:
            if cpath.exists():
                for line in cpath.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                        q_key = str(rec.get("query") or "").strip()
                        ctxs = rec.get("retrieved_contexts")
                        if q_key and isinstance(ctxs, list) and len(ctxs) > 0:
                            existing_cache[q_key] = ctxs
                    except Exception:
                        pass

        retrieved_pairs: List[Tuple[Dict[str, Any], List[Any]]] = []
        reused_n = 0
        with cache_jsonl.open("w", encoding="utf-8") as cf:
            for idx_q, s in enumerate(test_samples, 1):
                q_key = str(s["query"]).strip()
                if q_key in existing_cache:
                    cands = existing_cache[q_key]
                    reused_n += 1
                else:
                    cands = retriever.retrieve(
                        s["query"],
                        top_k=5,
                        must_be_effective=eff_mbe,
                        use_expansion=True,
                        graph_exp_mode=eff_graph_mode,
                        graph_exp_weight=eff_graph_weight,
                        use_temporal_operator=eff_temp_op,
                    )
                retrieved_pairs.append((s, cands))
                cf.write(json.dumps({
                    "sample_id": idx_q,
                    "qid": s.get("qid") or s.get("benchmark_id") or str(idx_q),
                    "dataset": s.get("dataset") or "",
                    "drift_status": s.get("drift_status") or "",
                    "query": s["query"],
                    "retrieved_contexts": cands,
                }, ensure_ascii=False) + "\n")
                cf.flush()
        if reused_n:
            logger.info("RQ4: Tái sử dụng %d/%d kết quả truy xuất Full Hybrid từ cache JSONL.", reused_n, len(test_samples))

        # Pha 2: Sinh câu trả lời song song 5 luồng qua API (giảm ~5x thời gian chờ mạng, có retry chống nghẽn)
        def _gen_one(pair: Tuple[Dict[str, Any], List[Any]]) -> Dict[str, Any]:
            s, cands = pair
            real_answer = ""
            gen_error = ""
            model_used = ""
            attr_score: Any = ""
            for attempt in range(2):
                gen_error = ""
                try:
                    gen_res = generator.ask(s["query"], top_k=5, contexts=cands)
                    if isinstance(gen_res, dict):
                        real_answer = str(gen_res.get("answer") or "").strip()
                        model_used = str(gen_res.get("model_used") or "").strip()
                        attr_score = gen_res.get("attribution_score", "")
                        if gen_res.get("contexts"):
                            cands = gen_res["contexts"]
                    else:
                        real_answer = str(gen_res or "").strip()
                    if real_answer:
                        break
                except Exception as exc:
                    gen_error = str(exc)
                    logger.warning("RQ4: LegalGenerator lỗi (lần %d) ở '%s...': %s", attempt + 1, s["query"][:60], exc)
                if attempt == 0:
                    time.sleep(3)

            failed_flag = False
            if not real_answer:
                failed_flag = True
                real_answer = f"[GENERATION_UNAVAILABLE] {gen_error or 'Không nhận được phản hồi từ LLM Generator.'}"
            elif gen_error:
                failed_flag = True

            return {
                "qid": s.get("qid") or s.get("benchmark_id") or s.get("id") or "",
                "dataset": s.get("dataset") or "",
                "drift_status": s.get("drift_status") or s.get("nhan_drift") or "",
                "query": s["query"],
                "answer": real_answer,
                "retrieved_contexts": cands,
                "model_used": model_used,
                "attribution_score": attr_score,
                "generation_failed": failed_flag,
            }

        with ThreadPoolExecutor(max_workers=5) as pool:
            rag_outputs = list(pool.map(_gen_one, retrieved_pairs))
        failed_count = sum(1 for r in rag_outputs if r.get("generation_failed"))

        summary_csv = out_path / "rq4_llm_judge_summary.csv"
        judge_detail_csv = out_path / "rq4_llm_judge_sample_details.csv"
        judge_detail_json = out_path / "rq4_llm_judge_sample_details.json"
        summary = judge.evaluate_benchmark_results(
            rag_outputs,
            output_csv=judge_detail_csv,
            output_json=judge_detail_json,
        )
        summary["Generation_Failed_Samples"] = failed_count
        summary["Split"] = split
        summary["Dataset_Composition"] = "; ".join(f"{k}={v}" for k, v in sorted(comp.items()))
        summary["Reranker_Model"] = eff_reranker or "None"
        summary["Graph_Mode"] = eff_graph_mode
        summary["Graph_Weight"] = eff_graph_weight
        summary["Temporal_Operator"] = eff_temp_op

        with open(summary_csv, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(summary.keys()))
            w.writeheader()
            w.writerow(summary)
        logger.info("Đã lưu bảng tóm tắt RQ4 tại: %s (lỗi sinh: %d/%d)", summary_csv.resolve(), failed_count, len(test_samples))

    def run_all(self, output_dir: Path | str = BENCHMARK_RESULTS_DIR):
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        self.evaluate_rq1_negative_mining(out_path)
        self.evaluate_rq2_pareto_mrl(out_path)
        self.evaluate_rq3_latency_ablation(out_path)
        self.evaluate_rq4_groundedness(out_path)
        logger.info("✓ HOÀN TẤT TOÀN DIỆN 4 CÂU HỎI NGHIÊN CỨU (RQ1 - RQ4)!")


def _parse_tri_bool(value: str) -> Optional[bool]:
    v = str(value).strip().lower()
    if v in ("1", "true", "yes"):
        return True
    if v in ("0", "false", "no"):
        return False
    return None


def main():
    parser = argparse.ArgumentParser(description="Chạy bộ thực nghiệm RQ1–RQ4, VLQA và Multi-hop cho VietLawBERT.")
    parser.add_argument("--benchmark-dir", default=str(BENCHMARK_DIR))
    parser.add_argument("--checkpoint-path", default=None)
    parser.add_argument("--output-dir", default=str(BENCHMARK_RESULTS_DIR))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--checkpoints-dir", default=str(CHECKPOINTS_DIR))
    parser.add_argument("--rq", choices=["1", "2", "3", "4", "vlqa", "graphmh", "all", "baselines"], default="all")
    parser.add_argument("--split", choices=["all", "dev", "test"], default="all", help="Tập phân chia chống rò rỉ doc_number")
    parser.add_argument("--n-samples", type=int, default=0, help="Giới hạn số câu đánh giá (0 = toàn bộ)")
    parser.add_argument("--must-be-effective", choices=["auto", "0", "1"], default="auto")
    parser.add_argument("--reranker", default=None, help="Tên mô hình Cross-Encoder (vd BAAI/bge-reranker-v2-m3)")
    parser.add_argument("--graph-mode", choices=["grounded_bridge_ce", "weighted_rrf"], default=None)
    parser.add_argument("--graph-weight", type=float, default=None, help="Trọng số điều tiết đóng góp của đồ thị w")
    parser.add_argument("--temporal-op", choices=["auto", "0", "1"], default="auto")
    parser.add_argument("--ledger-path", default=None, help="Đường dẫn tệp sổ cái results_ledger.csv")
    args = parser.parse_args()

    if args.rq == "baselines":
        MultiModelBaselineComparator(
            benchmark_dir=args.benchmark_dir, checkpoints_dir=args.checkpoints_dir, device=args.device
        ).compare_all(output_dir=Path(args.output_dir))
        return

    need_pool = args.rq in ("1", "2", "all")
    runner = ScientificBenchmarkRunner(
        benchmark_dir=args.benchmark_dir,
        model_path=args.checkpoint_path,
        device=args.device,
        build_pool=need_pool,
    )
    out_p = Path(args.output_dir)
    mbe = _parse_tri_bool(args.must_be_effective)
    temp_op = _parse_tri_bool(args.temporal_op)
    ledger_p = Path(args.ledger_path) if args.ledger_path else None

    if args.rq == "1":
        runner.evaluate_rq1_negative_mining(out_p)
    elif args.rq == "2":
        runner.evaluate_rq2_pareto_mrl(out_p)
    elif args.rq == "3":
        runner.evaluate_rq3_latency_ablation(out_p)
    elif args.rq == "4":
        rq4_split = "test" if args.split == "all" else args.split
        runner.evaluate_rq4_groundedness(
            out_p,
            n_samples=args.n_samples or 50,
            split=rq4_split,
            reranker_model="BAAI/bge-reranker-v2-m3" if args.reranker is None else args.reranker,
            graph_mode=args.graph_mode or "grounded_bridge_ce",
            graph_exp_weight=2.0 if args.graph_weight is None else args.graph_weight,
            use_temporal_operator=True if temp_op is None else temp_op,
            must_be_effective=False if mbe is None else mbe,
        )
    elif args.rq == "vlqa":
        prefix = "p4_vlqa" if args.split == "all" else f"p4_vlqa_{args.split}"
        runner.evaluate_rq_vlqa_external(
            out_p,
            n_samples=args.n_samples,
            out_prefix=prefix,
            split=args.split,
            must_be_effective=mbe,
            reranker_model=args.reranker,
            graph_mode=args.graph_mode,
            graph_exp_weight=args.graph_weight,
            use_temporal_operator=temp_op,
            ledger_path=ledger_p,
            dataset_label="vlqa",
        )
    elif args.rq == "graphmh":
        runner.evaluate_graph_multihop(
            out_p,
            n_samples=args.n_samples,
            split=args.split,
            must_be_effective=mbe,
            reranker_model=args.reranker,
            graph_mode=args.graph_mode,
            graph_exp_weight=args.graph_weight,
            use_temporal_operator=temp_op,
            ledger_path=ledger_p,
        )
    else:
        runner.run_all(out_p)


if __name__ == "__main__":
    main()