"""
Phép thử chặn cửa Stage-2 Reranker theo Phương án A (so sánh công bằng trên cùng tập Top-50).

Mục tiêu khoa học (bám góp ý thầy hướng dẫn):
- Đóng băng tập ứng viên Tầng 1 Top-50 từ Hybrid (bge-m3 256d + BM25, chưa mở rộng đồ thị)
  với mặc định `must_be_effective=False` để không đánh rơi mỏ neo lịch sử.
- So sánh trực tiếp trên cùng tập Top-50 các cấu hình:
  `baseline` (Hybrid RRF gốc) | `off256` (BGE-M3 fine-tuned 256d) | `off1024` (BGE-M3 fine-tuned 1024d)
  | `zs1024` (BGE-M3 zero-shot 1024d) | `ce` (Cross-Encoder bge-reranker-v2-m3).
- Tách riêng hoàn toàn hai tập `vlqa` và `multihop` trên phân chia khóa văn bản (`dev`/`test`/`all`),
  tuyệt đối không lấy lát cắt tuần tự đầu tệp gây thiên vị phân phối.
- Điều kiện qua cổng (`GATE_PASS`): cả `NDCG@10` lẫn `Hit@5(A)` của văn bản mỏ neo đầu tiên
  đều tăng so với `baseline`, kèm kiểm định `Paired Permutation` (NDCG@10) và `McNemar` (Hit@5A).
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np

from benchmark.evaluate_rrf import evaluate_query, load_benchmark
from benchmark.splits import select_split
from benchmark.stats_utils import (
    append_to_results_ledger,
    bootstrap_ci,
    mcnemar_exact_test,
    paired_permutation_test,
)
from configs.config import config
from configs.paths import BENCHMARK_DIR, MODELS_DIR


def hybrid_top(retriever: Any, query: str, pool: int, must_be_effective: bool = False) -> List[Dict[str, Any]]:
    """Tạo tập ứng viên Tầng 1 cố định (Top-pool) từ Dense 256d + BM25 qua RRF."""
    dense_hits = retriever._search_dense(query, top_k=pool, must_be_effective=must_be_effective)
    sparse_hits = retriever._search_sparse_es(query, top_k=pool, must_be_effective=must_be_effective)
    return retriever._rrf_fusion(dense_hits, sparse_hits, k=getattr(config, "RRF_K", 60), top_k=pool)


def _cos_order(q: np.ndarray, doc_mat: np.ndarray) -> np.ndarray:
    """Trả về thứ tự chỉ số giảm dần theo độ tương đồng cosine chuẩn hóa L2."""
    qn = q / (np.linalg.norm(q) + 1e-9)
    dn = doc_mat / (np.linalg.norm(doc_mat, axis=1, keepdims=True) + 1e-9)
    return np.argsort(-(dn @ qn))


def bi_rerank(model: Any, query: str, cands: List[Dict[str, Any]], dim: int | None = None) -> List[Dict[str, Any]]:
    """Tái xếp hạng tập ứng viên bằng Bi-Encoder ở lát cắt chiều `dim` (hoặc toàn phần)."""
    if not cands:
        return []
    texts = [str(c.get("content") or c.get("text") or "") for c in cands]
    q = np.asarray(model.encode([query], normalize_embeddings=False, show_progress_bar=False)[0], dtype=np.float32)
    doc_mat = np.asarray(
        model.encode(texts, normalize_embeddings=False, batch_size=32, show_progress_bar=False),
        dtype=np.float32,
    )
    if dim:
        q, doc_mat = q[:dim], doc_mat[:, :dim]
    return [cands[int(i)] for i in _cos_order(q, doc_mat)]


def ce_rerank(ce: Any, query: str, cands: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Tái xếp hạng tập ứng viên bằng Cross-Encoder."""
    if not cands:
        return []
    pairs = [[query, str(c.get("content") or c.get("text") or "")] for c in cands]
    try:
        scores = ce.predict(pairs, batch_size=8, show_progress_bar=False)
    except TypeError:
        scores = ce.predict(pairs)
    return [cands[int(i)] for i in np.argsort(-np.asarray(scores, dtype=np.float32))]


def compute_sample_metrics(ranked: List[Dict[str, Any]], sample: Dict[str, Any]) -> Dict[str, float]:
    """Đo trọn bộ chỉ số cấp văn bản trên một truy vấn, gồm cả Hit@5 của mỏ neo A."""
    m_full = evaluate_query(ranked, sample, [1, 5, 10], match_level="document")
    gt = sample.get("ground_truth_docs", [])
    sample_anchor = {**sample, "ground_truth_docs": gt[:1]}
    hit5_a = evaluate_query(ranked, sample_anchor, [5], match_level="document")["Hit@5"] if gt else 0.0
    return {
        "Hit@1": float(m_full.get("Hit@1", 0.0)),
        "Hit@5": float(m_full.get("Hit@5", 0.0)),
        "Hit@10": float(m_full.get("Hit@10", 0.0)),
        "MRR@10": float(m_full.get("MRR@10", 0.0)),
        "NDCG@10": float(m_full.get("NDCG@10", 0.0)),
        "MAP@10": float(m_full.get("MAP@10", 0.0)),
        "Set_Recall@10": float(m_full.get("Set_Recall@10", 0.0)),
        "Completeness@10": float(m_full.get("Completeness@10", 0.0)),
        "Hit@5(A)": float(hit5_a),
    }


def _resolve_device(req: str) -> str:
    """Tự động hạ về CPU/MPS an toàn nếu máy clone không có GPU CUDA."""
    if req != "auto":
        return req
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def main() -> None:
    ap = argparse.ArgumentParser(description="Chạy phép thử chặn cửa Stage-2 Reranker (Phương án A).")
    ap.add_argument("--benchmark-dir", default=str(BENCHMARK_DIR))
    ap.add_argument("--output-dir", default=str(BENCHMARK_DIR / "results_rerankgate"))
    ap.add_argument("--pool", type=int, default=50)
    ap.add_argument("--split", choices=["dev", "test", "all"], default="dev", help="Nên chọn dev để tinh chỉnh và test để báo cáo")
    ap.add_argument("--n", type=int, default=0, help="Giới hạn số câu mỗi bộ (0 = toàn bộ split)")
    ap.add_argument("--must-be-effective", choices=["0", "1"], default="0")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--ft", default=str(MODELS_DIR / "bge-m3_ft_st"))
    ap.add_argument("--zs", default="BAAI/bge-m3")
    ap.add_argument("--ce", default="BAAI/bge-reranker-v2-m3")
    ap.add_argument("--ledger-path", default=None)
    args = ap.parse_args()

    from database.qdrant_client import QdrantClientWrapper
    from rag.es_retriever import LegalElasticsearchRetriever
    from rag.retriever import LegalHybridRetriever
    from sentence_transformers import CrossEncoder, SentenceTransformer

    device = _resolve_device(args.device)
    must_eff = args.must_be_effective == "1"

    ds = load_benchmark(args.benchmark_dir)
    mh_all = (
        [{**s, "hop_type": s.get("hop_type") or "temporal"} for s in ds.get("multihop_temporal", [])]
        + [{**s, "hop_type": s.get("hop_type") or "reference"} for s in ds.get("multihop_reference", [])]
    )
    vlqa_all = ds.get("vietlawbench_vlqa", [])

    mh_sel = select_split(mh_all, split=args.split, dev_ratio=0.25, seed=42)
    vlqa_sel = select_split(vlqa_all, split=args.split, dev_ratio=0.20, seed=42)
    if args.n > 0:
        mh_sel = mh_sel[: args.n]
        vlqa_sel = vlqa_sel[: args.n]

    groups = {"multihop": mh_sel, "vlqa": vlqa_sel}

    qdrant = QdrantClientWrapper(host=config.QDRANT_HOST, port=config.QDRANT_PORT)
    es = LegalElasticsearchRetriever(hosts=[config.ES_HOST], index_name=config.ES_INDEX_NAME)
    enc_zs = SentenceTransformer(args.zs, device=device)
    retriever = LegalHybridRetriever(
        qdrant_wrapper=qdrant,
        es_retriever=es,
        encoder_model=enc_zs,
        reranker_model="",
    )

    rerankers: Dict[str, Callable[[str, List[Dict[str, Any]]], List[Dict[str, Any]]]] = {
        "baseline": lambda q, c: c,
        "zs1024": lambda q, c: bi_rerank(enc_zs, q, c, dim=None),
    }

    # Nạp mô hình fine-tuned nếu thư mục checkpoint có mặt trên máy (tránh crash khi clone máy mới).
    ft_path = Path(args.ft)
    if ft_path.exists():
        meta_path = ft_path / "model_meta.json"
        if meta_path.exists() and not (ft_path / "modules.json").exists():
            import json
            from sentence_transformers import models as st_models

            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            pool_mode = str(meta.get("pooling_mode") or "cls").lower()
            word_emb = st_models.Transformer(str(ft_path), max_seq_length=512)
            emb_dim = (
                word_emb.get_embedding_dimension()
                if hasattr(word_emb, "get_embedding_dimension")
                else word_emb.get_word_embedding_dimension()
            )
            pooling = st_models.Pooling(
                emb_dim,
                pooling_mode_cls_token=(pool_mode == "cls"),
                pooling_mode_mean_tokens=(pool_mode != "cls"),
            )
            enc_ft = SentenceTransformer(modules=[word_emb, pooling], device=device)
        else:
            enc_ft = SentenceTransformer(str(ft_path), device=device)
        rerankers["off256"] = lambda q, c: bi_rerank(enc_ft, q, c, dim=256)
        rerankers["off1024"] = lambda q, c: bi_rerank(enc_ft, q, c, dim=None)
    else:
        print(f"[CẢNH BÁO] Không tìm thấy checkpoint fine-tuned tại {ft_path}; bỏ qua off256/off1024.", flush=True)

    import torch

    ce_kwargs: Dict[str, Any] = {"device": device, "max_length": 1024}
    if device == "cuda" and torch.cuda.is_available():
        ce_kwargs["model_kwargs"] = {"dtype": torch.bfloat16}
    ce = CrossEncoder(args.ce, **ce_kwargs)
    rerankers["ce"] = lambda q, c: ce_rerank(ce, q, c)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ledger_p = Path(args.ledger_path) if args.ledger_path else None

    for gname, gsamples in groups.items():
        if not gsamples:
            continue
        pools: List[Tuple[Dict[str, Any], List[Dict[str, Any]]]] = [
            (s, hybrid_top(retriever, s["query"], args.pool, must_be_effective=must_eff))
            for s in gsamples
        ]

        rows: List[Dict[str, Any]] = []
        ledger_rows: List[Dict[str, Any]] = []
        base_summary: Dict[str, Any] = {}
        base_ndcg_vec: List[float] = []
        base_hit5a_vec: List[float] = []

        for rname, fn in rerankers.items():
            per_metric: Dict[str, List[float]] = {
                k: []
                for k in (
                    "Hit@1",
                    "Hit@5",
                    "Hit@10",
                    "MRR@10",
                    "NDCG@10",
                    "MAP@10",
                    "Set_Recall@10",
                    "Completeness@10",
                    "Hit@5(A)",
                )
            }
            lats: List[float] = []
            for s, cands in pools:
                t0 = time.perf_counter()
                ranked = fn(s["query"], list(cands))
                lats.append((time.perf_counter() - t0) * 1000.0)
                m = compute_sample_metrics(ranked, s)
                for mk, mv in m.items():
                    per_metric[mk].append(mv)

            _, nd_lo, nd_hi = bootstrap_ci(per_metric["NDCG@10"], seed=42)
            p95 = float(np.percentile(lats, 95)) if lats else 0.0
            row: Dict[str, Any] = {
                "config": rname,
                "split": args.split,
                "n": len(pools),
                "NDCG@10": round(float(np.mean(per_metric["NDCG@10"])), 4),
                "MRR@10": round(float(np.mean(per_metric["MRR@10"])), 4),
                "Hit@10": round(float(np.mean(per_metric["Hit@10"])), 4),
                "Hit@5(A)": round(float(np.mean(per_metric["Hit@5(A)"])), 4),
                "Set_Recall@10": round(float(np.mean(per_metric["Set_Recall@10"])), 4),
                "Completeness@10": round(float(np.mean(per_metric["Completeness@10"])), 4),
                "CI95_NDCG10": f"[{nd_lo:.4f}, {nd_hi:.4f}]",
                "Latency_P95_ms": round(p95, 2),
            }

            p_perm_val = ""
            p_mcn_val = ""
            if rname == "baseline":
                base_summary = row
                base_ndcg_vec = list(per_metric["NDCG@10"])
                base_hit5a_vec = list(per_metric["Hit@5(A)"])
            else:
                row["dNDCG"] = round(row["NDCG@10"] - base_summary["NDCG@10"], 4)
                row["dHit5A"] = round(row["Hit@5(A)"] - base_summary["Hit@5(A)"], 4)
                p_perm = paired_permutation_test(per_metric["NDCG@10"], base_ndcg_vec, seed=42)
                p_mcn = mcnemar_exact_test(per_metric["Hit@5(A)"], base_hit5a_vec)
                p_perm_val = f"{p_perm:.4e}"
                p_mcn_val = f"{p_mcn:.4e}"
                row["p_perm_NDCG10"] = p_perm_val
                row["p_mcnemar_Hit5A"] = p_mcn_val
                row["GATE_PASS"] = bool(row["dNDCG"] > 0 and row["dHit5A"] > 0)

            rows.append(row)
            ledger_rows.append(
                {
                    "experiment": "rerank_gate",
                    "dataset": gname,
                    "split": args.split,
                    "mode": f"stage2_{rname}",
                    "n_samples": len(pools),
                    "must_be_effective": must_eff,
                    "reranker": args.ce if rname == "ce" else rname,
                    "graph_mode": "",
                    "temporal_operator": False,
                    "Hit@1": round(float(np.mean(per_metric["Hit@1"])), 4),
                    "Hit@5": round(float(np.mean(per_metric["Hit@5"])), 4),
                    "Hit@10": row["Hit@10"],
                    "MRR@10": row["MRR@10"],
                    "NDCG@10": row["NDCG@10"],
                    "MAP@10": round(float(np.mean(per_metric["MAP@10"])), 4),
                    "Set_Recall@10": row["Set_Recall@10"],
                    "Completeness@10": row["Completeness@10"],
                    "Latency_P95_ms": row["Latency_P95_ms"],
                    "NDCG10_CI95": row["CI95_NDCG10"],
                    "p_perm_vs_base": p_perm_val,
                    "p_wilcoxon_vs_base": "",
                    "p_mcnemar_hit10": p_mcn_val,
                    "notes": f"pool={args.pool}|Hit5A={row['Hit@5(A)']}|gate={row.get('GATE_PASS', '')}",
                }
            )
            print(f"[{gname}:{args.split}] {row}", flush=True)

        keys = [
            "config",
            "split",
            "n",
            "NDCG@10",
            "MRR@10",
            "Hit@10",
            "Hit@5(A)",
            "Set_Recall@10",
            "Completeness@10",
            "CI95_NDCG10",
            "Latency_P95_ms",
            "dNDCG",
            "dHit5A",
            "p_perm_NDCG10",
            "p_mcnemar_Hit5A",
            "GATE_PASS",
        ]
        out_csv = out / f"rerankgate_{gname}_{args.split}.csv"
        with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            for r in rows:
                writer.writerow({k: r.get(k, "") for k in keys})

        append_to_results_ledger(ledger_rows, ledger_path=ledger_p)
        print(f">>> Đã lưu {out_csv}", flush=True)


if __name__ == "__main__":
    main()
