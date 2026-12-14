#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phân tích hình học không gian biểu diễn VietLawBERT-MRL (Silhouette Score đa lát cắt + t-SNE).

Phục vụ trực tiếp 2 yêu cầu bổ trợ trong nhận xét GVHD:
1. RQ2 (Hierarchy-Aware MRL): Tính Cosine Silhouette Score theo cụm Chương (`hierarchy_label`)
   trên toàn bộ 6 lát cắt tiền tố `d ∈ {64, 128, 256, 512, 768, 1024}` VÀ phân không gian
   `SupCon off256 ([256:320])`, so sánh giữa:
   - `VietLawBERT-MRL (HIN-RWR + SupCon off256)` (`outputs/checkpoints/BAAI_bge-m3`)
   - `VietLawBERT-FlatMRL (không SupCon)`        (`outputs/checkpoints/bge-m3_rq2_flatmrl`)
   - `VietLawBERT-MRL (BM25 Hard Negatives)`     (`outputs/checkpoints/bge-m3_rq1_bm25`)
2. RQ1 (Hình 4.2 t-SNE): Trích tọa độ t-SNE 2D của các điều luật phân biệt theo cụm Chương
   để trực quan hóa độ tách biệt cụm giữa `BM25 Hard Negatives` và `HIN-RWR Guided`.

Chạy cục bộ bằng môi trường venv (CPU hoặc CUDA):
    PYTHONPATH=src /mnt/data/projects/venv/bin/python3 -m benchmark.representation_geometry
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from transformers import AutoModel, AutoTokenizer


ROOT = Path(__file__).resolve().parents[2]
TRIPLETS_PATH = ROOT / "outputs" / "artifacts" / "triplets" / "hin_triplets.parquet"
CKPT_DIR = ROOT / "outputs" / "checkpoints"
OUT_DIR = ROOT / "outputs" / "benchmark" / "results"

MODELS: List[Tuple[str, Path]] = [
    ("VietLawBERT-MRL (HIN-RWR + SupCon)", CKPT_DIR / "BAAI_bge-m3"),
    ("VietLawBERT-FlatMRL (no SupCon)", CKPT_DIR / "bge-m3_rq2_flatmrl"),
    ("VietLawBERT-MRL (BM25-neg)", CKPT_DIR / "bge-m3_rq1_bm25"),
]

SLICES: List[Tuple[str, int, int]] = [
    ("64", 0, 64),
    ("128", 0, 128),
    ("256", 0, 256),
    ("512", 0, 512),
    ("768", 0, 768),
    ("1024", 0, 1024),
    ("off256[256:320]", 256, 320),
]


def load_unique_cluster_articles(n_clusters: int = 8, max_per_cluster: int = 30) -> Tuple[List[str], List[str], List[str]]:
    """Lấy tập điều luật duy nhất (không trùng anchor_id) từ các cụm Chương sạch có nhiều mẫu nhất."""
    df = pd.read_parquet(TRIPLETS_PATH, columns=["anchor_id", "anchor", "hierarchy_label"])
    bad = {"CHUNG", "CAN_CU", "", "NONE", "NAN"}
    df["hierarchy_label"] = df["hierarchy_label"].fillna("").astype(str).str.strip()
    df = df[~df["hierarchy_label"].str.upper().isin(bad)].copy()
    df = df.drop_duplicates(subset=["anchor_id"]).reset_index(drop=True)

    counts = df["hierarchy_label"].value_counts()
    top_labels = [lbl for lbl, cnt in counts.items() if cnt >= 15][:n_clusters]

    texts: List[str] = []
    labels: List[str] = []
    ids: List[str] = []
    for lbl in top_labels:
        sub = df[df["hierarchy_label"] == lbl].sort_values("anchor_id").head(max_per_cluster)
        for _, r in sub.iterrows():
            texts.append(str(r["anchor"])[:800])
            labels.append(lbl)
            ids.append(str(r["anchor_id"]))

    return texts, labels, ids


def _safe_device() -> str:
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(0)
        if major >= 7:
            return "cuda"
    return "cpu"


@torch.no_grad()
def encode_texts(ckpt_path: Path, texts: List[str], batch_size: int = 16, max_length: int = 256) -> np.ndarray:
    """Mã hóa văn bản đúng cơ chế pooling lưu trong `model_meta.json` (CLS cho họ BGE)."""
    device = _safe_device()
    meta_file = ckpt_path / "model_meta.json"
    use_cls = True
    if meta_file.exists():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        use_cls = str(meta.get("pooling_mode", "cls")).lower() == "cls"

    tok = AutoTokenizer.from_pretrained(str(ckpt_path))
    model = AutoModel.from_pretrained(str(ckpt_path)).to(device)
    model.eval()

    all_embs: List[np.ndarray] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tok(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
        out = model(**enc)
        hidden = out.last_hidden_state
        if use_cls:
            emb = hidden[:, 0]
        else:
            mask = enc["attention_mask"].unsqueeze(-1).float()
            emb = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        all_embs.append(emb.detach().cpu().float().numpy())

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.vstack(all_embs)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    texts, labels, ids = load_unique_cluster_articles(n_clusters=8, max_per_cluster=30)
    uniq_labels = sorted(set(labels))
    label_to_int = {lbl: idx for idx, lbl in enumerate(uniq_labels)}
    y = np.array([label_to_int[lbl] for lbl in labels], dtype=np.int32)
    print(f"Đã nạp {len(texts)} điều luật duy nhất thuộc {len(uniq_labels)} cụm Chương sạch.", flush=True)

    sil_rows: List[Dict[str, object]] = []
    tsne_payload: Dict[str, object] = {
        "n_samples": len(texts),
        "clusters": uniq_labels,
        "labels": labels,
        "ids": ids,
        "models": {},
    }

    for model_name, ckpt_path in MODELS:
        if not ckpt_path.exists():
            print(f"[SKIP] Thiếu checkpoint: {ckpt_path}", flush=True)
            continue
        print(f">>> Đang mã hóa {model_name} ({ckpt_path.name})...", flush=True)
        embs = encode_texts(ckpt_path, texts)
        for slice_name, start, end in SLICES:
            if end > embs.shape[1]:
                continue
            sub = embs[:, start:end]
            norms = np.linalg.norm(sub, axis=1, keepdims=True) + 1e-12
            sub_norm = sub / norms
            sil = float(silhouette_score(sub_norm, y, metric="cosine"))
            sil_rows.append(
                {
                    "Model": model_name,
                    "Slice": slice_name,
                    "Dim": end - start,
                    "N_Samples": len(texts),
                    "N_Clusters": len(uniq_labels),
                    "Cosine_Silhouette": round(sil, 4),
                }
            )
            print(f"    Slice={slice_name:16s} | Cosine Silhouette = {sil:.4f}", flush=True)

        # Tính t-SNE 2D trên lát triển khai d=256 và khối SupCon [256:320]
        coords = {}
        for tag, s, e in [("d256", 0, 256), ("off256", 256, 320)]:
            sub = embs[:, s:e]
            sub = sub / (np.linalg.norm(sub, axis=1, keepdims=True) + 1e-12)
            perp = min(30, max(5, len(texts) // 10))
            xy = TSNE(n_components=2, perplexity=perp, metric="cosine", init="pca", random_state=42).fit_transform(sub)
            coords[tag] = [[round(float(px), 4), round(float(py), 4)] for px, py in xy]
        tsne_payload["models"][model_name] = coords

    csv_path = OUT_DIR / "rq2_silhouette_multi_slice.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["Model", "Slice", "Dim", "N_Samples", "N_Clusters", "Cosine_Silhouette"])
        w.writeheader()
        w.writerows(sil_rows)

    json_path = OUT_DIR / "rq1_tsne_embeddings.json"
    json_path.write_text(json.dumps(tsne_payload, ensure_ascii=False), encoding="utf-8")
    print(f"HOÀN TẤT! Đã xuất:\n - {csv_path}\n - {json_path}", flush=True)


if __name__ == "__main__":
    main()
