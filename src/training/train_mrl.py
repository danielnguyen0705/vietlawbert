"""
Động cơ huấn luyện VietLawBERT-MRL với hàm mất mát Hierarchy-Aware Matryoshka InfoNCE.

Vai trò trong kiến trúc:
- Hỗ trợ đa kiến trúc Encoder (BGE-M3, PhoBERT, XLM-R...) và Seq2Seq Encoder (ViT5),
  kết hợp chuẩn xác Mixed Precision (`bf16` trực tiếp hoặc `fp16` dùng `GradScaler` trên
  master weights `fp32`), `DataLoader` tương thích Windows/macOS (`functools.partial`) và
  ngưỡng dừng cứng `--max-steps`.
- Chọn lọc nhãn phân cấp sạch (loại bỏ `CHUNG`, `CAN_CU`, `NaN`) và lưu checkpoint tối ưu
  theo `Val MRR@10` tại lát cắt triển khai d=256.
"""

from __future__ import annotations

import os
import sys
import gc
import json
import math
import argparse
import logging
from configs.logging_config import get_subsystem_logger
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    get_cosine_schedule_with_warmup
)

from configs.config import config
from configs.paths import MODELS_DIR, ARTIFACTS_DIR
from eval_utils import mrr_at_k

logging.basicConfig(level=logging.INFO, format="%(asctime)s | [%(levelname)s] | %(name)s - %(message)s")
logger = get_subsystem_logger("training", "train_mrl")


class HierarchyAwareMatryoshkaLoss(nn.Module):
    def __init__(
        self,
        matryoshka_dims: List[int],
        temperature: float = 0.05,
        hierarchy_weight: float = 0.15,
        supcon_offset: int = 256,
    ):
        super().__init__()
        self.matryoshka_dims = sorted(matryoshka_dims)
        self.tau = temperature
        self.gamma = hierarchy_weight
        # SupCon phân cấp đặt ở KHỐI [offset:offset+64] (chiều cao), KHÔNG phải [:64],
        # để không nhiễm các lát truy xuất ≤256 (lát deploy) — vốn là tiền tố chứa [:64].
        self.supcon_offset = supcon_offset

        raw_weights = [1.0 / math.log2(float(d) + 2.0) for d in self.matryoshka_dims]
        total_w = sum(raw_weights)
        self.weights = [w / total_w for w in raw_weights]
        logger.info("Cấu hình Matryoshka dims: %s | Trọng số: %s", self.matryoshka_dims, [round(w, 4) for w in self.weights])

    def forward(
        self,
        anchor_rep: torch.Tensor,
        pos_rep: torch.Tensor,
        neg_rep: torch.Tensor,
        hierarchy_labels: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B = anchor_rep.size(0)
        labels = torch.arange(B, device=anchor_rep.device)
        candidates = torch.cat([pos_rep, neg_rep], dim=0)
        total_loss = 0.0

        for dim, weight in zip(self.matryoshka_dims, self.weights):
            if dim > anchor_rep.size(-1):
                continue
            sub_anchor = F.normalize(anchor_rep[:, :dim], p=2, dim=-1)
            sub_candidates = F.normalize(candidates[:, :dim], p=2, dim=-1)
            logits = torch.matmul(sub_anchor, sub_candidates.T) / self.tau
            total_loss = total_loss + weight * F.cross_entropy(logits, labels)

        # Tính Supervised Contrastive Loss chỉ khi có nhãn phân cấp hợp lệ (> -1)
        off = self.supcon_offset
        if hierarchy_labels is not None and self.gamma > 0 and anchor_rep.size(-1) >= off + 64:
            valid_mask = hierarchy_labels >= 0
            if valid_mask.sum() > 1:
                sub_macro = F.normalize(anchor_rep[valid_mask, off:off + 64], p=2, dim=-1)
                valid_lbls = hierarchy_labels[valid_mask]
                sim_macro = torch.matmul(sub_macro, sub_macro.T) / self.tau

                label_mask = torch.eq(valid_lbls.unsqueeze(1), valid_lbls.unsqueeze(0)).float()
                diag_mask = torch.eye(sub_macro.size(0), device=anchor_rep.device)
                pos_mask = label_mask * (1.0 - diag_mask)

                max_sim, _ = torch.max(sim_macro, dim=1, keepdim=True)
                exp_sim = torch.exp(sim_macro - max_sim.detach()) * (1.0 - diag_mask)
                denom = exp_sim.sum(dim=1, keepdim=True) + 1e-9
                log_prob = (sim_macro - max_sim.detach()) - torch.log(denom)

                num_pos = pos_mask.sum(dim=1)
                valid_pos = num_pos > 0
                if valid_pos.any():
                    sup_con = -(pos_mask * log_prob).sum(dim=1)[valid_pos] / num_pos[valid_pos]
                    total_loss = total_loss + self.gamma * sup_con.mean()

        return total_loss


class VietLawBERTMRL(nn.Module):
    def __init__(
        self,
        base_model_name: str,
        freeze_bottom_layers: int = 0,
        enable_checkpointing: bool = True,
        precision: str = "bf16",
        is_cuda: bool = False,
    ):
        super().__init__()
        model_kwargs = {}
        if is_cuda and precision == "bf16" and torch.cuda.is_bf16_supported():
            # Chỉ nạp thẳng bf16; với fp16 giữ master weights ở fp32 kết hợp autocast + GradScaler để tránh underflow/NaN.
            model_kwargs["torch_dtype"] = torch.bfloat16

        self.model_config = AutoConfig.from_pretrained(base_model_name, trust_remote_code=True)
        self.is_seq2seq = getattr(self.model_config, "is_encoder_decoder", False)

        if self.is_seq2seq:
            try:
                full_model = AutoModelForSeq2SeqLM.from_pretrained(base_model_name, config=self.model_config, attn_implementation="sdpa", **model_kwargs)
            except Exception:
                full_model = AutoModelForSeq2SeqLM.from_pretrained(base_model_name, config=self.model_config, **model_kwargs)
            self.encoder = full_model.get_encoder()
            self.hidden_size = getattr(self.encoder.config, "d_model", getattr(self.encoder.config, "hidden_size", 768))
        else:
            try:
                self.encoder = AutoModel.from_pretrained(base_model_name, config=self.model_config, attn_implementation="sdpa", **model_kwargs)
            except Exception:
                self.encoder = AutoModel.from_pretrained(base_model_name, config=self.model_config, **model_kwargs)
            self.hidden_size = getattr(self.encoder.config, "hidden_size", 768)

        # BGE-M3 dùng CLS pooling khi tiền huấn luyện; giữ đồng nhất để không phá không gian vector gốc.
        self.use_cls_pooling = ("bge" in str(base_model_name).lower()) and (not self.is_seq2seq)

        if enable_checkpointing and hasattr(self.encoder, "gradient_checkpointing_enable"):
            try:
                self.encoder.gradient_checkpointing_enable()
            except Exception:
                pass

        # Đóng băng an toàn có kiểm tra số tầng thực tế
        if freeze_bottom_layers > 0 and hasattr(self.encoder, "encoder") and hasattr(self.encoder.encoder, "layer"):
            num_available_layers = len(self.encoder.encoder.layer)
            freeze_n = min(freeze_bottom_layers, max(0, num_available_layers - 2))
            logger.info("Đóng băng %d/%d tầng đầu của backbone...", freeze_n, num_available_layers)
            if hasattr(self.encoder, "embeddings"):
                for p in self.encoder.embeddings.parameters():
                    p.requires_grad = False
            for layer in self.encoder.encoder.layer[:freeze_n]:
                for p in layer.parameters():
                    p.requires_grad = False

    def _mean_pooling(self, last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
        sum_emb = torch.sum(last_hidden * mask, dim=1)
        sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
        return sum_emb / sum_mask

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, **kwargs) -> torch.Tensor:
        if self.is_seq2seq:
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
            last_hidden = out.last_hidden_state
        else:
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
            last_hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        # Đồng nhất cơ chế pooling với backbone gốc: BGE-M3 dùng CLS pooling, E5/PhoBERT dùng mean pooling.
        if getattr(self, "use_cls_pooling", False):
            return last_hidden[:, 0]
        return self._mean_pooling(last_hidden, attention_mask)


class TripletParquetDataset(Dataset):
    def __init__(self, parquet_path: str, max_length: int = 256, max_samples: Optional[int] = None):
        path = Path(parquet_path)
        if not path.exists():
            raise FileNotFoundError(f"Không tìm thấy file: {path}")
        df = pd.read_parquet(path)
        if df.empty:
            raise ValueError(f"File Parquet rỗng: {path}")

        col_a = "anchor" if "anchor" in df.columns else "query"
        col_p = "positive"
        col_n = "negative" if "negative" in df.columns else "hard_negative"

        if max_samples is not None:
            df = df.iloc[:max_samples]

        self.anchors = df[col_a].astype(str).tolist()
        self.positives = df[col_p].astype(str).tolist()
        self.negatives = df[col_n].astype(str).tolist()

        if "hierarchy_label" in df.columns:
            # Lọc nhãn rác (CHUNG/CAN_CU, NaN/None, hoặc tiêu đề cụt dài > 40 ký tự)
            # thành mã -1 để loại khỏi SupCon; tránh NaN bị ép thành chuỗi "nan" tạo lớp giả.
            JUNK = {"CHUNG", "CAN_CU", "NAN", "NONE", ""}
            raw_lab = df["hierarchy_label"]
            valid_mask = raw_lab.notna()
            lab = raw_lab.astype(str).str.strip()
            valid_mask = valid_mask & (~lab.str.upper().isin(JUNK)) & (lab.str.len() <= 40)
            lab = lab.where(valid_mask, other=None)
            self.labels = lab.astype("category").cat.codes.tolist()
        else:
            self.labels = [-1] * len(self.anchors)

        self.max_length = max_length

    def __len__(self):
        return len(self.anchors)

    def __getitem__(self, idx):
        return {
            "anchor": self.anchors[idx],
            "positive": self.positives[idx],
            "negative": self.negatives[idx],
            "label": self.labels[idx],
        }


def collate_fn_triplets(batch, tokenizer, max_len=256):
    anchors = [x["anchor"] for x in batch]
    positives = [x["positive"] for x in batch]
    negatives = [x["negative"] for x in batch]
    labels = torch.tensor([x["label"] for x in batch], dtype=torch.long)

    a_tok = tokenizer(anchors, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    p_tok = tokenizer(positives, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    n_tok = tokenizer(negatives, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    return a_tok, p_tok, n_tok, labels


def save_checkpoint(model: VietLawBERTMRL, tokenizer: AutoTokenizer, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    if not model.is_seq2seq:
        model.encoder.save_pretrained(out_dir)
    else:
        torch.save(model.encoder.state_dict(), out_dir / "encoder_model.bin")
        model.model_config.save_pretrained(out_dir)

    tokenizer.save_pretrained(out_dir)
    torch.save(model.state_dict(), out_dir / "vietlawbert_mrl.pt")

    with open(out_dir / "model_meta.json", "w", encoding="utf-8") as f:
        json.dump({
            "hidden_size": model.hidden_size,
            "is_seq2seq": model.is_seq2seq,
            "pooling_mode": "cls" if getattr(model, "use_cls_pooling", False) else "mean",
            "base_config": model.model_config.to_dict()
        }, f, indent=2)


def train(args):
    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    is_cpu = device.type == "cpu"
    logger.info("Bắt đầu huấn luyện mô hình [%s] trên: %s", args.model_name, device)

    max_len = args.max_seq_length
    micro_batch = args.batch_size
    accum_steps = max(1, args.gradient_accumulation_steps)
    freeze_layers = args.freeze_layers if args.freeze_layers is not None else 0

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    model = VietLawBERTMRL(
        base_model_name=args.model_name,
        freeze_bottom_layers=freeze_layers,
        enable_checkpointing=True if not is_cpu else False,
        precision=args.precision,
        is_cuda=not is_cpu,
    ).to(device)

    dims = args.matryoshka_dims or ([64, 128, 256, 512, 768] if model.hidden_size == 768 else [64, 128, 256, 512, 768, 1024])
    full_dataset = TripletParquetDataset(args.train_parquet, max_length=max_len, max_samples=args.max_samples)

    # Chia Train (90%) và Validation (10%) an toàn với cả tập mẫu nhỏ khi chạy smoke test.
    from functools import partial

    val_size = min(max(1, int(len(full_dataset) * 0.1)), max(1, len(full_dataset) - 1))
    train_size = len(full_dataset) - val_size
    train_set, val_set = random_split(full_dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42))

    # Dùng functools.partial thay lambda để DataLoader(num_workers>0) pickle được trên Windows/macOS (spawn).
    collate_fn = partial(collate_fn_triplets, tokenizer=tokenizer, max_len=max_len)
    train_loader = DataLoader(
        train_set,
        batch_size=micro_batch,
        shuffle=True,
        drop_last=(train_size >= micro_batch),
        num_workers=args.num_workers if not is_cpu else 0,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=micro_batch,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        collate_fn=collate_fn,
    )

    criterion = HierarchyAwareMatryoshkaLoss(matryoshka_dims=dims, temperature=args.tau, hierarchy_weight=args.hierarchy_weight, supcon_offset=args.supcon_offset)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)

    steps_per_epoch = max(1, math.ceil(len(train_loader) / accum_steps))
    total_steps = args.max_steps if args.max_steps is not None else (steps_per_epoch * args.epochs)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=max(10, int(total_steps * 0.1)), num_training_steps=max(1, total_steps))

    amp_dtype = torch.bfloat16 if (args.precision == "bf16" and torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else (torch.float16 if args.precision == "fp16" else torch.float32)
    use_amp = (not is_cpu) and (args.precision in ["bf16", "fp16"])
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    out_dir = Path(args.output_dir)
    best_dir = out_dir / "best_model"
    best_val_mrr = -1.0
    eval_dim = min(256, model.hidden_size)   # chọn checkpoint theo MRR@10 ở lát triển khai d=256

    global_step = 0
    stop_training = False
    for epoch in range(args.epochs):
        if stop_training:
            break
        model.train()
        epoch_loss = 0.0
        batches_seen = 0
        optimizer.zero_grad()

        for step, (a_tok, p_tok, n_tok, labels) in enumerate(train_loader):
            a_tok = {k: v.to(device) for k, v in a_tok.items()}
            p_tok = {k: v.to(device) for k, v in p_tok.items()}
            n_tok = {k: v.to(device) for k, v in n_tok.items()}
            labels = labels.to(device)

            if use_amp:
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    loss = criterion(model(**a_tok), model(**p_tok), model(**n_tok), hierarchy_labels=labels)
            else:
                loss = criterion(model(**a_tok), model(**p_tok), model(**n_tok), hierarchy_labels=labels)

            loss = loss / accum_steps
            scaler.scale(loss).backward()
            epoch_loss += loss.item() * accum_steps
            batches_seen += 1

            if (step + 1) % accum_steps == 0 or (step + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % args.logging_steps == 0:
                    logger.info("Epoch [%d/%d] | Step [%d/%d] | Train Loss: %.4f", epoch + 1, args.epochs, global_step, total_steps, loss.item() * accum_steps)

                if args.max_steps is not None and global_step >= args.max_steps:
                    stop_training = True
                    break

        # Đánh giá Validation định kỳ sau mỗi epoch: chọn checkpoint theo MRR@10 (findings A2),
        # không còn lưu mù theo val-loss. Pool gold = chính các positive trong tập validation.
        model.eval()
        val_loss = 0.0
        a_reps, p_reps = [], []
        with torch.no_grad():
            for a_tok, p_tok, n_tok, labels in val_loader:
                a_tok = {k: v.to(device) for k, v in a_tok.items()}
                p_tok = {k: v.to(device) for k, v in p_tok.items()}
                n_tok = {k: v.to(device) for k, v in n_tok.items()}
                labels = labels.to(device)
                if use_amp:
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                        a_rep, p_rep = model(**a_tok), model(**p_tok)
                        val_loss += criterion(a_rep, p_rep, model(**n_tok), hierarchy_labels=labels).item()
                else:
                    a_rep, p_rep = model(**a_tok), model(**p_tok)
                    val_loss += criterion(a_rep, p_rep, model(**n_tok), hierarchy_labels=labels).item()
                a_reps.append(F.normalize(a_rep[:, :eval_dim], p=2, dim=-1).float().cpu().numpy())
                p_reps.append(F.normalize(p_rep[:, :eval_dim], p=2, dim=-1).float().cpu().numpy())

        avg_val_loss = val_loss / max(1, len(val_loader))
        # MRR@10 trên tập validation (gold của anchor i là positive i). Positive trùng lặp có thể
        # gây hòa hạng nhẹ — chấp nhận được vì chỉ dùng để XẾP HẠNG checkpoint, không báo cáo.
        val_mrr = mrr_at_k(np.dot(np.vstack(a_reps), np.vstack(p_reps).T), k=10) if a_reps else 0.0
        logger.info("=== Epoch %d: Train Loss: %.4f | Val Loss: %.4f | Val MRR@10: %.4f ===",
                    epoch + 1, epoch_loss / max(1, batches_seen), avg_val_loss, val_mrr)

        if val_mrr > best_val_mrr:
            best_val_mrr = val_mrr
            logger.info("★ Checkpoint tối ưu mới (Val MRR@10: %.4f). Đang lưu vào: %s", best_val_mrr, best_dir)
            save_checkpoint(model, tokenizer, best_dir)

    # Lưu checkpoint cuối cùng
    save_checkpoint(model, tokenizer, out_dir / "final_model")
    logger.info("✓ Hoàn tất huấn luyện toàn diện!")


def main():
    parser = argparse.ArgumentParser(description="VietLawBERT Multi-Backbone MRL Trainer")
    parser.add_argument("--model-name", default=config.BASE_MODEL_NAME)
    parser.add_argument("--train-parquet", default=str(ARTIFACTS_DIR / "triplets" / "hin_triplets.parquet"))
    parser.add_argument("--output-dir", default=str(MODELS_DIR / "vietlawbert_mrl_run"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2)
    parser.add_argument("--freeze-layers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument("--matryoshka-dims", nargs="+", type=int, default=None)
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--hierarchy-weight", type=float, default=0.15)
    parser.add_argument("--supcon-offset", type=int, default=256,
                        help="Khối chiều áp SupCon phân cấp [offset:offset+64]; đặt cao để không nhiễm lát nhỏ.")
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="bf16")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--logging-steps", type=int, default=25)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    train(args)


if __name__ == "__main__":
    main()