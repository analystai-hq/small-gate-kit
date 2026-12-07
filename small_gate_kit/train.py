"""Soft-KL distillation trainer for 278M mDeBERTa-v3-base binary gates (Apple Silicon MPS / CUDA / CPU).

Hard-won defaults baked in:
  - Always loads weights in FP32 (`dtype=torch.float32`): DeBERTa-v3 overflows FP16 on backward passes.
  - Enables gradient checkpointing to stay well inside 16 GB unified memory on Apple Silicon.
  - Clears MPS cache periodically and after validation to prevent unified-memory swap slowdown.
  - Fits Temperature Scaling on `val` and evaluates locked `test` once at the end.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import brier_score_loss, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

from small_gate_kit.calibration import compute_ece, evaluate_cascade, fit_temperature, softmax_pos


class JsonlDataset(Dataset):
    def __init__(self, path: Path) -> None:
        self.rows = [json.loads(line) for line in path.open("r", encoding="utf-8") if line.strip()]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        return self.rows[idx]


def select_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def predict_logits(model, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    for batch in loader:
        out = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
        ).logits
        logits_list.append(out.detach().cpu().numpy())
        labels_list.append(batch["labels"].numpy())
    if device.type == "mps":
        torch.mps.empty_cache()
    return np.vstack(logits_list), np.concatenate(labels_list)


def main() -> None:
    ap = argparse.ArgumentParser(description="Distill a calibrated 278M mDeBERTa-v3-base binary gate.")
    ap.add_argument("--data-dir", type=Path, required=True, help="Directory containing train/val/test.jsonl")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model-name", type=str, default="microsoft/mdeberta-v3-base")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-length", type=int, default=384)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_dir = args.out_dir / "best_model"

    device = select_device()
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    def collate(batch: list[dict]) -> dict[str, torch.Tensor]:
        enc = tokenizer(
            [row["text"] for row in batch],
            padding=True,
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
        )
        enc["probs"] = torch.tensor([float(row["prob"]) for row in batch], dtype=torch.float32)
        enc["labels"] = torch.tensor(
            [1 if float(row["prob"]) >= 0.5 else 0 for row in batch], dtype=torch.long
        )
        return enc

    train_loader = DataLoader(
        JsonlDataset(args.data_dir / "train.jsonl"),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate,
    )
    val_loader = DataLoader(
        JsonlDataset(args.data_dir / "val.jsonl"), batch_size=16, shuffle=False, collate_fn=collate
    )
    test_loader = DataLoader(
        JsonlDataset(args.data_dir / "test.jsonl"), batch_size=16, shuffle=False, collate_fn=collate
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=2,
        dtype=torch.float32,
    )
    model.gradient_checkpointing_enable()
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = math.ceil(len(train_loader) / args.grad_accum) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    best_auc = -1.0
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        running_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            tp = batch["probs"].to(device)
            soft_q = torch.stack([1.0 - tp, tp], dim=-1)
            logits = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            ).logits
            loss = F.kl_div(F.log_softmax(logits, dim=-1), soft_q, reduction="batchmean") / args.grad_accum
            loss.backward()
            running_loss += float(loss.item()) * args.grad_accum
            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            if step % 100 == 0 and device.type == "mps":
                torch.mps.empty_cache()

        val_logits, val_labels = predict_logits(model, val_loader, device)
        val_auc = float(roc_auc_score(val_labels, softmax_pos(val_logits, 1.0)))
        print(
            f"Epoch {epoch}/{args.epochs} loss={running_loss / len(train_loader):.4f} val_auc={val_auc:.4f}",
            flush=True,
        )
        if val_auc > best_auc:
            best_auc = val_auc
            best_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)

    best_model = AutoModelForSequenceClassification.from_pretrained(best_dir, dtype=torch.float32).to(device)
    val_logits, val_labels = predict_logits(best_model, val_loader, device)
    temp = fit_temperature(val_logits, val_labels)
    test_logits, test_labels = predict_logits(best_model, test_loader, device)
    test_probs = softmax_pos(test_logits, temp)

    c90 = evaluate_cascade(test_probs, test_labels, high=0.90, low=0.10)
    summary = {
        "base_model": args.model_name,
        "max_length": args.max_length,
        "temperature": round(temp, 4),
        "train_minutes": round((time.time() - t0) / 60.0, 2),
        "test_roc_auc": round(float(roc_auc_score(test_labels, test_probs)), 4),
        "test_ece": round(compute_ece(test_probs, test_labels), 4),
        "test_brier": round(float(brier_score_loss(test_labels, test_probs)), 4),
        "cascade_90_10": c90.__dict__,
    }
    (best_dir / "calibration.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
