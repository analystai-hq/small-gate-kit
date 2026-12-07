"""Quickstart: run analystai-hq/chunk-furniture-mdeberta-v1 on CPU with Temperature Scaling."""

from __future__ import annotations

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from small_gate_kit.calibration import softmax_pos

MODEL_ID = "analystai-hq/chunk-furniture-mdeberta-v1"
TEMPERATURE = 0.5537
FURNITURE_MIN = 0.90
CONTENT_MAX = 0.10


def format_chunk(title: str, passage: str) -> str:
    clean_title = title.strip()[:300]  # truncation-ok: matches model training window
    clean_passage = passage.strip()[:1000]  # truncation-ok: matches model training window
    return f"TITLE: {clean_title}\n\nPASSAGE:\n{clean_passage}"


def main() -> None:
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, dtype=torch.float32).eval()

    samples = [
        (
            "Quarterly Logistics Market Report",
            "Accept all cookies. Privacy Policy | Terms of Use | Copyright 2026. "
            "Subscribe to our newsletter.",
        ),
        (
            "Quarterly Logistics Market Report",
            "Grade-A warehouse rents rose 6.2% YoY to $5.40/sqm/month in Q3 2026 "
            "as vacancy tightened to 4.1% across northern corridors.",
        ),
    ]
    texts = [format_chunk(t, p) for t, p in samples]
    enc = tok(texts, padding=True, truncation=True, max_length=384, return_tensors="pt")
    with torch.no_grad():
        logits = model(**enc).logits.float().numpy()
    probs = softmax_pos(np.asarray(logits), temperature=TEMPERATURE)

    for (_title, passage), p in zip(samples, probs, strict=True):
        action = "furniture" if p >= FURNITURE_MIN else ("content" if p <= CONTENT_MAX else "escalate")
        print(f"p={p:.4f} action={action:9s} | {passage[:75]}...")


if __name__ == "__main__":
    main()
