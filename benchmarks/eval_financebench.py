"""Zero-shot public benchmark for finpdf-page-gate (and finpdf-text-filter) on
Patronus FinanceBench (84 public SEC 10-K/10-Q PDFs, 150 questions, 168 gold pages).

Measures two independent public metrics across every page of all 84 SEC filings:
  1. % of total pages skipped before Vision / heavy LLM parsing
  2. Recall on FinanceBench's 168 human-annotated gold evidence pages
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, PreTrainedTokenizerFast

MAX_LEN = 512


@torch.no_grad()
def score_pages(
    texts: list[str],
    model: AutoModelForSequenceClassification,
    tok: PreTrainedTokenizerFast,
    device: torch.device,
    temperature: float,
    batch_size: int = 16,
) -> np.ndarray:
    probs = np.empty(len(texts), dtype=np.float32)
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        enc = tok(batch, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        logits = model(**enc).logits.float() / temperature
        probs[start : start + len(batch)] = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        if device.type == "mps" and (start // batch_size) % 25 == 0:
            torch.mps.empty_cache()
        if (start // batch_size) % 50 == 0 and start > 0:
            print(f"  scored {start}/{len(texts)} pages...", flush=True)
    return probs


def load_tokenizer(model_dir: Path) -> PreTrainedTokenizerFast:
    tok_file = model_dir / "tokenizer.json"
    if not tok_file.exists():
        raise FileNotFoundError(f"Missing tokenizer.json in {model_dir}")
    return PreTrainedTokenizerFast(
        tokenizer_file=str(tok_file),
        cls_token="[CLS]",
        sep_token="[SEP]",
        pad_token="[PAD]",
        unk_token="[UNK]",
        mask_token="[MASK]",
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--model-name", type=str, required=True)
    ap.add_argument("--pages-gz", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    rows: list[dict] = []
    with gzip.open(args.pages_gz, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))

    n_total = len(rows)
    gold_idx = [i for i, r in enumerate(rows) if r["is_gold"]]
    n_docs = len({r["doc_name"] for r in rows})
    print(
        f"Loaded {n_total} pages ({len(gold_idx)} gold evidence pages) across {n_docs} SEC PDFs",
        flush=True,
    )

    cal_path = args.model_dir / "calibration.json"
    cal = json.loads(cal_path.read_text(encoding="utf-8"))
    temperature = float(cal["temperature"])
    print(f"Loaded {args.model_name} from {args.model_dir} (T={temperature})", flush=True)

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    tok = load_tokenizer(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_dir, torch_dtype=torch.float32
    ).to(device)
    model.eval()

    texts = [r["text"] for r in rows]
    t0 = time.perf_counter()
    probs = score_pages(texts, model, tok, device, temperature, batch_size=args.batch_size)
    elapsed = time.perf_counter() - t0
    ms_per_page = (elapsed / max(1, n_total)) * 1000.0
    print(
        f"Scored {n_total} pages on {device.type} in {elapsed:.1f}s ({ms_per_page:.2f} ms/page)",
        flush=True,
    )

    gold_probs = probs[gold_idx]
    thresholds = [0.05, 0.10, 0.15, 0.25, 0.50]
    table = []
    print(f"\n=== FinanceBench Zero-Shot Page-Gate Results: {args.model_name} ===", flush=True)
    hdr = f"{'Skip if p <':<14} {'Pages Skipped':>16} {'Skip %':>9} {'Gold Kept':>12} {'Gold Recall':>12}"
    print(hdr, flush=True)
    for thr in thresholds:
        skipped = int((probs < thr).sum())
        skip_pct = skipped / n_total
        gold_kept = int((gold_probs >= thr).sum())
        gold_recall = gold_kept / len(gold_idx)
        by_type: dict[str, dict[str, int]] = defaultdict(lambda: {"kept": 0, "total": 0})
        for idx in gold_idx:
            kept = bool(probs[idx] >= thr)
            for qt in rows[idx].get("question_types", []):
                by_type[qt]["total"] += 1
                if kept:
                    by_type[qt]["kept"] += 1
        table.append({
            "skip_below": thr,
            "pages_skipped": skipped,
            "skip_pct": round(skip_pct, 4),
            "gold_kept": gold_kept,
            "gold_total": len(gold_idx),
            "gold_recall": round(gold_recall, 4),
            "by_question_type": dict(by_type),
        })
        print(
            f"p < {thr:<10.2f} {skipped:>9d}/{n_total:<6d} {skip_pct*100:>8.2f}% "
            f"{gold_kept:>6d}/{len(gold_idx):<5d} {gold_recall*100:>11.2f}%",
            flush=True,
        )

    missed_at_10 = []
    for idx in gold_idx:
        if float(probs[idx]) < 0.10:
            r = rows[idx]
            snippet = " ".join(r["text"].split())[:140]  # truncation-ok: diagnostic preview
            missed_at_10.append({
                "doc_name": r["doc_name"],
                "page_num": r["page_num"],
                "p": round(float(probs[idx]), 4),
                "question_types": r["question_types"],
                "snippet": snippet,
            })

    summary = {
        "benchmark": "patronus-ai/financebench (84 SEC 10-K/10-Q PDFs)",
        "model_name": args.model_name,
        "temperature": temperature,
        "device": device.type,
        "total_pages": n_total,
        "gold_pages": len(gold_idx),
        "ms_per_page": round(ms_per_page, 2),
        "thresholds": table,
        "missed_gold_at_p10": missed_at_10,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nWrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
