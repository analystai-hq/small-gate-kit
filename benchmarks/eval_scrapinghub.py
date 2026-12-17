"""Zero-shot public benchmark for analystai-hq/chunk-furniture-mdeberta-v1
on the ScrapingHub (Zyte) Article Extraction Benchmark (181 real web pages).

Evaluates using ScrapingHub's official 4-gram shingle Precision, Recall, F1,
and Accuracy (article-extraction-benchmark/evaluate.py), comparing raw HTML
chunks (no gate) vs. chunk-furniture-mdeberta-v1 at p<0.50 and conservative
p<0.90 (drop-only-when-certain), alongside published baselines.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForSequenceClassification, PreTrainedTokenizerFast

SKIP_TAGS = {"script", "style", "noscript", "svg", "template", "iframe"}
BLOCK_TAGS = {
    "p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6",
    "article", "section", "header", "footer", "nav", "aside",
    "blockquote", "pre", "td", "th", "tr", "dd", "dt", "figcaption",
}
MODEL_ID = "analystai-hq/chunk-furniture-mdeberta-v1"
MAX_LEN = 256


class BlockExtractor(HTMLParser):
    """Extract document <title> and block-level text chunks from raw HTML."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self._buf: list[str] = []
        self.blocks: list[str] = []

    def _flush(self) -> None:
        text = " ".join("".join(self._buf).split()).strip()
        self._buf.clear()
        if text:
            self.blocks.append(text)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in SKIP_TAGS:
            self._skip_depth += 1
        elif t == "title" and self._skip_depth == 0:
            self._in_title = True
        elif t in BLOCK_TAGS and self._skip_depth == 0:
            self._flush()

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif t == "title":
            self._in_title = False
        elif t in BLOCK_TAGS and self._skip_depth == 0:
            self._flush()

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_title:
            self.title_parts.append(data)
        else:
            self._buf.append(data)

    def finalize(self) -> tuple[str, list[str]]:
        self._flush()
        title = " ".join("".join(self.title_parts).split()).strip()
        return title, self.blocks


def extract_chunks(html_bytes: bytes, target_chars: int = 350, max_chars: int = 900) -> tuple[str, list[str]]:
    """Parse raw HTML into RAG-style text chunks (preserving block boundaries)."""
    parser = BlockExtractor()
    parser.feed(html_bytes.decode("utf-8", errors="replace"))
    title, blocks = parser.finalize()
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for blk in blocks:
        if len(blk) < 3:
            continue
        if cur and (cur_len + len(blk) > max_chars or (cur_len >= target_chars and len(blk) >= 80)):
            chunks.append("\n".join(cur))
            cur = [blk]
            cur_len = len(blk)
        else:
            cur.append(blk)
            cur_len += len(blk) + 1
    if cur:
        chunks.append("\n".join(cur))
    return title, chunks


def format_state(title: str, text: str) -> str:
    ttl = title[:300]  # truncation-ok: exact match to chunk-furniture-mdeberta-v1 training state_chars budget
    body = text[:1000]  # truncation-ok: exact match to chunk-furniture-mdeberta-v1 training passage budget
    return f"TITLE: {ttl}\n\nPASSAGE:\n{body}"


@torch.no_grad()
def score_all(
    texts: list[str],
    model: AutoModelForSequenceClassification,
    tok: PreTrainedTokenizerFast,
    device: torch.device,
    temperature: float,
    batch_size: int = 32,
) -> np.ndarray:
    probs = np.empty(len(texts), dtype=np.float32)
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        enc = tok(batch, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        logits = model(**enc).logits.float() / temperature
        p_furn = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        probs[start : start + len(batch)] = p_furn
        if device.type == "mps" and (start // batch_size) % 25 == 0:
            torch.mps.empty_cache()
    return probs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    bench_dir = args.bench_dir.resolve()
    sys.path.insert(0, str(bench_dir))
    import evaluate as sh_eval  # noqa: PLC0415

    ground_truth: dict[str, dict] = json.loads((bench_dir / "ground-truth.json").read_text(encoding="utf-8"))
    keys = sorted(ground_truth.keys())
    print(f"Loaded {len(keys)} ScrapingHub pages", flush=True)

    doc_chunks: dict[str, list[str]] = {}
    flat_inputs: list[str] = []
    flat_map: list[tuple[str, int]] = []
    for k in keys:
        gz_path = bench_dir / "html" / f"{k}.html.gz"
        html_bytes = gzip.decompress(gz_path.read_bytes())
        title, chunks = extract_chunks(html_bytes)
        doc_chunks[k] = chunks
        for idx, ch in enumerate(chunks):
            flat_inputs.append(format_state(title, ch))
            flat_map.append((k, idx))

    avg = len(flat_inputs) / len(keys)
    print(f"Extracted {len(flat_inputs)} chunks across {len(keys)} pages (avg {avg:.1f}/page)", flush=True)

    cal_path = Path(hf_hub_download(MODEL_ID, "calibration.json"))
    cal = json.loads(cal_path.read_text(encoding="utf-8"))
    temperature = float(cal["temperature"])
    print(f"Loaded {MODEL_ID} (calibrated T={temperature})", flush=True)

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    tok_file = hf_hub_download(MODEL_ID, "tokenizer.json")
    tok = PreTrainedTokenizerFast(
        tokenizer_file=tok_file,
        cls_token="[CLS]",
        sep_token="[SEP]",
        pad_token="[PAD]",
        unk_token="[UNK]",
        mask_token="[MASK]",
    )
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, torch_dtype=torch.float32).to(device)
    model.eval()

    t0 = time.perf_counter()
    probs = score_all(flat_inputs, model, tok, device, temperature, batch_size=args.batch_size)
    elapsed = time.perf_counter() - t0
    ms_per_chunk = (elapsed / max(1, len(flat_inputs))) * 1000.0
    print(
        f"Scored {len(flat_inputs)} chunks on {device.type} in {elapsed:.1f}s ({ms_per_chunk:.2f} ms/chunk)",
        flush=True,
    )

    doc_probs: dict[str, list[float]] = {k: [] for k in keys}
    for (k, _idx), p in zip(flat_map, probs, strict=True):
        doc_probs[k].append(float(p))

    settled_90_10 = int(((probs >= 0.90) | (probs <= 0.10)).sum())
    dropped_90 = int((probs >= 0.90).sum())
    kept_10 = int((probs <= 0.10).sum())
    dropped_50 = int((probs >= 0.50).sum())

    variants: dict[str, dict[str, dict[str, str]]] = {
        "raw_html_chunks (no gate)": {},
        "chunk_furniture_v1 (p<0.90 conservative)": {},
        "chunk_furniture_v1 (p<0.50)": {},
        "chunk_furniture_v1 (p<0.20 strict)": {},
    }
    for k in keys:
        chs = doc_chunks[k]
        ps = doc_probs[k]
        variants["raw_html_chunks (no gate)"][k] = {"articleBody": "\n".join(chs)}
        variants["chunk_furniture_v1 (p<0.90 conservative)"][k] = {
            "articleBody": "\n".join(c for c, p in zip(chs, ps, strict=True) if p < 0.90)
        }
        variants["chunk_furniture_v1 (p<0.50)"][k] = {
            "articleBody": "\n".join(c for c, p in zip(chs, ps, strict=True) if p < 0.50)
        }
        variants["chunk_furniture_v1 (p<0.20 strict)"][k] = {
            "articleBody": "\n".join(c for c, p in zip(chs, ps, strict=True) if p < 0.20)
        }

    summary: dict[str, object] = {
        "benchmark": "scrapinghub/article-extraction-benchmark",
        "pages": len(keys),
        "total_chunks": len(flat_inputs),
        "device": device.type,
        "ms_per_chunk": round(ms_per_chunk, 2),
        "temperature": temperature,
        "settled_90_10": {
            "count": settled_90_10,
            "pct": round(settled_90_10 / len(flat_inputs), 4),
            "dropped_ge_90": dropped_90,
            "kept_le_10": kept_10,
            "dropped_ge_50": dropped_50,
        },
        "results": {},
    }

    print("\n=== Official ScrapingHub 4-gram Shingle Evaluation (181 pages) ===", flush=True)
    print(f"{'Method':<42} {'F1':>7} {'Prec':>7} {'Recall':>7} {'Acc':>7}", flush=True)
    for name, pred in variants.items():
        m = sh_eval.evaluate(ground_truth, pred, n_bootstrap=200)
        row = {
            "f1": round(m["f1"], 4),
            "precision": round(m["precision"], 4),
            "recall": round(m["recall"], 4),
            "accuracy": round(m["accuracy"], 4),
        }
        summary["results"][name] = row  # type: ignore[index]
        print(
            f"{name:<42} {row['f1']:>7.3f} {row['precision']:>7.3f} "
            f"{row['recall']:>7.3f} {row['accuracy']:>7.3f}",
            flush=True,
        )

    for ref in ("beautifulsoup", "boilerpipe", "dragnet", "readability", "trafilatura"):
        p = bench_dir / "output" / f"{ref}.json"
        if p.exists():
            pred, ver = sh_eval.load_prediction(p)
            m = sh_eval.evaluate(ground_truth, pred, n_bootstrap=200)
            row = {
                "version": ver,
                "f1": round(m["f1"], 4),
                "precision": round(m["precision"], 4),
                "recall": round(m["recall"], 4),
                "accuracy": round(m["accuracy"], 4),
            }
            summary["results"][f"ref:{ref}"] = row  # type: ignore[index]
            label = f"ref:{ref} ({ver})"
            print(
                f"{label:<42} {row['f1']:>7.3f} {row['precision']:>7.3f} "
                f"{row['recall']:>7.3f} {row['accuracy']:>7.3f}",
                flush=True,
            )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nWrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
