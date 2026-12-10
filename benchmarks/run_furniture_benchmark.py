"""Reproducible head-to-head benchmark for analystai-hq/chunk-furniture-mdeberta-v1.

Compares on 387 public web RAG chunks (16 public gov/academic/docs sites, zero proprietary data):
  1. Regex / length heuristic
  2. analystai-hq/chunk-furniture-mdeberta-v1 (278M CPU, calibrated 90/10 and 95/05 cascades)
  3. anthropic/claude-haiku-5.5 (live API via OpenRouter)
  4. openai/gpt-6-luna (live API via OpenRouter, reasoning effort=none)
  5. google/gemini-3.5-flash-lite (live API via OpenRouter)
  6. Hybrid cascade: chunk-furniture-mdeberta-v1 @ 90/10 + claude-haiku-5.5 on escalated chunks

Ground-truth labels are generated once by an independent frontier judge (anthropic/claude-sonnet-5.5)
and saved to public_web_furniture.jsonl so anyone can re-run or audit every row.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BENCH_DIR = Path(__file__).resolve().parent
RAW_PATH = BENCH_DIR / "public_web_chunks_raw_500.jsonl"
LABELED_PATH = BENCH_DIR / "public_web_furniture.jsonl"
RESULTS_PATH = BENCH_DIR / "furniture_benchmark_results.json"

HF_MODEL = "analystai-hq/chunk-furniture-mdeberta-v1"
HF_TEMP = 0.5537  # calibrated temperature from model card
JUDGE_MODEL = "anthropic/claude-sonnet-5.5"

SYSTEM_PROMPT = (
    "You classify web-page RAG chunks into two classes:\n"
    "- 1 (FURNITURE): page chrome/boilerplate that should be dropped from a RAG index "
    "(navigation menus, breadcrumbs, cookie/privacy banners, copyright/footer links, login/sign-in "
    "prompts, newsletter subscribe boxes, skip-to-content links, bare link lists with no prose).\n"
    "- 0 (CONTENT): substantive information worth keeping in a RAG index (articles, definitions, "
    "policy/research explanations, technical docs, financial or economic facts, prose paragraphs).\n"
    "Output ONLY the single character 1 or 0 with no explanation."
)

# Public OpenRouter list prices as of 2026-12-10 ($ per 1M input / output tokens)
PRICING = {
    "anthropic/claude-haiku-5.5": (0.10, 0.50),
    "openai/gpt-6-luna": (0.10, 0.50),
    "google/gemini-3.5-flash-lite": (0.30, 2.50),
}

# Models that default to hidden reasoning tokens unless explicitly disabled
DISABLE_REASONING_MODELS = {"openai/gpt-6-luna"}

_FURNITURE_KW = re.compile(
    r"(?i)\b(cookie|privacy policy|terms of use|all rights reserved|copyright|©|"
    r"skip to (?:main )?content|sign in|log in|subscribe|newsletter|follow us|"
    r"contact us|sitemap|accessibility|toggle navigation|breadcrumb|menu)\b"
)


def format_state(title: str, text: str) -> str:
    ttl = (title or "").strip()[:300]  # truncation-ok: matches model training cap
    body = (text or "").strip()[:1000]  # truncation-ok: matches model training cap
    return f"TITLE: {ttl}\n\nPASSAGE:\n{body}"


def heuristic_predict(row: dict) -> int:
    text = (row.get("text") or "").strip()
    if len(text) < 70:
        return 1
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines and sum(1 for ln in lines if len(ln) < 35) / len(lines) >= 0.75 and len(text) < 250:
        return 1
    if len(_FURNITURE_KW.findall(text)) >= 2 and len(text) < 350:
        return 1
    return 0


def call_openrouter(model: str, row: dict) -> tuple[int | None, float, int, int]:
    api_key = os.environ["OPENROUTER_API_KEY"]
    user_msg = format_state(row["title"], row["text"]) + "\n\nLabel (1=FURNITURE, 0=CONTENT):"
    payload: dict = {
        "model": model,
        "max_tokens": 16,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
    }
    if model in DISABLE_REASONING_MODELS:
        payload["reasoning"] = {"effort": "none"}
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            ms = (time.perf_counter() - t0) * 1000.0
            txt = (data["choices"][0]["message"]["content"] or "").strip()
            m = re.search(r"[01]", txt)
            pred = int(m.group(0)) if m else None
            usage = data.get("usage") or {}
            return pred, ms, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return None, 0.0, 0, 0


def ensure_ground_truth() -> list[dict]:
    if LABELED_PATH.exists():
        rows = [json.loads(line) for line in LABELED_PATH.open(encoding="utf-8") if line.strip()]
        if len(rows) >= 300:
            print(f"Loaded {len(rows)} cached ground-truth rows from {LABELED_PATH}", flush=True)
            return rows

    raw = [json.loads(line) for line in RAW_PATH.open(encoding="utf-8") if line.strip()]
    print(f"Labeling {len(raw)} public chunks with independent judge ({JUDGE_MODEL})...", flush=True)

    def _label_one(r: dict) -> dict | None:
        pred, _, _, _ = call_openrouter(JUDGE_MODEL, r)
        if pred is None:
            return None
        return {**r, "label": pred, "judge_model": JUDGE_MODEL}

    labeled: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for res in pool.map(_label_one, raw):
            if res is not None:
                labeled.append(res)

    if not labeled:
        raise RuntimeError("Ground-truth labeling returned 0 rows")

    with LABELED_PATH.open("w", encoding="utf-8") as fh:
        for r in labeled:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    pos = sum(r["label"] for r in labeled)
    pct = pos / len(labeled)
    print(f"Saved {len(labeled)} labeled rows ({pos} furniture = {pct:.1%}) -> {LABELED_PATH}", flush=True)
    return labeled


def score_small_model(rows: list[dict]) -> tuple[np.ndarray, float]:
    torch.set_num_threads(4)
    print(f"Loading {HF_MODEL} on CPU...", flush=True)
    tok = AutoTokenizer.from_pretrained(HF_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(HF_MODEL, dtype=torch.float32)
    model.eval()
    texts = [format_state(r["title"], r["text"]) for r in rows]

    with torch.no_grad():
        _ = model(**tok(texts[:4], padding=True, truncation=True, max_length=256, return_tensors="pt"))

    probs: list[float] = []
    t0 = time.perf_counter()
    bs = 16
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            enc = tok(texts[i : i + bs], padding=True, truncation=True, max_length=256, return_tensors="pt")
            lg = model(**enc).logits.float().numpy() / HF_TEMP
            lg = lg - lg.max(axis=-1, keepdims=True)
            ex = np.exp(lg)
            probs.extend((ex[:, 1] / ex.sum(axis=-1)).tolist())
    ms_per_chunk = (time.perf_counter() - t0) * 1000.0 / len(texts)
    return np.array(probs, dtype=np.float64), ms_per_chunk


def eval_binary(y: np.ndarray, pred: np.ndarray, *, mask: np.ndarray | None = None) -> dict:
    if mask is None:
        mask = np.ones(len(y), dtype=bool)
    n_settled = int(mask.sum())
    right = int((pred[mask] == y[mask]).sum())
    wrong_deletes = int(((pred == 1) & (y == 0) & mask).sum())
    missed_furniture = int(((pred == 0) & (y == 1) & mask).sum())
    return {
        "n": int(len(y)),
        "settled": n_settled,
        "coverage": round(n_settled / len(y), 4),
        "accuracy": round(right / max(1, n_settled), 4),
        "wrong_deletes": wrong_deletes,
        "missed_furniture": missed_furniture,
    }


def eval_api_model(name: str, rows: list[dict]) -> tuple[np.ndarray, dict]:
    print(f"Evaluating live API: {name} on {len(rows)} chunks...", flush=True)
    preds = np.full(len(rows), -1, dtype=np.int64)
    latencies: list[float] = []
    in_tok = 0
    out_tok = 0

    def _run(pair: tuple[int, dict]) -> tuple[int, int | None, float, int, int]:
        idx, r = pair
        p, ms, it, ot = call_openrouter(name, r)
        return idx, p, ms, it, ot

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for idx, p, ms, it, ot in pool.map(_run, enumerate(rows)):
            if p is not None:
                preds[idx] = p
                latencies.append(ms)
                in_tok += it
                out_tok += ot

    y = np.array([r["label"] for r in rows], dtype=np.int64)
    valid = preds >= 0
    m = eval_binary(y, preds, mask=valid)
    p_in, p_out = PRICING[name]
    cost_sample = (in_tok * p_in + out_tok * p_out) / 1_000_000.0
    cost_per_1m = cost_sample * (1_000_000.0 / max(1, int(valid.sum())))
    m.update(
        {
            "median_ms": round(float(np.median(latencies)), 1) if latencies else 0.0,
            "mean_ms": round(float(np.mean(latencies)), 1) if latencies else 0.0,
            "avg_in_tokens": round(in_tok / max(1, int(valid.sum())), 1),
            "avg_out_tokens": round(out_tok / max(1, int(valid.sum())), 1),
            "cost_per_1m_usd": round(cost_per_1m, 2),
        }
    )
    return preds, m


def main() -> None:
    rows = ensure_ground_truth()
    y = np.array([r["label"] for r in rows], dtype=np.int64)

    # 1. Regex/length heuristic
    t0 = time.perf_counter()
    h_pred = np.array([heuristic_predict(r) for r in rows], dtype=np.int64)
    h_ms = (time.perf_counter() - t0) * 1000.0 / len(rows)
    res_heur = {**eval_binary(y, h_pred), "mean_ms": round(h_ms, 3), "cost_per_1m_usd": 0.0}

    # 2. Small model (analystai-hq/chunk-furniture-mdeberta-v1 on CPU)
    probs, sm_ms = score_small_model(rows)
    sm_auc = round(float(roc_auc_score(y, probs)), 4)
    sm_50 = {
        **eval_binary(y, (probs >= 0.5).astype(np.int64)),
        "mean_ms": round(sm_ms, 1),
        "cost_per_1m_usd": 0.0,
    }
    m90 = (probs >= 0.90) | (probs <= 0.10)
    sm_90 = {
        **eval_binary(y, (probs >= 0.90).astype(np.int64), mask=m90),
        "mean_ms": round(sm_ms, 1),
        "cost_per_1m_usd": 0.0,
    }
    m95 = (probs >= 0.95) | (probs <= 0.05)
    sm_95 = {
        **eval_binary(y, (probs >= 0.95).astype(np.int64), mask=m95),
        "mean_ms": round(sm_ms, 1),
        "cost_per_1m_usd": 0.0,
    }

    # 3, 4 & 5. Live API LLMs (Dec 2026 fast tier across Anthropic, OpenAI, Google)
    haiku_preds, res_haiku = eval_api_model("anthropic/claude-haiku-5.5", rows)
    luna_preds, res_luna = eval_api_model("openai/gpt-6-luna", rows)
    gem_preds, res_gem = eval_api_model("google/gemini-3.5-flash-lite", rows)

    # 6. Hybrid cascade: small model @ 90/10 + claude-haiku-5.5 on escalated middle band
    hyb_pred = np.where(m90, (probs >= 0.90).astype(np.int64), np.where(haiku_preds >= 0, haiku_preds, 0))
    esc_frac = float((~m90).mean())
    res_hybrid = {
        **eval_binary(y, hyb_pred),
        "escalated_frac": round(esc_frac, 4),
        "mean_ms": round(sm_ms + esc_frac * res_haiku["mean_ms"], 1),
        "cost_per_1m_usd": round(esc_frac * res_haiku["cost_per_1m_usd"], 2),
    }

    out = {
        "dataset": {
            "n": len(rows),
            "sites": len({r["site"] for r in rows}),
            "furniture_rate": round(float(y.mean()), 4),
            "judge_model": JUDGE_MODEL,
        },
        "small_model_roc_auc": sm_auc,
        "systems": {
            "regex_heuristic": res_heur,
            "chunk_furniture_v1_all": sm_50,
            "chunk_furniture_v1_90_10": sm_90,
            "chunk_furniture_v1_95_05": sm_95,
            "claude_haiku_5_5": res_haiku,
            "gpt_6_luna": res_luna,
            "gemini_3_5_flash_lite": res_gem,
            "hybrid_cascade_90_10_plus_haiku_5_5": res_hybrid,
        },
    }
    RESULTS_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
