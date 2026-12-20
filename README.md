# small-gate-kit

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](pyproject.toml)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-chunk--furniture--mdeberta--v1-yellow)](https://huggingface.co/analystai-hq/chunk-furniture-mdeberta-v1)

**Distill high-volume LLM gates and cloud decision APIs into calibrated 278M CPU encoders (`mDeBERTa-v3-base`) with 3-way cascades, circuit breakers, and live shadow auditing.**

Built by [AnalystAI](https://analystai.ai) with [ANA Studio](https://anastudio.co). Companion model on Hugging Face: **[`analystai-hq/chunk-furniture-mdeberta-v1`](https://huggingface.co/analystai-hq/chunk-furniture-mdeberta-v1)** (RAG boilerplate vs content filter: `0.9921` locked-test ROC-AUC, `98.75%` live unseen-data accuracy at `0.90/0.10` with **0 wrong deletes** across 1,500 live chunks).

![Live Shadow Audit — 1,500 unseen chunks](docs/images/live_shadow_audit_1500.png)

## Why This Exists (Even Dedicated Decision APIs Tax You at Scale)

Production AI pipelines spend most of their calls on repetitive sorting and gating ("is this chunk boilerplate?", "is this page worth OCR?", "does this document match this entity?").

Teams often assume cheap fast LLMs ($0.10/M) or dedicated cloud decision APIs (`gemini-decision-1`, `pplx-decider`) solve this. At scale, three hidden taxes still hit you:
- **Per-call spend adds up fast:** Across 427k live production calls in 30 days, even dedicated decision APIs cost **$49.52–$135.64 per 1M calls** (`pplx-decider` and `gemini-decision-1`), while fast chat LLMs cost **$23–$64 per 1M chunks** on web RAG text. Multiply across 8–10 pipeline gates and repetitive sorting becomes a recurring $500–$3,000/mo bill.
- **Latency and ceilings:** Cloud decision APIs take **250–450 ms** over the network and hit daily budget ceilings or prepayment cutoffs; fast chat LLMs take **1,000–2,000 ms** and return silent empty replies under load.
- **The DIY Teacher-to-Student loop:** Use a cloud decision API or frontier LLM as your **teacher** to log your first 5k–15k soft probabilities, then distill a calibrated 278M CPU encoder in an afternoon with this kit.

A 278M encoder does **not** need 100% accuracy to replace those calls. Using a **3-way cascade**:
- **`p >= 0.90`** -> settle positive locally on CPU ($0, ~51 ms)
- **`p <= 0.10`** -> settle negative locally on CPU ($0, ~51 ms)
- **`0.10 < p < 0.90`** -> **escalate** the uncertain middle band to your cloud LLM or decision API

In production, we run **7 active calibrated 278M models inside one CPU Docker container** covering 265k+ monthly decisions on a flat ~$20/mo CPU footprint — zero rate limits, zero daily ceilings, and zero data leaving the box.

![Observed 30-day Decision API vs CPU Cost at Scale](docs/images/decision_api_cost_at_scale.png)

> **When to use this vs `trafilatura` / regex:** For stripping raw English HTML alone, use `trafilatura`. `chunk-furniture-mdeberta-v1` runs on **plain text chunks** from any source (PDFs, OCR, Word docs, messy post-extraction web chunks, multilingual sites) with a calibrated safety net (`0` wrong deletes), and serves as a zero-client-data blueprint for distilling any semantic gate in your pipeline.

```
Incoming text ──▶ 278M CPU encoder + Temperature Scaling (T)
                     ├── p >= high  ──▶ settle positive ($0)
                     ├── p <= low   ──▶ settle negative ($0)
                     └── middle     ──▶ escalate to cloud LLM (+ log for v2!)
```

## Public Out-of-Domain Benchmark (`chunk-furniture-mdeberta-v1`)

Reproducible head-to-head on **353 public web RAG chunks** from 16 public government, academic, and open-source sites (`python.org`, `pytorch.org`, `huggingface.co`, `wikipedia`, `mit.edu`, `stanford.edu`, `worldbank.org`, `imf.org`, `w3c.org`, `ietf.org`, `apache.org`, `mozilla.org`, `github.com`; zero proprietary data), graded against an independent **`anthropic/claude-sonnet-5.5`** frontier judge (`48.7%` furniture). Dataset and script live in [`benchmarks/`](benchmarks/).

| System | Coverage | Accuracy | Wrong Deletes | Mean Latency | Cost / 1M Chunks |
|---|---:|---:|---:|---:|---:|
| Regex / length heuristic | 100.0% | 78.19% | 7 | 0.03 ms | $0.00 |
| **`chunk-furniture-v1` (278M CPU, `50/50`)** | 100.0% | 79.89% | 2 | **51.0 ms** | **$0.00** |
| **`chunk-furniture-v1` (`90/10` settled band)** | **77.6%** | **85.04%** | **0** | **51.0 ms** | **$0.00** |
| **`chunk-furniture-v1` (`95/05` settled band)** | **68.6%** | **87.60%** | **0** | **51.0 ms** | **$0.00** |
| `openai/gpt-6-luna` (live API, `reasoning=none`) | 100.0% | 86.69% | 2 | 1,993.9 ms | $22.75 |
| `anthropic/claude-haiku-5.5` (live API)* | 92.6% | 96.33% | 8 | 1,061.1 ms | $36.23 |
| `google/gemini-3.5-flash-lite` (live API) | 100.0% | 93.77% | 11 | 1,179.7 ms | $63.59 |
| **Hybrid (`v1 @ 90/10` + `claude-haiku-5.5` on 22.4%)** | 100.0% | 85.27% | **4** | 288.5 ms | **$8.11 (-77.6%)** |

*\*`claude-haiku-5.5` shares the same lab family as the `claude-sonnet-5.5` judge and returned 26 empty replies (`327/353` settled) on OpenRouter.*

Even **zero-shot out-of-domain** (ROC-AUC **`0.9664`** vs `0.9921` in-domain), the calibrated `90/10` and `95/05` bands achieve **0 wrong deletes** (vs `2`, `8`, and `11` for GPT-6 Luna, Claude Haiku 5.5, and Gemini 3.5 Flash-Lite), beat `gpt-6-luna` on accuracy (`87.60%` vs `86.69%`), run **21x–39x faster** on CPU at $0 marginal cost, and cut Haiku spend by **77.6%** in hybrid cascade mode. Reproduce with:

```bash
OPENROUTER_API_KEY=... python benchmarks/run_furniture_benchmark.py
```

### Independent Public Benchmark: ScrapingHub (Zyte) Article Extraction (`181` Pages)

Zero-shot evaluation (no fine-tuning, no HTML DOM tags) on the [ScrapingHub Article Extraction Benchmark](https://github.com/scrapinghub/article-extraction-benchmark) (`181` real public web pages, `2,697` plain-text chunks), scored with ScrapingHub's official 4-gram shingle evaluator (`benchmarks/eval_scrapinghub.py`, `22.8 ms/chunk` on M2 Pro):

| Method | Uses HTML DOM? | F1 | Precision | Recall |
|---|---|---:|---:|---:|
| Raw plain-text chunks (no gate) | No | 0.669 | 0.506 | 0.986 |
| `beautifulsoup` (plain text) | No | 0.665 | 0.500 | 0.994 |
| **`chunk-furniture-v1` (`p < 0.90`, conservative)** | **No (text only)** | **0.850** | **0.769** | **0.951** |
| **`chunk-furniture-v1` (`p < 0.50`)** | **No (text only)** | **0.855** | **0.823** | **0.891** |
| `boilerpipe` (DOM) | Yes | 0.860 | 0.850 | 0.870 |
| `readability` (DOM) | Yes | 0.922 | 0.913 | 0.932 |
| `trafilatura` (DOM) | Yes | 0.958 | 0.938 | 0.978 |

**Honest takeaway:** If you still have raw HTML for a standard news article, DOM extractors like `trafilatura` (`0.958` F1) win. Once HTML is already gone (Firecrawl/Jina Markdown, Playwright `innerText`, PDF-to-text, or existing vector-DB chunks), DOM extractors cannot run. On plain text alone, `chunk-furniture-mdeberta-v1` lifts F1 by **`+18.6` points (`0.669 -> 0.855`)**, settles **`89.7%`** of chunks at `90/10`, and keeps **`95.1%` recall** at the conservative `p < 0.90` threshold.

## Public Benchmark #2: SEC 10-K Page Gate (`finpdf-sec-page-gate-v1`) on Patronus FinanceBench

Companion model on Hugging Face: **[`analystai-hq/finpdf-sec-page-gate-v1`](https://huggingface.co/analystai-hq/finpdf-sec-page-gate-v1)** (`0.9842` company-disjoint locked-test ROC-AUC, `74.2% @ 100.00%` at `95/05`, `0` fp / `0` fn; trained in `22.5 min` on a laptop RTX 3050 for ~$0.65 in teacher API calls).

Zero-shot evaluation (`benchmarks/build_financebench_pages.py` + `benchmarks/eval_financebench.py`) across **all `12,013` pages of all `84` public SEC 10-K/10-Q/8-K PDFs** in [Patronus FinanceBench](https://github.com/patronus-ai/financebench) (**33 completely unseen S&P 500 companies**, `0` company overlap and `0` document overlap with training), compared honestly against a number-density + financial-keyword regex baseline:

| Method / Threshold | Pages Skipped (`12,013` total) | Overall Gold Recall (`n=168`)* | Financial Metrics Recall (`n=69`) | Novel QA (`n=46`) | Qualitative Prose (`n=57`) |
|---|---:|---:|---:|---:|---:|
| Regex baseline (`score < 10`) | `6,175` (51.4%) | 149 / 168 (88.7%) | 69 / 69 (100.0%) | - | - |
| **`finpdf-sec-page-gate-v1` (`p < 0.05`)** | `6,189` (**51.5%**) | **151 / 168 (89.9%)** | **69 / 69 (100.0%)** | 41 / 46 (89.1%) | 44 / 57 (77.2%) |
| **`finpdf-sec-page-gate-v1` (`p < 0.10`)** | `6,548` (**54.5%**) | 146 / 168 (86.9%) | **69 / 69 (100.0%)** | 38 / 46 (82.6%) | 42 / 57 (73.7%) |
| Regex baseline (`score < 20`) | `7,446` (62.0%) | 140 / 168 (83.3%) | 69 / 69 (100.0%) | - | - |
| **`finpdf-sec-page-gate-v1` (`p < 0.50`)** | `7,665` (**63.8%**) | 139 / 168 (82.7%) | **69 / 69 (100.0%)** | 34 / 46 (73.9%) | 39 / 57 (68.4%) |

*\*Four gold pages serve as evidence for questions of multiple types, so sub-category counts (`69 + 46 + 57 = 172`) sum to more than `168` unique gold pages.*

**Honest takeaway:** On clean English SEC 10-Ks, a strong number-density + keyword regex already achieves `69/69 (100%)` metrics recall at `51% to 62%` skip (`finpdf-sec-page-gate-v1` edges it out by `+1.2%` overall recall at `51.5%` skip). If you only triage English 10-Ks with a hard binary rule, start with a regex. Where a calibrated 278M `mDeBERTa-v3` gate earns its keep is: (1) **calibrated probabilities + 3-way cascades** (`yes / no / escalate`) instead of arbitrary heuristic scores, (2) **multilingual / non-USD filings**, and (3) **semantic domain-specific triage** (separating specific financial table types where regex sees identical numbers).

## What's Inside

| Module | Purpose |
|---|---|
| `small_gate_kit.dataset` | Document-disjoint stratified splitting with explicit zero-leakage assertions |
| `small_gate_kit.train` | Soft-KL distillation on `mDeBERTa-v3-base` (FP32 safe, gradient checkpointing, MPS/CUDA/CPU) |
| `small_gate_kit.calibration` | Held-out Temperature Scaling (NLL minimization), ECE, Brier, and 3-way cascade metrics |
| `small_gate_kit.serve` | Hardened multi-model CPU FastAPI sidecar (`Dockerfile` + `compose.yml`) |
| `small_gate_kit.client` | Fail-open Python client with a 5-failure / 60s circuit breaker |
| `small_gate_kit.shadow` | Idempotent SQLite live shadow auditor for unseen post-export production traffic |

## Quickstart

```bash
pip install -e ".[train]"
python examples/quickstart_furniture.py
```

### Train your own calibrated gate
Prepare `raw.jsonl` with `{"doc_id": "...", "text": "...", "prob": 0.93}` (continuous teacher probabilities from your LLM logs — Soft-KL distillation produces much better calibration than hard 0/1 labels):

```python
from pathlib import Path
from small_gate_kit.dataset import load_jsonl, split_by_document, write_jsonl

rows = load_jsonl(Path("raw.jsonl"))
splits = split_by_document(rows, group_key="doc_id", val_frac=0.10, test_frac=0.10, seed=42)
for name, items in splits.items():
    write_jsonl(Path(f"data/{name}.jsonl"), items)
```

```bash
python -m small_gate_kit.train --data-dir data --out-dir runs/v1 --epochs 2 --max-length 384
```

### Call from your app (fail-open + circuit breaker)

```python
from small_gate_kit import GateClient

gate = GateClient("http://127.0.0.1:8190", endpoint="/score/furniture", yes_min=0.90, no_max=0.10)
decision = gate.score({"text": "TITLE: Report\n\nPASSAGE:\nCookie Policy..."})

if decision is not None and decision.settled:
    use_local_verdict(decision.verdict)  # $0 CPU verdict
else:
    call_cloud_llm(...)                  # uncertain middle band or sidecar unavailable
```

## Hard-Won Production Rules (What Works and What Fails)

1. **Always load `mDeBERTa-v3-base` in FP32 (`dtype=torch.float32`):** DeBERTa-v3 overflows FP16 on backward passes and produces `NaN` loss. Do not INT8-quantize it either (severe accuracy drop).
2. **Always split by `doc_id` (never random row split):** Splitting chunks/pages of the same document across train and test inflates AUC artificially.
3. **Know when NOT to distill into a 278M encoder:**
   - **Multi-page context (`>512` tokens):** If the teacher reads 2–4 prior pages to judge scope, a 384-token encoder literally cannot see the evidence.
   - **Adversarial entity disambiguation:** When wrong examples share the same keywords, numbers, and geography as right examples (e.g., zero-tolerance source verification), a 278M encoder will over-accept look-alikes. Keep those on larger LLMs.
4. **Always run post-cutoff shadow mode before activating:** Only score production traffic created *after* your training export timestamp so your live shadow scorecard measures true generalization.

## Running Tests

```bash
pip install -e ".[dev]"
ruff check small_gate_kit tests examples
pytest -q
```

## License

MIT
