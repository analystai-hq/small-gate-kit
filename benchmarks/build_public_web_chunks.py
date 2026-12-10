"""Fetch public web pages and extract 500 realistic RAG chunks (furniture + content).

Uses only public government, academic, standards, and open-source documentation pages
(zero proprietary or customer data) so anyone can inspect or reproduce the benchmark.
"""

from __future__ import annotations

import hashlib
import html
import json
import random
import re
import urllib.request
from pathlib import Path

URLS: list[tuple[str, str]] = [
    ("federalreserve", "https://www.federalreserve.gov/monetarypolicy.htm"),
    ("federalreserve_about", "https://www.federalreserve.gov/aboutthefed.htm"),
    ("treasury", "https://home.treasury.gov/policy-issues"),
    ("bls", "https://www.bls.gov/cpi/"),
    ("census", "https://www.census.gov/topics/economy.html"),
    ("nist", "https://www.nist.gov/artificial-intelligence"),
    ("python_org", "https://www.python.org/about/"),
    ("python_docs", "https://docs.python.org/3/tutorial/index.html"),
    ("pytorch", "https://pytorch.org/features/"),
    ("huggingface", "https://huggingface.co/docs/transformers/index"),
    ("wiki_pe", "https://en.wikipedia.org/wiki/Private_equity"),
    ("wiki_reit", "https://en.wikipedia.org/wiki/Real_estate_investment_trust"),
    ("wiki_infra", "https://en.wikipedia.org/wiki/Infrastructure"),
    ("wiki_pension", "https://en.wikipedia.org/wiki/Pension_fund"),
    ("mit", "https://www.mit.edu/research/"),
    ("stanford", "https://www.stanford.edu/research/"),
    ("worldbank", "https://www.worldbank.org/en/topic/infrastructure"),
    ("imf", "https://www.imf.org/en/About"),
    ("oecd", "https://www.oecd.org/en/topics/economy.html"),
    ("w3c", "https://www.w3.org/standards/"),
    ("ietf", "https://www.ietf.org/about/"),
    ("apache", "https://www.apache.org/foundation/"),
    ("mozilla", "https://developer.mozilla.org/en-US/docs/Web/HTTP"),
    ("arxiv", "https://info.arxiv.org/about/index.html"),
    ("github_about", "https://github.com/about"),
]

_SCRIPT_STYLE_RE = re.compile(r"(?is)<(script|style|noscript|svg|template)\b[^>]*>.*?</\1>")
_TITLE_RE = re.compile(r"(?is)<title[^>]*>(.*?)</title>")
_BLOCK_SPLIT_RE = re.compile(
    r"(?i)</?(?:p|div|li|section|article|header|footer|nav|aside|h[1-6]|tr|blockquote|dd|dt)\b[^>]*>"
)
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_BENCHMARK_SIZE = 500


def fetch_html(url: str) -> str | None:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "small-gate-kit-benchmark/1.0 (+https://github.com/analystai-hq/small-gate-kit)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read()
            return raw.decode("utf-8", errors="replace")
    except Exception as exc:
        print(f"SKIP {url}: {type(exc).__name__}")
        return None


def extract_chunks(url: str, site: str, raw_html: str) -> list[dict]:
    m = _TITLE_RE.search(raw_html)
    title = _WS_RE.sub(" ", html.unescape(_TAG_RE.sub(" ", m.group(1)))).strip() if m else site
    cleaned = _SCRIPT_STYLE_RE.sub("\n", raw_html)
    parts = _BLOCK_SPLIT_RE.split(cleaned)

    raw_blocks: list[str] = []
    for part in parts:
        txt = _WS_RE.sub(" ", html.unescape(_TAG_RE.sub(" ", part))).strip()
        if len(txt) >= 18:
            raw_blocks.append(txt)

    chunks: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for blk in raw_blocks:
        if len(blk) >= 140:
            if buf:
                joined = "\n".join(buf)
                if len(joined) >= 25:
                    chunks.append(joined)
                buf, buf_len = [], 0
            chunks.append(blk[:1000])  # truncation-ok: matches chunk-furniture 1000-char passage cap
        else:
            buf.append(blk)
            buf_len += len(blk)
            if buf_len >= 180 or len(buf) >= 4:
                chunks.append("\n".join(buf)[:1000])  # truncation-ok: matches 1000-char passage cap
                buf, buf_len = [], 0
    if buf:
        joined = "\n".join(buf)[:1000]  # truncation-ok: matches 1000-char passage cap
        if len(joined) >= 25:
            chunks.append(joined)

    seen: set[str] = set()
    out: list[dict] = []
    for i, text in enumerate(chunks):
        h = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]  # truncation-ok: short dedup hash
        if h in seen:
            continue
        seen.add(h)
        out.append(
            {
                "id": f"{site}_{i:04d}_{h[:6]}",  # truncation-ok: short id suffix
                "site": site,
                "url": url,
                "title": title[:300],  # truncation-ok: matches chunk-furniture 300-char title cap
                "text": text,
            }
        )
    return out


def main() -> None:
    rng = random.Random(42)
    all_by_site: dict[str, list[dict]] = {}
    for site, url in URLS:
        page = fetch_html(url)
        if not page:
            continue
        chunks = extract_chunks(url, site, page)
        if chunks:
            all_by_site[site] = chunks
            print(f"OK {site:22s}: {len(chunks):4d} chunks")

    sampled: list[dict] = []
    for _site, chunks in sorted(all_by_site.items()):
        short = [c for c in chunks if len(c["text"]) < 240]
        long = [c for c in chunks if len(c["text"]) >= 240]
        rng.shuffle(short)
        rng.shuffle(long)
        take = short[:18] + long[:18]  # truncation-ok: per-site cap for balanced 500-chunk sample
        sampled.extend(take)

    rng.shuffle(sampled)
    final = sampled[:_BENCHMARK_SIZE]  # truncation-ok: fixed 500-chunk benchmark sample
    out_path = Path(__file__).resolve().parent / "public_web_chunks_raw_500.jsonl"
    with out_path.open("w", encoding="utf-8") as fh:
        for row in final:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"WROTE {len(final)} chunks from {len({r['site'] for r in final})} public sites -> {out_path}")


if __name__ == "__main__":
    main()
