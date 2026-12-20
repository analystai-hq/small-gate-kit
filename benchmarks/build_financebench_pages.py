"""Extract all pages from the 84 SEC 10-K/10-Q PDFs referenced in Patronus FinanceBench
(financebench_open_source.jsonl, 150 questions, 168 gold evidence pages) into a compact
JSONL.GZ for zero-shot page-gate benchmarking.

Verifies 0-indexed vs 1-indexed page alignment against FinanceBench's own
`evidence_text_full_page` before writing.
"""

from __future__ import annotations

import argparse
import gzip
import json
import subprocess
from collections import defaultdict
from pathlib import Path


def extract_pdf_pages(pdf_path: Path) -> list[str]:
    proc = subprocess.run(
        ["pdftotext", "-layout", str(pdf_path), "-"],
        capture_output=True,
        text=True,
        check=True,
    )
    pages = proc.stdout.split("\x0c")
    if pages and not pages[-1].strip():
        pages.pop()
    return pages


def token_overlap(a: str, b: str) -> float:
    sa = set(a.lower().split())
    sb = set(b.lower().split())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / min(len(sa), len(sb))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fb-dir", type=Path, required=True)
    ap.add_argument("--out-gz", type=Path, required=True)
    args = ap.parse_args()

    jsonl_path = args.fb_dir / "data" / "financebench_open_source.jsonl"
    pdf_dir = args.fb_dir / "pdfs"
    questions = [json.loads(line) for line in jsonl_path.open(encoding="utf-8") if line.strip()]

    doc_gold: dict[str, dict[int, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for q in questions:
        for ev in q.get("evidence", []):
            d = str(ev["doc_name"])
            pnum = int(ev["evidence_page_num"])
            doc_gold[d][pnum].append({
                "financebench_id": q["financebench_id"],
                "question_type": q.get("question_type", ""),
                "evidence_text_full_page": ev.get("evidence_text_full_page", ""),
            })

    docs = sorted(doc_gold.keys())
    total_pages = 0
    gold_pages_total = 0
    zero_idx_hits = 0
    one_idx_hits = 0
    records: list[dict] = []

    for doc in docs:
        pdf_path = pdf_dir / f"{doc}.pdf"
        pages = extract_pdf_pages(pdf_path)
        total_pages += len(pages)
        gmap = doc_gold[doc]
        for pnum, evs in gmap.items():
            ref_txt = evs[0]["evidence_text_full_page"]
            ov0 = token_overlap(pages[pnum], ref_txt) if 0 <= pnum < len(pages) else -1.0
            ov1 = token_overlap(pages[pnum - 1], ref_txt) if 0 <= pnum - 1 < len(pages) else -1.0
            if ov0 >= ov1:
                zero_idx_hits += 1
            else:
                one_idx_hits += 1

        for idx, text in enumerate(pages):
            is_gold = idx in gmap
            if is_gold:
                gold_pages_total += 1
            records.append({
                "doc_name": doc,
                "page_num": idx,
                "num_pages": len(pages),
                "is_gold": is_gold,
                "question_types": sorted({e["question_type"] for e in gmap[idx]}) if is_gold else [],
                "text": text,
            })

    print(
        f"Extracted {total_pages} pages across {len(docs)} SEC PDFs "
        f"({gold_pages_total} gold pages; alignment: 0-idx={zero_idx_hits}, 1-idx={one_idx_hits})",
        flush=True,
    )
    args.out_gz.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out_gz, "wt", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {args.out_gz}", flush=True)


if __name__ == "__main__":
    main()
