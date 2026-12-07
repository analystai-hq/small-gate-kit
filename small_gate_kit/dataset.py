"""Document-disjoint stratified dataset splitting (zero document leakage across train/val/test)."""

from __future__ import annotations

import gzip
import json
import random
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any


def split_by_document(
    rows: Iterable[dict[str, Any]],
    *,
    group_key: str = "doc_id",
    stratify_key: str | None = None,
    val_frac: float = 0.10,
    test_frac: float = 0.10,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Split rows into train/val/test so no `group_key` (e.g. `doc_id`) appears in more than one split."""
    if not (0.0 <= val_frac < 0.5 and 0.0 <= test_frac < 0.5 and val_frac + test_frac < 0.9):
        raise ValueError("val_frac and test_frac must be in [0, 0.5) and sum to < 0.9")

    buckets: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        gid = str(row[group_key])
        stratum = str(row.get(stratify_key, "default")) if stratify_key else "default"
        buckets[stratum][gid].append(row)

    rng = random.Random(seed)
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    seen_groups: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}

    for stratum in sorted(buckets.keys()):
        doc_map = buckets[stratum]
        group_ids = sorted(doc_map.keys())
        rng.shuffle(group_ids)
        n = len(group_ids)
        n_test = max(1, int(round(n * test_frac))) if (test_frac > 0 and n >= 10) else 0
        n_val = max(1, int(round(n * val_frac))) if (val_frac > 0 and n >= 10) else 0
        test_ids = set(group_ids[:n_test])
        val_ids = set(group_ids[n_test : n_test + n_val])

        for gid, items in doc_map.items():
            target = "test" if gid in test_ids else ("val" if gid in val_ids else "train")
            splits[target].extend(items)
            seen_groups[target].add(gid)

    assert seen_groups["train"].isdisjoint(seen_groups["val"]), "group leakage between train and val"
    assert seen_groups["train"].isdisjoint(seen_groups["test"]), "group leakage between train and test"
    assert seen_groups["val"].isdisjoint(seen_groups["test"]), "group leakage between val and test"

    for items in splits.values():
        rng.shuffle(items)
    return splits


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count
