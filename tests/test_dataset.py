"""Tests for document-disjoint stratified splitting."""

from __future__ import annotations

import pytest

from small_gate_kit.dataset import load_jsonl, split_by_document, write_jsonl


def test_split_by_document_has_zero_doc_overlap_and_stratifies():
    rows = []
    for i in range(40):
        slice_name = "a" if i < 20 else "b"
        for page in range(3):
            rows.append({"doc_id": f"doc-{i}", "slice": slice_name, "text": f"p{page}", "prob": 0.9})

    splits = split_by_document(
        rows, group_key="doc_id", stratify_key="slice", val_frac=0.10, test_frac=0.10, seed=7
    )
    train_docs = {r["doc_id"] for r in splits["train"]}
    val_docs = {r["doc_id"] for r in splits["val"]}
    test_docs = {r["doc_id"] for r in splits["test"]}

    assert train_docs.isdisjoint(val_docs)
    assert train_docs.isdisjoint(test_docs)
    assert val_docs.isdisjoint(test_docs)
    assert len(train_docs) + len(val_docs) + len(test_docs) == 40
    assert {r["slice"] for r in splits["test"]} == {"a", "b"}
    assert {r["slice"] for r in splits["val"]} == {"a", "b"}


def test_invalid_fractions_raise():
    with pytest.raises(ValueError):
        split_by_document([], val_frac=0.6, test_frac=0.1)


def test_jsonl_roundtrip(tmp_path):
    p = tmp_path / "sample.jsonl"
    data = [{"doc_id": "1", "text": "hello", "prob": 0.8}, {"doc_id": "2", "text": "world", "prob": 0.1}]
    assert write_jsonl(p, data) == 2
    assert load_jsonl(p) == data
