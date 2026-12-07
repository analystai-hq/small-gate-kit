"""Tests for idempotent SQLite ShadowLedger."""

from __future__ import annotations

from small_gate_kit.shadow import ShadowLedger


def test_shadow_ledger_dedups_and_computes_scorecard(tmp_path):
    ledger = ShadowLedger(tmp_path / "shadow.db")
    assert ledger.record(item_key="doc1:1", teacher_p=0.95, student_p=0.97, slice_name="web") is True
    assert ledger.record(item_key="doc1:1", teacher_p=0.95, student_p=0.97, slice_name="web") is False
    assert ledger.record(item_key="doc1:2", teacher_p=0.05, student_p=0.02, slice_name="web") is True
    assert ledger.record(item_key="doc1:3", teacher_p=0.80, student_p=0.50, slice_name="pdf") is True

    assert ledger.seen_keys() == {"doc1:1", "doc1:2", "doc1:3"}

    overall = ledger.scorecard(high=0.90, low=0.10)
    assert overall.total == 3
    assert overall.settled == 2
    assert overall.accuracy == 1.0
    assert overall.false_negatives == 0
    assert overall.false_positives == 0

    web_only = ledger.scorecard(high=0.90, low=0.10, slice_name="web")
    assert web_only.total == 2
    assert web_only.settled == 2
    ledger.close()
