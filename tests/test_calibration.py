"""Tests for Temperature Scaling, ECE, and 3-way cascade metrics."""

from __future__ import annotations

import numpy as np
import pytest

from small_gate_kit.calibration import compute_ece, evaluate_cascade, fit_temperature, softmax_pos


def test_fit_temperature_improves_overconfident_logits():
    rng = np.random.default_rng(42)
    labels = rng.integers(0, 2, size=500)
    # Deliberately overconfident logits (scaled 3x too high)
    base = np.where(labels == 1, 1.2, -1.2) + rng.normal(0, 1.0, size=500)
    logits = np.column_stack([-base * 3.0, base * 3.0])

    raw_p = softmax_pos(logits, 1.0)
    temp = fit_temperature(logits, labels)
    cal_p = softmax_pos(logits, temp)

    assert temp > 1.5
    assert compute_ece(cal_p, labels) < compute_ece(raw_p, labels)


def test_evaluate_cascade_counts_settled_fn_and_fp():
    probs = np.array([0.98, 0.95, 0.50, 0.05, 0.02])
    labels = np.array([1, 0, 1, 0, 1])  # 0.95 is FP, 0.02 is FN, 0.50 escalates
    m = evaluate_cascade(probs, labels, high=0.90, low=0.10)

    assert m.total == 5
    assert m.settled == 4
    assert m.coverage == 0.8
    assert m.accuracy == 0.5
    assert m.false_positives == 1
    assert m.false_negatives == 1


def test_non_positive_temperature_raises():
    with pytest.raises(ValueError):
        softmax_pos(np.array([[0.0, 1.0]]), temperature=0.0)
