"""Temperature scaling, calibration diagnostics (ECE/Brier), and 3-way cascade evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CascadeMetrics:
    high_threshold: float
    low_threshold: float
    total: int
    settled: int
    coverage: float
    accuracy: float
    false_negatives: int
    false_positives: int


def softmax_pos(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Compute P(y=1) from 2-column logits with temperature scaling."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    ex = np.exp(shifted)
    return (ex[:, 1] / np.sum(ex, axis=1)).astype(np.float64)


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) over `n_bins` equal-width confidence bins."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if len(p) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(p)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (p >= lo) & (p < hi if i < n_bins - 1 else p <= hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(float(np.mean(p[mask])) - float(np.mean(y[mask])))
    return float(ece)


def fit_temperature(
    logits: np.ndarray, labels: np.ndarray, *, bounds: tuple[float, float] = (0.15, 5.0)
) -> float:
    """Fit a single scalar temperature T > 0 minimizing binary NLL on a held-out validation set."""
    from scipy.optimize import minimize_scalar

    y = np.asarray(labels, dtype=np.float64)

    def nll(temp: float) -> float:
        p = np.clip(softmax_pos(logits, temp), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    res = minimize_scalar(nll, bounds=bounds, method="bounded")
    return float(res.x)


def evaluate_cascade(
    probs: np.ndarray,
    labels: np.ndarray,
    *,
    high: float = 0.90,
    low: float = 0.10,
) -> CascadeMetrics:
    """Evaluate a 3-way cascade: auto-yes (>= high), auto-no (<= low), escalate (middle band)."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int32)
    auto_pos = p >= high
    auto_neg = p <= low
    settled_mask = auto_pos | auto_neg
    n = len(y)
    n_settled = int(np.sum(settled_mask))
    if n_settled == 0:
        return CascadeMetrics(high, low, n, 0, 0.0, 0.0, 0, 0)
    preds = auto_pos[settled_mask].astype(np.int32)
    truth = y[settled_mask]
    acc = float(np.mean(preds == truth))
    fn = int(np.sum(auto_neg & (y == 1)))
    fp = int(np.sum(auto_pos & (y == 0)))
    return CascadeMetrics(
        high_threshold=high,
        low_threshold=low,
        total=n,
        settled=n_settled,
        coverage=round(n_settled / max(1, n), 4),
        accuracy=round(acc, 4),
        false_negatives=fn,
        false_positives=fp,
    )
