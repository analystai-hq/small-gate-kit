"""small-gate-kit: calibrated 278M CPU encoders with 3-way cascades and live shadow auditing."""

from __future__ import annotations

from small_gate_kit.calibration import (
    CascadeMetrics,
    compute_ece,
    evaluate_cascade,
    fit_temperature,
    softmax_pos,
)
from small_gate_kit.client import GateClient, GateDecision

__all__ = [
    "CascadeMetrics",
    "GateClient",
    "GateDecision",
    "compute_ece",
    "evaluate_cascade",
    "fit_temperature",
    "softmax_pos",
]
