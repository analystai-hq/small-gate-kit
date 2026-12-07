"""Fail-open HTTP client with a 5-failure / 60s circuit breaker for 3-way cascade gates."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Literal

import httpx

logger = logging.getLogger(__name__)

Action = Literal["positive", "negative", "escalate"]


@dataclass(frozen=True)
class GateDecision:
    probability: float
    action: Action
    model_version: str
    ms: float | None = None

    @property
    def settled(self) -> bool:
        return self.action in {"positive", "negative"}

    @property
    def verdict(self) -> bool | None:
        if self.action == "positive":
            return True
        if self.action == "negative":
            return False
        return None


class GateClient:
    """Fail-open sidecar client: returns `None` on timeout, HTTP error, or open circuit breaker."""

    def __init__(
        self,
        base_url: str,
        *,
        endpoint: str = "/score",
        yes_min: float = 0.90,
        no_max: float = 0.10,
        timeout_s: float = 5.0,
        breaker_threshold: int = 5,
        breaker_cooldown_s: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.url = f"{base_url.rstrip('/')}/{endpoint.lstrip('/')}"
        self.yes_min = yes_min
        self.no_max = no_max
        self.timeout_s = timeout_s
        self.breaker_threshold = breaker_threshold
        self.breaker_cooldown_s = breaker_cooldown_s
        self._transport = transport
        self._lock = threading.Lock()
        self._failures = 0
        self._cooldown_until = 0.0

    def _in_cooldown(self) -> bool:
        with self._lock:
            return time.monotonic() < self._cooldown_until

    def _record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._cooldown_until = 0.0

    def _record_failure(self) -> None:
        with self._lock:
            self._failures += 1
            if self._failures >= self.breaker_threshold:
                self._cooldown_until = time.monotonic() + self.breaker_cooldown_s
                logger.warning(
                    "small-gate-kit circuit breaker opened after %d failures (cooldown %.0fs)",
                    self._failures,
                    self.breaker_cooldown_s,
                )

    def score(self, payload: dict[str, Any]) -> GateDecision | None:
        """Score one item. Returns `None` if breaker is open or sidecar is unreachable (fail-open)."""
        if self._in_cooldown():
            return None
        body = {**payload, "yes_min": self.yes_min, "no_max": self.no_max}
        try:
            with httpx.Client(timeout=self.timeout_s, transport=self._transport) as client:
                resp = client.post(self.url, json=body)
                resp.raise_for_status()
                data = resp.json()
        except (httpx.HTTPError, ValueError, TypeError) as exc:
            self._record_failure()
            logger.warning("small-gate-kit %s unavailable (%s); escalating", self.url, type(exc).__name__)
            return None

        self._record_success()
        raw_p = data.get("p")
        if not isinstance(raw_p, int | float):
            return None
        p = float(raw_p)
        action: Action = "positive" if p >= self.yes_min else ("negative" if p <= self.no_max else "escalate")
        raw_ms = data.get("ms")
        return GateDecision(
            probability=p,
            action=action,
            model_version=str(data.get("model_version") or "unknown"),
            ms=float(raw_ms) if isinstance(raw_ms, int | float) else None,
        )
