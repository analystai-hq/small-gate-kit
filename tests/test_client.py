"""Tests for fail-open GateClient and 5-failure circuit breaker."""

from __future__ import annotations

import httpx

from small_gate_kit.client import GateClient


def _mock(p: float) -> httpx.MockTransport:
    def _handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"p": p, "ms": 12.5, "model_version": "test-v1"})

    return httpx.MockTransport(_handler)


def test_three_way_cascade_actions():
    c_pos = GateClient("http://svc", transport=_mock(0.96), yes_min=0.90, no_max=0.10)
    d_pos = c_pos.score({"text": "hello"})
    assert d_pos is not None and d_pos.settled and d_pos.verdict is True

    c_neg = GateClient("http://svc", transport=_mock(0.03), yes_min=0.90, no_max=0.10)
    d_neg = c_neg.score({"text": "hello"})
    assert d_neg is not None and d_neg.settled and d_neg.verdict is False

    c_mid = GateClient("http://svc", transport=_mock(0.45), yes_min=0.90, no_max=0.10)
    d_mid = c_mid.score({"text": "hello"})
    assert d_mid is not None and not d_mid.settled and d_mid.verdict is None


def test_circuit_breaker_opens_after_threshold_and_skips_http():
    calls = 0

    def _fail(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ConnectError("down")

    client = GateClient(
        "http://svc",
        transport=httpx.MockTransport(_fail),
        breaker_threshold=3,
        breaker_cooldown_s=60.0,
    )
    for _ in range(5):
        assert client.score({"text": "x"}) is None

    # Only 3 HTTP attempts made; calls 4 and 5 short-circuited while breaker is open
    assert calls == 3
