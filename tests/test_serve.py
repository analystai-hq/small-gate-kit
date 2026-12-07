"""Smoke tests for `small_gate_kit.serve` endpoints without requiring GPU/model weights."""

from __future__ import annotations

import importlib
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest


def test_serve_health_and_score_endpoints(monkeypatch):
    fastapi = pytest.importorskip("fastapi")
    testclient = pytest.importorskip("fastapi.testclient")
    _ = fastapi

    # Provide lightweight stub torch/transformers if not installed in dev-only CI
    if "torch" not in sys.modules:
        fake_torch = types.ModuleType("torch")
        fake_torch.float32 = "float32"
        fake_torch.set_num_threads = lambda _n: None

        class _NoGrad:
            def __enter__(self):
                return None

            def __exit__(self, *_a):
                return False

        fake_torch.no_grad = _NoGrad
        monkeypatch.setitem(sys.modules, "torch", fake_torch)

    if "transformers" not in sys.modules:
        fake_tf = types.ModuleType("transformers")
        fake_tf.AutoModelForSequenceClassification = object
        fake_tf.AutoTokenizer = object
        monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    serve = importlib.import_module("small_gate_kit.serve")

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def float(self):
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    class _FakeModel:
        def __call__(self, **_kwargs):
            # Logits strongly favoring class 1 (p > 0.99)
            return SimpleNamespace(logits=_FakeTensor(np.array([[-3.0, 3.0]], dtype=np.float32)))

    class _FakeEntry:
        name = "demo"
        version = "demo-v1"
        temperature = 1.0
        max_length = 384
        tokenizer = staticmethod(lambda texts, **_kw: {"input_ids": texts})
        model = _FakeModel()

    monkeypatch.setattr(serve, "_models", {"demo": _FakeEntry()})
    client = testclient.TestClient(serve.app)

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["models"]["demo"]["version"] == "demo-v1"

    r = client.post("/score/demo", json={"text": "Accept all cookies"})
    assert r.status_code == 200
    body = r.json()
    assert body["action"] == "positive"
    assert body["p"] > 0.99
    assert body["model_version"] == "demo-v1"

    missing = client.post("/score/does-not-exist", json={"text": "hello"})
    assert missing.status_code == 404
