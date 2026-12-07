"""Multi-model CPU FastAPI sidecar for calibrated 278M encoders.

Mounts one or more trained checkpoints via `MODELS_JSON` (or default `/model`), loads them once in
FP32 on CPU, and serves `/health`, `/score/{name}`, and `/score-batch/{name}` with calibrated
probabilities and 3-way cascade actions (`positive`, `negative`, `escalate`).
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Literal

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from small_gate_kit.calibration import softmax_pos

Action = Literal["positive", "negative", "escalate"]


class ScoreItem(BaseModel):
    text: str = Field(..., min_length=1, max_length=12000)


class ScoreRequest(ScoreItem):
    yes_min: float = 0.90
    no_max: float = 0.10


class BatchScoreRequest(BaseModel):
    items: list[ScoreItem] = Field(..., min_length=1, max_length=64)
    yes_min: float = 0.90
    no_max: float = 0.10


class ScoreResult(BaseModel):
    p: float
    action: Action
    ms: float
    model_version: str
    temperature: float


class _LoadedModel:
    def __init__(self, name: str, path: Path) -> None:
        self.name = name
        cal_path = path / "calibration.json"
        cal = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path.exists() else {}
        self.temperature = float(cal.get("temperature", 1.0))
        self.max_length = int(cal.get("max_length", 384))
        self.version = str(cal.get("version") or name)
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            path,
            dtype=torch.float32,
            local_files_only=True,
        ).eval()


def _load_registry() -> dict[str, _LoadedModel]:
    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "2")))
    raw = os.environ.get("MODELS_JSON", "").strip()
    mapping = json.loads(raw) if raw else {"default": os.environ.get("MODEL_DIR", "/model")}
    loaded: dict[str, _LoadedModel] = {}
    for name, dir_path in mapping.items():
        p = Path(dir_path)
        if p.exists() and (p / "model.safetensors").exists():
            loaded[name] = _LoadedModel(name, p)
    return loaded


_lock = threading.Lock()
_models = _load_registry()
app = FastAPI(title="small-gate-kit", version="0.1.0")


def _run_batch(name: str, items: list[ScoreItem], yes_min: float, no_max: float) -> list[ScoreResult]:
    entry = _models.get(name)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"model {name!r} is not loaded")
    t0 = time.perf_counter()
    enc = entry.tokenizer(
        [it.text for it in items],
        padding=True,
        truncation=True,
        max_length=entry.max_length,
        return_tensors="pt",
    )
    with _lock, torch.no_grad():
        logits = entry.model(**enc).logits.float().numpy()
    probs = softmax_pos(logits, entry.temperature).tolist()
    ms_each = round((time.perf_counter() - t0) * 1000.0 / len(items), 2)

    out: list[ScoreResult] = []
    for p in probs:
        action: Action = "positive" if p >= yes_min else ("negative" if p <= no_max else "escalate")
        out.append(
            ScoreResult(
                p=round(float(p), 4),
                action=action,
                ms=ms_each,
                model_version=entry.version,
                temperature=round(entry.temperature, 4),
            )
        )
    return out


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "ok": True,
        "models": {
            name: {"version": m.version, "temperature": round(m.temperature, 4), "max_length": m.max_length}
            for name, m in _models.items()
        },
    }


@app.post("/score/{name}", response_model=ScoreResult)
def score_one(name: str, req: ScoreRequest) -> ScoreResult:
    return _run_batch(name, [req], req.yes_min, req.no_max)[0]


@app.post("/score-batch/{name}", response_model=list[ScoreResult])
def score_many(name: str, req: BatchScoreRequest) -> list[ScoreResult]:
    return _run_batch(name, req.items, req.yes_min, req.no_max)
