"""SQLite live shadow auditor: records student vs teacher on unseen post-cutoff production traffic."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from small_gate_kit.calibration import CascadeMetrics, evaluate_cascade


class ShadowLedger:
    """Idempotent SQLite ledger comparing a local student model against a cloud teacher."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS shadow_events (
                item_key TEXT PRIMARY KEY,
                slice_name TEXT NOT NULL,
                teacher_p REAL NOT NULL,
                teacher_label INTEGER NOT NULL,
                student_p REAL NOT NULL,
                ms REAL NOT NULL,
                scored_at TEXT NOT NULL
            )
            """
        )
        self.conn.commit()

    def seen_keys(self) -> set[str]:
        return {row[0] for row in self.conn.execute("SELECT item_key FROM shadow_events")}

    def record(
        self,
        *,
        item_key: str,
        teacher_p: float,
        student_p: float,
        ms: float = 0.0,
        slice_name: str = "default",
    ) -> bool:
        cur = self.conn.execute(
            """
            INSERT OR IGNORE INTO shadow_events
            (item_key, slice_name, teacher_p, teacher_label, student_p, ms, scored_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                item_key,
                slice_name,
                float(teacher_p),
                1 if float(teacher_p) >= 0.5 else 0,
                float(student_p),
                float(ms),
                datetime.now(UTC).isoformat(),
            ),
        )
        self.conn.commit()
        return cur.rowcount > 0

    def scorecard(
        self,
        *,
        high: float = 0.90,
        low: float = 0.10,
        slice_name: str | None = None,
    ) -> CascadeMetrics:
        if slice_name is None:
            rows = self.conn.execute("SELECT student_p, teacher_label FROM shadow_events").fetchall()
        else:
            rows = self.conn.execute(
                "SELECT student_p, teacher_label FROM shadow_events WHERE slice_name = ?",
                (slice_name,),
            ).fetchall()
        if not rows:
            return CascadeMetrics(high, low, 0, 0, 0.0, 0.0, 0, 0)
        probs = np.array([r[0] for r in rows], dtype=np.float64)
        labels = np.array([r[1] for r in rows], dtype=np.int32)
        return evaluate_cascade(probs, labels, high=high, low=low)

    def close(self) -> None:
        self.conn.close()
