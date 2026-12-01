"""SQLite persistence for tuning observations and threshold history.

Uses its OWN connection (+ lock) to the same database file, so it never
touches the shared connection from app/db/connection.py. New tables are
created with IF NOT EXISTS, so the schema_meta version check is unaffected.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone

from .optimizer import Obs

SCHEMA = """
CREATE TABLE IF NOT EXISTS tuning_observations (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    ts             TEXT    NOT NULL,
    request_id     TEXT    UNIQUE,
    similarity     REAL    NOT NULL,
    ok             INTEGER NOT NULL,          -- 1 = cached answer acceptable, 0 = wrong hit
    source         TEXT    NOT NULL,          -- verifier | judge | user | offline
    propensity     REAL    NOT NULL DEFAULT 1.0,   -- probability this case was sampled for labelling
    risk_flags     INTEGER NOT NULL DEFAULT 0,
    verifier_score REAL
);
CREATE INDEX IF NOT EXISTS idx_tuning_obs_sim ON tuning_observations(similarity);

CREATE TABLE IF NOT EXISTS threshold_history (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    ts         TEXT    NOT NULL,
    t_low      REAL    NOT NULL,
    t_high     REAL    NOT NULL,
    mode       TEXT    NOT NULL,
    reason     TEXT    NOT NULL,
    stats_json TEXT,
    applied    INTEGER NOT NULL
);
"""

# How much a label from each source is trusted relative to a human/judge label.
SOURCE_CONFIDENCE = {"judge": 1.0, "user": 1.0, "offline": 1.0, "verifier": 0.6}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class TuningStore:
    def __init__(self, db_path: str):
        self._lock = threading.RLock()
        self._db = sqlite3.connect(db_path, check_same_thread=False, timeout=5)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA busy_timeout=5000")
        self._db.executescript(SCHEMA)
        self._db.commit()

    # ── observations ─────────────────────────────────────────────────
    def add_observation(self, similarity: float, ok: bool, source: str, propensity: float = 1.0,
                        request_id: str | None = None, risk_flags: int = 0,
                        verifier_score: float | None = None) -> None:
        with self._lock:
            self._db.execute(
                "INSERT OR IGNORE INTO tuning_observations "
                "(ts, request_id, similarity, ok, source, propensity, risk_flags, verifier_score) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (_now(), request_id, float(similarity), int(ok), source,
                 max(float(propensity), 1e-6), int(risk_flags), verifier_score))
            self._db.commit()

    def observations(self, limit: int = 3000, max_flags: int | None = None) -> list[Obs]:
        """Most recent `limit` observations as weighted Obs (recency window = drift handling)."""
        q = "SELECT similarity, ok, source, propensity FROM tuning_observations"
        args: list = []
        if max_flags is not None:
            q += " WHERE risk_flags <= ?"
            args.append(max_flags)
        q += " ORDER BY id DESC LIMIT ?"
        args.append(limit)
        with self._lock:
            rows = self._db.execute(q, args).fetchall()
        return [Obs(sim, bool(ok), SOURCE_CONFIDENCE.get(src, 0.5) / prop) for sim, ok, src, prop in rows]

    def max_id(self) -> int:
        with self._lock:
            return self._db.execute("SELECT COALESCE(MAX(id),0) FROM tuning_observations").fetchone()[0]

    def counts_by_source(self) -> dict:
        with self._lock:
            return dict(self._db.execute("SELECT source, COUNT(*) FROM tuning_observations GROUP BY source").fetchall())

    # ── history ──────────────────────────────────────────────────────
    def save_history(self, t_low: float, t_high: float, mode: str, reason: str, stats: dict, applied: bool) -> None:
        with self._lock:
            self._db.execute(
                "INSERT INTO threshold_history (ts,t_low,t_high,mode,reason,stats_json,applied) VALUES (?,?,?,?,?,?,?)",
                (_now(), t_low, t_high, mode, reason, json.dumps(stats), int(applied)))
            self._db.commit()

    def latest_applied(self) -> tuple[float, float] | None:
        with self._lock:
            row = self._db.execute(
                "SELECT t_low, t_high FROM threshold_history WHERE applied=1 ORDER BY id DESC LIMIT 1").fetchone()
        return (row[0], row[1]) if row else None

    def history(self, limit: int = 20) -> list[tuple]:
        with self._lock:
            return self._db.execute(
                "SELECT ts,t_low,t_high,mode,reason,applied FROM threshold_history ORDER BY id DESC LIMIT ?",
                (limit,)).fetchall()
