"""SQLite persistence for isolated tuning observations and threshold history."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path

from app.db.schema import init_db
from app.tuning.optimizer import Obs

SOURCE_CONFIDENCE = {"judge": 1.0, "user": 1.0, "offline": 1.0, "verifier": 0.6}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class TuningStore:
    """Own a database connection for the configured path, including test paths."""

    def __init__(self, db_path: str):
        self._lock = threading.RLock()
        self.db_path = str(Path(db_path))
        self._db = init_db(self.db_path)

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def add_observation(
        self,
        similarity: float,
        ok: bool,
        source: str,
        propensity: float = 1.0,
        request_id: str | None = None,
        risk_flags: int = 0,
        verifier_score: float | None = None,
        observation_key: str | None = None,
        dataset_split: str = "live",
    ) -> None:
        """Add evidence without requiring offline labels to mimic live requests."""
        key = observation_key or f"{source}:{request_id or _now()}"
        with self._lock:
            self._db.execute(
                "INSERT OR IGNORE INTO tuning_observations "
                "(ts, request_id, observation_key, dataset_split, similarity, ok, source, propensity, risk_flags, verifier_score) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    _now(), request_id, key, dataset_split, float(similarity), int(ok), source,
                    max(float(propensity), 1e-6), int(risk_flags), verifier_score,
                ),
            )
            self._db.commit()

    def observations(self, limit: int = 3000, max_flags: int | None = None) -> list[Obs]:
        """Return recent non-test observations as inverse-propensity-weighted data."""
        query = (
            "SELECT similarity, ok, source, propensity FROM tuning_observations "
            "WHERE dataset_split IN ('live', 'development')"
        )
        args: list[object] = []
        if max_flags is not None:
            query += " AND risk_flags <= ?"
            args.append(max_flags)
        query += " ORDER BY id DESC LIMIT ?"
        args.append(limit)
        with self._lock:
            rows = self._db.execute(query, args).fetchall()
        return [Obs(similarity, bool(ok), SOURCE_CONFIDENCE.get(source, 0.5) / propensity) for similarity, ok, source, propensity in rows]

    def latest_eligible_id(self, max_flags: int | None = None) -> int:
        """Return the latest ID from the same population used by observations()."""
        query = (
            "SELECT COALESCE(MAX(id), 0) FROM tuning_observations "
            "WHERE dataset_split IN ('live', 'development')"
        )
        args: list[object] = []
        if max_flags is not None:
            query += " AND risk_flags <= ?"
            args.append(max_flags)
        with self._lock:
            return self._db.execute(query, args).fetchone()[0]

    def counts_by_source(self) -> dict:
        with self._lock:
            return dict(self._db.execute("SELECT source, COUNT(*) FROM tuning_observations GROUP BY source").fetchall())

    def save_history(self, t_low: float, t_high: float, mode: str, reason: str, stats: dict, applied: bool) -> None:
        with self._lock:
            self._db.execute(
                "INSERT INTO threshold_history (ts,t_low,t_high,mode,reason,stats_json,applied) VALUES (?,?,?,?,?,?,?)",
                (_now(), t_low, t_high, mode, reason, json.dumps(stats), int(applied)),
            )
            self._db.commit()

    def latest_applied(self) -> tuple[float, float] | None:
        with self._lock:
            row = self._db.execute(
                "SELECT t_low, t_high FROM threshold_history WHERE applied=1 ORDER BY id DESC LIMIT 1"
            ).fetchone()
        return (row[0], row[1]) if row else None

    def history(self, limit: int = 20) -> list[tuple]:
        with self._lock:
            return self._db.execute(
                "SELECT ts,t_low,t_high,mode,reason,applied FROM threshold_history ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
