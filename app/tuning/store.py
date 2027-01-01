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

    def __init__(self, db_path: str, *, semantic_only: bool = False):
        self._lock = threading.RLock()
        self.semantic_only = semantic_only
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

    @property
    def _eligible(self):
        if self.semantic_only:
            return ("((o.dataset_split='live' AND o.source='verifier') OR "
                    "(o.dataset_split='development' AND o.source IN ('offline','verifier')))")
        return "o.dataset_split IN ('live','development')"

    def observations(self, limit: int = 3000, max_flags: int | None = None, *,
                     exclude_propensity: float | None = None) -> list[Obs]:
        """Return recent non-test observations as inverse-propensity-weighted data."""
        if self.semantic_only:
            # Explicit pair reviews override the verifier for the same served entry.
            query = """
                SELECT o.similarity,
                       CASE w.pair_level_label WHEN 'equivalent' THEN 1
                            WHEN 'non_equivalent' THEN 0 ELSE o.ok END,
                       CASE WHEN w.pair_level_label IN ('equivalent','non_equivalent')
                            THEN 'user' ELSE o.source END, o.propensity
                FROM tuning_observations o
                LEFT JOIN request_logs r ON r.request_id=o.request_id
                    AND o.dataset_split='live' AND r.route='cache'
                LEFT JOIN wrong_hit_labels w ON w.request_id=r.request_id
                    AND w.served_entry_id=r.served_entry_id
            """
        else:
            query = "SELECT similarity, ok, source, propensity FROM tuning_observations o"
        query += " WHERE " + self._eligible
        args: list[object] = []
        if max_flags is not None:
            query += " AND o.risk_flags <= ?"
            args.append(max_flags)
        query += " ORDER BY o.id DESC LIMIT ?"
        args.append(limit)
        with self._lock:
            rows = self._db.execute(query, args).fetchall()
        return [Obs(similarity, bool(ok), SOURCE_CONFIDENCE.get(source, 0.5) / propensity)
                for similarity, ok, source, propensity in rows if propensity != exclude_propensity]

    def latest_eligible_id(self, max_flags: int | None = None) -> int:
        """Return the latest ID from the same population used by observations()."""
        query = "SELECT COALESCE(MAX(o.id), 0) FROM tuning_observations o WHERE " + self._eligible
        args: list[object] = []
        if max_flags is not None:
            query += " AND risk_flags <= ?"
            args.append(max_flags)
        with self._lock:
            return self._db.execute(query, args).fetchone()[0]

    def counts_by_source(self) -> dict:
        with self._lock:
            return dict(self._db.execute("SELECT source, COUNT(*) FROM tuning_observations GROUP BY source").fetchall())

    def eligible_since(self, cursor: int) -> int:
        with self._lock:
            return self._db.execute(
                "SELECT COUNT(*) FROM tuning_observations o WHERE o.id>? AND " + self._eligible, (cursor,)
            ).fetchone()[0]

    def save_history(self, t_low: float, t_high: float, mode: str, reason: str, stats: dict, applied: bool) -> None:
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO threshold_history (ts,t_low,t_high,mode,reason,stats_json,applied) VALUES (?,?,?,?,?,?,?)",
                (_now(), t_low, t_high, mode, reason, json.dumps(stats), int(applied)),
            )

    def latest_applied(self) -> tuple[float, float] | None:
        with self._lock:
            row = self._db.execute(
                "SELECT t_low, t_high FROM threshold_history WHERE applied=1 ORDER BY id DESC LIMIT 1"
            ).fetchone()
        return (row[0], row[1]) if row else None

    def last_change(self):
        """Read only the last change. Never search past a rollback or manual entry."""
        with self._lock:
            row = self._db.execute(
                "SELECT mode, reason, t_low, t_high, stats_json FROM threshold_history "
                "WHERE applied=1 ORDER BY id DESC LIMIT 1"
            ).fetchone()
        if row is None:
            return None
        try:
            stats = json.loads(row[4])
        except (TypeError, ValueError):
            stats = {}
        return row[0], row[1], (row[2], row[3]), stats if isinstance(stats, dict) else {}

    def request_cursor(self) -> int:
        with self._lock:
            return self._db.execute("SELECT COALESCE(MAX(rowid), 0) FROM request_logs").fetchone()[0]

    def reviewed_pairs(self, after: int, limit: int) -> tuple[int, int]:
        """Count explicit pair grades only. A verifier cannot grade its own accuracy."""
        with self._lock:
            return tuple(self._db.execute("""
                SELECT COUNT(*), COALESCE(SUM(mismatch), 0) FROM (
                    SELECT w.pair_level_label='non_equivalent' AS mismatch
                    FROM request_logs r JOIN wrong_hit_labels w
                        ON w.request_id=r.request_id AND w.served_entry_id=r.served_entry_id
                    WHERE r.route='cache' AND r.rowid>?
                      AND w.pair_level_label IN ('equivalent','non_equivalent')
                    ORDER BY r.rowid DESC LIMIT ?
                )""", (after, limit)).fetchone())

    def reviewed_hits(self, after: int, limit: int, *, pair_fallback: bool = True) -> tuple[int, int]:
        """Count wrong and insufficient answers once per hit. Use proxies only for unjudged answers."""
        with self._lock:
            row = self._db.execute("""
                SELECT COUNT(*), COALESCE(SUM(wrong), 0) FROM (
                    SELECT MAX(CASE
                        WHEN w.answer_level_verdict IN ('wrong','insufficient') THEN 1
                        WHEN w.answer_level_verdict='correct' THEN 0
                        WHEN (:fallback AND w.pair_level_label='non_equivalent') OR o.ok=0 THEN 1
                        ELSE 0 END) AS wrong
                    FROM request_logs r
                    LEFT JOIN wrong_hit_labels w ON w.request_id=r.request_id
                        AND w.served_entry_id=r.served_entry_id
                    LEFT JOIN tuning_observations o ON o.request_id=r.request_id
                        AND o.dataset_split='live' AND o.source IN ('judge','user')
                    WHERE r.rowid>:cursor AND r.route='cache'
                        AND (w.answer_level_verdict IN ('correct','wrong','insufficient')
                             OR (:fallback AND w.pair_level_label='non_equivalent') OR o.id IS NOT NULL)
                    GROUP BY r.rowid ORDER BY r.rowid DESC LIMIT :n
                )""", dict(cursor=after, n=limit, fallback=pair_fallback)).fetchone()
        return row[0], row[1]

    def history(self, limit: int = 20) -> list[tuple]:
        with self._lock:
            return self._db.execute(
                "SELECT ts,t_low,t_high,mode,reason,applied FROM threshold_history ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()

    def last_evidence_cursor(self, guard: str) -> int | None:
        """Resume a partial automatic observation window only under the same policy."""
        with self._lock:
            row = self._db.execute(
                "SELECT stats_json FROM threshold_history ORDER BY id DESC LIMIT 1"
            ).fetchone()
        if not row:
            return None
        try:
            stats = json.loads(row[0])
        except (ValueError, TypeError):
            return None
        if isinstance(stats, dict) and stats.get("guard") == guard:
            cursor = stats.get("evidence_through")
            if type(cursor) is int and cursor >= 0:
                return cursor
        return None
