"""
SQLite-backed metadata store for cache entries.

Handles all CRUD operations on the cache_entries table.
The FAISS index stores vectors; this stores everything else.
"""

from datetime import datetime, timedelta, timezone
import hashlib
import json

from app.db.connection import db_session
from app.cache.models import CacheCandidate, Provenance, RequestContext, context_hash

# A wrong answer to a *different* question is a retrieval failure. Only
# equivalent-pair feedback is evidence against the source answer itself.
_BAD_SOURCES = """
    SELECT id FROM cache_entries WHERE verification_status='unsafe'
    UNION ALL SELECT served_entry_id FROM wrong_hit_labels
    WHERE pair_level_label='equivalent' AND answer_level_verdict IN ('wrong','insufficient')
"""


def _fingerprint(key, query, answer):
    identity = json.dumps([key, query, answer], ensure_ascii=False)
    return hashlib.sha256(identity.encode("utf8")).digest()


def _remember(db, rejected):
    db.executemany("INSERT OR IGNORE INTO rejected_sources VALUES (?)",
                   [(_fingerprint(*row),) for row in rejected])


def _remove(db, condition, parameters):
    rejected = db.execute(f"""
        SELECT system_context_hash, query, answer FROM cache_entries
        WHERE id IN ({_BAD_SOURCES}) AND ({condition})
    """, parameters).fetchall()
    _remember(db, rejected)
    return db.execute(f"DELETE FROM cache_entries WHERE {condition}", parameters).rowcount


def _parse_timestamp(ts_str: str) -> datetime:
    """
    Parse ISO timestamp string to datetime with timezone awareness.
    Handles both naive and aware timestamps from database.

    """
    dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


class MetadataStore:
    """
    CRUD operations on the cache_entries SQLite table.

    Usage:
        store = MetadataStore()
        entry_id = store.put(query, answer, embedding_id, context, provenance, ttl)
        candidate = store.get(entry_id)
        store.touch(entry_id)
        store.delete(entry_id)
    """

    def rejected_source(self, query: str, answer: str, context: RequestContext) -> bool:
        """Keep a regenerated copy of a rejected answer out of the same context."""
        key = context_hash(context)
        with db_session() as db:
            return db.execute(f"""
                SELECT 1 FROM rejected_sources WHERE fingerprint=?
                UNION ALL SELECT 1 FROM cache_entries WHERE id IN ({_BAD_SOURCES})
                  AND query=? AND answer=? AND system_context_hash=? LIMIT 1
            """, (_fingerprint(key, query, answer), query, answer, key)).fetchone() is not None

    def put(
        self,
        query: str,
        answer: str,
        context: RequestContext,
        provenance: Provenance,
        ttl_seconds: int,
        generation_tokens_in: int | None = None,
        generation_tokens_out: int | None = None,
    ) -> int:
        """
        Store a new cache entry. Returns the new entry_id.

        Args:
            query: The original query text.
            answer: The model's answer.
            (embedding_id removed - now set equal to entry_id)
            context: Request context for cache key matching.
            provenance: Which model produced this answer (FR-2.11).
            ttl_seconds: Time-to-live in seconds.

        """
        with db_session() as db:
            now = datetime.now(timezone.utc)
            expires = now + timedelta(seconds=ttl_seconds)
            context_key = context_hash(context)

            # `embedding_id` is retained for schema compatibility, but FAISS now
            # indexes directly by cache entry ID. Allocate both IDs atomically in
            # the INSERT so this works with existing NOT NULL database schemas.
            cursor = db.execute("""
                INSERT INTO cache_entries (
                    id, query, embedding_id, answer,
                    source_model, route_decision, from_cache,
                    system_context_hash, temperature,
                    created_at, last_accessed_at, access_count,
                    verification_status, ttl_expires_at,
                    generation_tokens_in, generation_tokens_out
                )
                SELECT next_id, ?, next_id, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?
                FROM (
                    SELECT COALESCE(
                        (SELECT seq FROM sqlite_sequence WHERE name = 'cache_entries'),
                        0
                    ) + 1 AS next_id
                )
            """, (
                query, answer,
                provenance.source_model, provenance.route_decision, provenance.from_cache,
                context_key, context.temperature,
                now.isoformat(), now.isoformat(),
                "safe" if provenance.source_verified else "unverified",
                expires.isoformat(), generation_tokens_in, generation_tokens_out,
            ))
            entry_id = cursor.lastrowid
            return entry_id

    def get(self, entry_id: int) -> CacheCandidate | None:
        """
        Retrieve a cache entry by ID.
        Returns None if not found or if TTL has expired.
        """
        return self.get_by_ids([entry_id]).get(entry_id)

    def get_by_ids(self, entry_ids: list[int]) -> dict[int, CacheCandidate]:
        """Fetch the FAISS neighbors in one read, keeping expiry checks atomic."""
        if not entry_ids:
            return {}
        rows = {}
        with db_session() as db:
            db.create_function("source_digest", 3, _fingerprint, deterministic=True)
            # Stay below SQLite's variable limit even for a widened search.
            for start in range(0, len(entry_ids), 900):
                ids = entry_ids[start:start + 900]
                marks = ",".join("?" for _ in ids)
                batch = db.execute(
                    f"""SELECT *, (system_context_hash, query, answer) IN (
                            SELECT system_context_hash, query, answer FROM cache_entries WHERE id IN ({_BAD_SOURCES})
                        ) OR CASE WHEN EXISTS (SELECT 1 FROM rejected_sources)
                            THEN source_digest(system_context_hash,query,answer) IN (SELECT fingerprint FROM rejected_sources)
                            ELSE 0 END
                        FROM cache_entries WHERE id IN ({marks})""", ids
                ).fetchall()
                rows.update((row[0], row) for row in batch)
            now = datetime.now(timezone.utc)
            expired = [eid for eid, row in rows.items()
                       if row[13] is not None and now > _parse_timestamp(row[13])]
            if expired:
                _remember(db, [(rows[e][7], rows[e][1], rows[e][3]) for e in expired if rows[e][-1]])
                db.executemany("DELETE FROM cache_entries WHERE id = ?", [(eid,) for eid in expired])
                for eid in expired:
                    del rows[eid]

        results = {}
        for eid in entry_ids:
            if eid not in rows or eid in results:
                continue
            row = rows[eid]
            results[eid] = CacheCandidate(
                entry_id=row[0],
                query=row[1],
                answer=row[3],
                similarity=0.0,        # set by caller after FAISS search
                provenance=Provenance(
                    source_model=row[4],
                    route_decision=row[5],
                    from_cache=bool(row[6]),
                    created_at=_parse_timestamp(row[9]),
                    source_verified=row[12] == "safe",
                ),
                system_context_hash=row[7],
                temperature=row[8],
                generation_tokens_in=row[14],
                generation_tokens_out=row[15],
                source_rejected=row[12] == "unsafe" or bool(row[-1]),
            )

        return results

    def token_usage_summary(self) -> dict[str, tuple[int, float, float]]:
        """{source_model: (entries, mean tokens in, mean tokens out)} over entries whose real usage was recorded."""
        with db_session() as db:
            rows = db.execute(
                "SELECT source_model, COUNT(*), AVG(generation_tokens_in), AVG(generation_tokens_out) FROM cache_entries "
                "WHERE generation_tokens_in IS NOT NULL AND generation_tokens_out IS NOT NULL GROUP BY source_model"
            ).fetchall()
            return {r[0]: (int(r[1]), float(r[2]), float(r[3])) for r in rows}

    def touch(self, entry_id: int) -> None:
        """Update last_accessed_at and increment access_count (for LRU/LFU)."""
        with db_session() as db:
            db.execute("""
                UPDATE cache_entries
                SET last_accessed_at = ?, access_count = access_count + 1
                WHERE id = ?
            """, (datetime.now(timezone.utc).isoformat(), entry_id))

    def refresh(self, entry_id: int, answer: str, provenance: Provenance, ttl_seconds: int) -> None:
        """
        Refresh an existing entry with new answer and updated metadata.
        Used to upsert near-duplicates instead of creating new entries.

        """
        with db_session() as db:
            now = datetime.now(timezone.utc)
            expires = now + timedelta(seconds=ttl_seconds)

            db.execute("""
                UPDATE cache_entries
                SET answer = ?,
                    source_model = ?,
                    route_decision = ?,
                    from_cache = ?,
                    verification_status = ?,
                    last_accessed_at = ?,
                    access_count = access_count + 1,
                    ttl_expires_at = ?
                WHERE id = ?
            """, (
                answer,
                provenance.source_model,
                provenance.route_decision,
                provenance.from_cache,
                "safe" if provenance.source_verified else "unverified",
                now.isoformat(),
                expires.isoformat(),
                entry_id,
            ))

    def update_verification_status(self, entry_id: int, status: str) -> None:
        """
Mark an entry as 'safe' or 'unsafe' after verification.
        """
        with db_session() as db:
            db.execute(
                "UPDATE cache_entries SET verification_status = ? WHERE id = ?",
                (status, entry_id)
            )

    def delete(self, entry_id: int) -> None:
        """Delete a single cache entry."""
        with db_session() as db:
            _remove(db, "id = ?", (entry_id,))

    def invalidate_by_tier(self, tier: str) -> int:
        """
        Delete all entries produced by a specific model tier (FR-2.12).
        Returns count of entries deleted.
        """
        with db_session() as db:
            return _remove(db, "source_model = ?", (tier,))

    def count(self) -> int:
        """Total number of cache entries."""
        with db_session() as db:
            row = db.execute("SELECT COUNT(*) FROM cache_entries").fetchone()
            return row[0]

    def candidates_for_eviction(self, policy: str, n: int) -> list[int]:
        """
        Return entry_ids of the n best, candidates for eviction.

        Args:
            policy: "lru" (least recently used) or "lfu" (least frequently used)
            n: Number of entries to evict.
        """
        with db_session() as db:
            if policy == "lru":
                rows = db.execute(
                    "SELECT id FROM cache_entries ORDER BY last_accessed_at ASC LIMIT ?",
                    (n,)
                ).fetchall()
            elif policy == "lfu":
                rows = db.execute(
                    "SELECT id FROM cache_entries ORDER BY access_count ASC LIMIT ?",
                    (n,)
                ).fetchall()
            else:
                raise ValueError(f"Unknown eviction policy: {policy}")
            return [row[0] for row in rows]

    def sweep_expired(self) -> int:
        """
        Delete all entries past their TTL. Run periodically, not per-request.
        Returns count of entries deleted.
        """
        with db_session() as db:
            now = datetime.now(timezone.utc).isoformat()
            return _remove(db, "ttl_expires_at IS NOT NULL AND ttl_expires_at < ?", (now,))

    def ids_by_tier(self, tier: str) -> list[int]:
        """Return IDs before tier invalidation so FAISS can be kept in sync."""
        with db_session() as db:
            rows = db.execute(
                "SELECT id FROM cache_entries WHERE source_model = ?", (tier,)
            ).fetchall()
            return [row[0] for row in rows]

    def expired_ids(self) -> list[int]:
        """Return expired IDs before deletion so FAISS can be kept in sync."""
        with db_session() as db:
            now = datetime.now(timezone.utc).isoformat()
            rows = db.execute(
                "SELECT id FROM cache_entries WHERE ttl_expires_at IS NOT NULL AND ttl_expires_at < ?",
                (now,),
            ).fetchall()
            return [row[0] for row in rows]

    def delete_ids(self, entry_ids: list[int]) -> int:
        """Delete a known set of entries and return the affected count."""
        with db_session() as db:
            if not entry_ids:
                return 0
            placeholders = ",".join("?" for _ in entry_ids)
            return _remove(db, f"id IN ({placeholders})", entry_ids)
