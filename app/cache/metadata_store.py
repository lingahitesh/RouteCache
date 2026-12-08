"""
SQLite-backed metadata store for cache entries.

Handles all CRUD operations on the cache_entries table.
The FAISS index stores vectors; this stores everything else.

Traceability: FR-2.3, FR-2.4, FR-2.5, FR-2.11, FR-2.12
Build Plan: Step 7
"""

from datetime import datetime, timedelta, timezone

from app.db.connection import get_db
from app.cache.models import CacheCandidate, Provenance, RequestContext, context_hash


def _parse_timestamp(ts_str: str) -> datetime:
    """
    Parse ISO timestamp string to datetime with timezone awareness.
    Fix 2.7: Handles both naive and aware timestamps from database.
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
            (embedding_id removed - Fix 1.4: now set equal to entry_id)
            context: Request context for cache key matching.
            provenance: Which model produced this answer (FR-2.11).
            ttl_seconds: Time-to-live in seconds.
        """
        db = get_db()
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
            SELECT next_id, ?, next_id, ?, ?, ?, ?, ?, ?, ?, ?, 0, 'unverified', ?, ?, ?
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
            expires.isoformat(), generation_tokens_in, generation_tokens_out,
        ))
        entry_id = cursor.lastrowid
        db.commit()
        return entry_id

    def get(self, entry_id: int) -> CacheCandidate | None:
        """
        Retrieve a cache entry by ID.
        Returns None if not found or if TTL has expired.
        """
        db = get_db()
        row = db.execute(
            "SELECT * FROM cache_entries WHERE id = ?", (entry_id,)
        ).fetchone()

        if row is None:
            return None

        # Check TTL expiry
        if row[13] is not None:   # ttl_expires_at
            expires = _parse_timestamp(row[13])
            if datetime.now(timezone.utc) > expires:
                self.delete(entry_id)
                return None

        return CacheCandidate(
            entry_id=row[0],
            query=row[1],
            answer=row[3],
            similarity=0.0,        # set by caller after FAISS search
            provenance=Provenance(
                source_model=row[4],
                route_decision=row[5],
                from_cache=bool(row[6]),
                created_at=_parse_timestamp(row[9]),
            ),
            system_context_hash=row[7],
            temperature=row[8],
            generation_tokens_in=row[14],
            generation_tokens_out=row[15],
        )

    def get_by_ids(self, entry_ids: list[int]) -> dict[int, CacheCandidate]:
        """Batch retrieval — used after FAISS search returns multiple IDs."""
        results = {}
        for eid in entry_ids:
            candidate = self.get(eid)
            if candidate is not None:
                results[eid] = candidate
        return results

    def token_usage_summary(self) -> dict[str, tuple[int, float, float]]:
        """{source_model: (entries, mean tokens in, mean tokens out)} over entries whose real usage was recorded."""
        rows = get_db().execute(
            "SELECT source_model, COUNT(*), AVG(generation_tokens_in), AVG(generation_tokens_out) FROM cache_entries "
            "WHERE generation_tokens_in IS NOT NULL AND generation_tokens_out IS NOT NULL GROUP BY source_model"
        ).fetchall()
        return {r[0]: (int(r[1]), float(r[2]), float(r[3])) for r in rows}

    def touch(self, entry_id: int) -> None:
        """Update last_accessed_at and increment access_count (for LRU/LFU)."""
        db = get_db()
        db.execute("""
            UPDATE cache_entries
            SET last_accessed_at = ?, access_count = access_count + 1
            WHERE id = ?
        """, (datetime.now(timezone.utc).isoformat(), entry_id))
        db.commit()

    def refresh(self, entry_id: int, answer: str, provenance: Provenance, ttl_seconds: int) -> None:
        """
        Refresh an existing entry with new answer and updated metadata.
        Fix 1.5: Used to upsert near-duplicates instead of creating new entries.
        """
        now = datetime.now(timezone.utc)
        expires = now + timedelta(seconds=ttl_seconds)
        
        db = get_db()
        db.execute("""
            UPDATE cache_entries
            SET answer = ?,
                source_model = ?,
                route_decision = ?,
                from_cache = ?,
                last_accessed_at = ?,
                access_count = access_count + 1,
                ttl_expires_at = ?
            WHERE id = ?
        """, (
            answer,
            provenance.source_model,
            provenance.route_decision,
            provenance.from_cache,
            now.isoformat(),
            expires.isoformat(),
            entry_id,
        ))
        db.commit()

    def update_verification_status(self, entry_id: int, status: str) -> None:
        """Mark an entry as 'safe' or 'unsafe' after verification (Step 8)."""
        db = get_db()
        db.execute(
            "UPDATE cache_entries SET verification_status = ? WHERE id = ?",
            (status, entry_id)
        )
        db.commit()

    def delete(self, entry_id: int) -> None:
        """Delete a single cache entry."""
        db = get_db()
        db.execute("DELETE FROM cache_entries WHERE id = ?", (entry_id,))
        db.commit()

    def invalidate_by_tier(self, tier: str) -> int:
        """
        Delete all entries produced by a specific model tier (FR-2.12).
        Returns count of entries deleted.
        """
        db = get_db()
        cursor = db.execute(
            "DELETE FROM cache_entries WHERE source_model = ?", (tier,)
        )
        db.commit()
        return cursor.rowcount

    def count(self) -> int:
        """Total number of cache entries."""
        db = get_db()
        row = db.execute("SELECT COUNT(*) FROM cache_entries").fetchone()
        return row[0]

    def candidates_for_eviction(self, policy: str, n: int) -> list[int]:
        """
        Return entry_ids of the n best, candidates for eviction.

        Args:
            policy: "lru" (least recently used) or "lfu" (least frequently used)
            n: Number of entries to evict.
        """
        db = get_db()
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
        db = get_db()
        now = datetime.now(timezone.utc).isoformat()
        cursor = db.execute(
            "DELETE FROM cache_entries WHERE ttl_expires_at IS NOT NULL AND ttl_expires_at < ?",
            (now,)
        )
        db.commit()
        return cursor.rowcount

    def ids_by_tier(self, tier: str) -> list[int]:
        """Return IDs before tier invalidation so FAISS can be kept in sync."""
        db = get_db()
        rows = db.execute(
            "SELECT id FROM cache_entries WHERE source_model = ?", (tier,)
        ).fetchall()
        return [row[0] for row in rows]

    def expired_ids(self) -> list[int]:
        """Return expired IDs before deletion so FAISS can be kept in sync."""
        db = get_db()
        now = datetime.now(timezone.utc).isoformat()
        rows = db.execute(
            "SELECT id FROM cache_entries WHERE ttl_expires_at IS NOT NULL AND ttl_expires_at < ?",
            (now,),
        ).fetchall()
        return [row[0] for row in rows]

    def delete_ids(self, entry_ids: list[int]) -> int:
        """Delete a known set of entries and return the affected count."""
        if not entry_ids:
            return 0
        db = get_db()
        placeholders = ",".join("?" for _ in entry_ids)
        cursor = db.execute(
            f"DELETE FROM cache_entries WHERE id IN ({placeholders})", entry_ids
        )
        db.commit()
        return cursor.rowcount
