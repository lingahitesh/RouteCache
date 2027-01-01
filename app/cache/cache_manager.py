"""
Coordinate embeddings, vector search and persistent cache metadata.

Lookup checks context and freshness. Insertion and eviction keep database
entries and the in-memory index aligned under a shared cache lock.
"""

import math
import logging
import threading
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timezone

from app.db.connection import db_session
from config.config import load_config
# Load the FAISS native runtime before PyTorch on Windows.
from app.cache.faiss_index import FaissIndex
from app.embeddings.embedder import Embedder
from app.cache.metadata_store import MetadataStore
from app.cache.models import CacheCandidate, Provenance, RequestContext, context_hash
from app.cache.quality import assess

logger = logging.getLogger(__name__)


def _near_unit(score: float) -> bool:
    # Normalized float32 vectors can have a self-dot product a few ULPs below 1.
    return math.isclose(score, 1.0, rel_tol=0.0, abs_tol=1e-6)


def cache_zone(similarity: float, t_low: float, t_high: float, *, exact_match: bool = False) -> str:
    """
    Classify a similarity score using the active cache thresholds.

    Args:
        similarity: Cosine similarity between new query and cached query.
        t_low:  Lower threshold (below = MISS).
        t_high: Upper threshold for the SERVE zone.
        exact_match: Case-sensitive equality of the normalized texts. Only
            identical text qualifies for self-similarity roundoff correction.

    Returns:
        "SERVE"  — eligible for direct reuse subject to policy and provenance
        "VERIFY" — t_low <= similarity < t_high, needs verification
        "MISS"   — similarity < t_low, no usable candidate
    """
    if similarity >= t_high or (exact_match and _near_unit(similarity)):
        return "SERVE"
    elif similarity >= t_low:
        return "VERIFY"
    else:
        return "MISS"


MAX_WIDEN = 40            # lookup widens the FAISS search up to top_k * this when other contexts hide every candidate


class CacheManager:
    """
    Semantic cache orchestrator.

    Usage:
        manager = CacheManager()

        # Lookup
        candidate, embed_ms, faiss_ms = manager.lookup(query, context)
        if candidate:
            zone = cache_zone(candidate.similarity, config.cache.t_low, config.cache.t_high,
                              exact_match=query == candidate.query)

        # Store after a model call
        manager.store(query, answer, context, provenance)

        # Evict if over capacity
        manager.evict_if_needed()
    """

    def __init__(self):
        config = load_config()
        self.config = config

        # Thread-safe lock for concurrent access
        self._lock = threading.RLock()

        self.embedder = Embedder()
        self.index = FaissIndex(dimension=config.embedding.dimension)
        self.metadata = MetadataStore()

        # embedding_id is now set equal to entry_id (deprecated column)

        # Try to load persisted FAISS index first
        # NOTE: Persistence disabled for now - causes hangs on save
        # TO DO: Implement async persistence or batch saves
        # try:
        #     from app.utils.paths import get_data_dir
        #     faiss_path = get_data_dir() / "faiss_index.bin"
        #     if faiss_path.exists():
        #         print(f"DEBUG: Loading FAISS index from {faiss_path}", flush=True)
        #         self.index.load(faiss_path)
        #     else:
        #         print("DEBUG: No persisted FAISS index found, starting with empty index", flush=True)
        # except Exception as e:
        #     print(f"WARNING: Failed to load FAISS index: {e}, starting with empty index", flush=True)

        # Rebuild FAISS index from database on startup
        self._rebuild_index_from_db()

    def lookup(
        self,
        query: str,
        context: RequestContext,
    ) -> tuple[CacheCandidate | None, float, float]:
        """
        Look up the best matching cache entry for a query.

        Thread-safe with lock.

        Select the closest context-compatible candidate from the top-k FAISS matches.

        Args:
            query:   The user's query text.
            context: System prompt, temperature, etc. for context matching.

        Returns:
            (candidate, embed_latency_ms, faiss_latency_ms)
            candidate is None if no match found or index is empty.

        """
        # Embed
        vector, embed_ms = self.embedder.embed_timed(query)

        ctx_hash = context_hash(context)
        top_k = self.config.cache.top_k
        # Other contexts (system prompt, history, temperature) can fill the first top_k slots and hide a valid match.
        # If nothing compatible turned up and the search was full, widen it (4x each time, capped) before giving up.
        max_k = max(top_k, min(self.index.size, top_k * MAX_WIDEN))
        k, faiss_ms, compatible = top_k, 0.0, []
        while True:
            # FAISS is mutable and not safe for concurrent search/add/remove.
            with self._lock:
                results, ms = self.index.search_timed(vector, top_k=k)
            faiss_ms += ms
            if not results:
                return None, embed_ms, faiss_ms

            entry_ids = [eid for eid, _ in results]
            candidates = self.metadata.get_by_ids(entry_ids)

            # Metadata is authoritative. Remove legacy/expired vectors that
            # no longer have a backing row before they can exhaust top-k slots.
            stale_ids = [entry_id for entry_id, _ in results if entry_id not in candidates]
            if stale_ids:
                with self._lock:
                    for entry_id in stale_ids:
                        self.index.remove(entry_id)

            # Filter by context compatibility (FR-2.4)
            compatible = []
            for entry_id, score in results:
                if entry_id not in candidates:
                    continue
                c = candidates[entry_id]
                # Context check: same system prompt hash and temperature
                if c.system_context_hash != ctx_hash or getattr(c, "source_rejected", False):
                    continue
                c.similarity = score
                # A case-insensitive embedding can rank a different string first.
                # Prefer the actual repeat among fresh, compatible neighbors.
                if _near_unit(score) and c.query == query:
                    return c, embed_ms, faiss_ms
                compatible.append(c)

            if compatible or len(results) < k or k >= max_k:
                break
            k = min(k * 4, max_k)

        if not compatible:
            return None, embed_ms, faiss_ms

        # Pick the best match
        # NOT touched here: this is only a candidate. record_reuse() is called when the answer is actually served.
        best = max(compatible, key=lambda c: c.similarity)
        return best, embed_ms, faiss_ms

    def record_reuse(self, entry_id: int) -> None:
        """Count one real reuse (an answer actually served from this entry) for LRU/LFU and the dashboard."""
        self.metadata.touch(entry_id)

    def store(
        self,
        query: str,
        answer: str,
        context: RequestContext,
        provenance: Provenance,
        has_temporal_risk: bool = False,
        generation_tokens_in: int | None = None,
        generation_tokens_out: int | None = None,
        review_source: Callable[[], bool] | None = None,
    ) -> int | None:
        """
        Store a new (query, answer) pair in the cache.

        Args:
            query:   The query text.
            answer:  The model's answer.
            context: Request context for cache key.
            provenance: Which model produced this (FR-2.11).
            has_temporal_risk: If True, uses shorter TTL (temporal queries).
            review_source: Optional independent check for this exact question and answer.

        Returns:
            The new cache entry ID, or None if admission was declined.
        """
        policy = assess(query, answer, context.system_prompt)
        if policy.rejection or self.metadata.rejected_source(query, answer, context):
            logger.info("Skipping cache admission: %s", policy.rejection or "reviewed_wrong")
            return None
        # Never hold the index lock or a database session during provider I/O.
        if policy.requires_review:
            if review_source is None or review_source() is not True:
                return None
            provenance = replace(provenance, source_verified=True)
        # Embed
        vector = self.embedder.embed(query)

        ttl = (
            self.config.cache.ttl_seconds_temporal
            if has_temporal_risk
            else self.config.cache.ttl_seconds
        )
        if policy.ttl_cap is not None:
            ttl = min(ttl, policy.ttl_cap)

        with self._lock:
            entry_id = self.metadata.put(
                query=query,
                answer=answer,
                context=context,
                provenance=provenance,
                ttl_seconds=ttl,
                generation_tokens_in=generation_tokens_in,
                generation_tokens_out=generation_tokens_out,
            )

            # Add vector to FAISS
            self.index.add(entry_id=entry_id, vector=vector)

            # Evict if needed
            self.evict_if_needed()

            return entry_id

    def evict_if_needed(self) -> int:
        """
        Evict entries if the cache exceeds max_entries.
        Thread-safe with lock.
        Returns the number of entries evicted.

        """
        with self._lock:                       # count, choice and BOTH deletions are one step (RLock: nested calls are fine)
            count = self.metadata.count()
            if count <= self.config.cache.max_entries:
                return 0
            n_to_evict = count - self.config.cache.max_entries
            candidates = self.metadata.candidates_for_eviction(self.config.cache.eviction, n_to_evict)
            for entry_id in candidates:
                self.metadata.delete(entry_id)
                self.index.remove(entry_id)
            return len(candidates)

    def invalidate_by_tier(self, tier: str) -> int:
        """Invalidate metadata and its corresponding FAISS vectors by model tier."""
        with self._lock:
            entry_ids = self.metadata.ids_by_tier(tier)
            deleted = self.metadata.delete_ids(entry_ids)
            for entry_id in entry_ids:
                self.index.remove(entry_id)
            return deleted

    def sweep_expired(self) -> int:
        """Remove expired entries from both SQLite metadata and FAISS."""
        with self._lock:
            entry_ids = self.metadata.expired_ids()
            deleted = self.metadata.delete_ids(entry_ids)
            for entry_id in entry_ids:
                self.index.remove(entry_id)
            return deleted

    def save(self) -> None:
        """Persist FAISS index to disk (FR-2.8)."""
        self.index.save()

    def load(self) -> None:
        """Load persisted FAISS index from disk."""
        self.index.load()

    def _rebuild_index_from_db(self) -> None:
        """
        Rebuild the in-memory FAISS index from existing database entries.

        Now uses entry_id (not embedding_id) with IndexIDMap2.
        Re-embeds all queries and rebuilds the index on startup.

        """
        now = datetime.now(timezone.utc).isoformat()
        with db_session() as db:
            rows = db.execute(
                "SELECT id, query FROM cache_entries "
                "WHERE ttl_expires_at IS NULL OR ttl_expires_at >= ? ORDER BY id",
                (now,),
            ).fetchall()

        if not rows:
            return  # No entries to rebuild

        print(f"Rebuilding FAISS index from {len(rows)} database entries...")

        # Batch embed and add all entries
        entry_ids = [row[0] for row in rows]
        queries = [row[1] for row in rows]

        vectors = self.embedder.embed_batch(queries)
        with self._lock:
            self.index.add_batch(entry_ids, vectors)

        print(f"? FAISS index rebuilt with {len(entry_ids)} entries")
