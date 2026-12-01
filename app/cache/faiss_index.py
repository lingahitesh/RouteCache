"""
FAISS index wrapper for RouteCache semantic cache.

Uses IndexIDMap2 wrapping IndexFlatIP for direct ID storage.
This eliminates off-by-one bugs from manual ID-map tracking.

Traceability: FR-2.1, FR-8.5, Fix 1.4
Build Plan: Step 6
"""

from pathlib import Path
import time

import faiss
import numpy as np


class FaissIndex:
    """IndexIDMap2 wrapper around IndexFlatIP."""

    def __init__(self, dimension: int = 384):
        """Create an empty index for vectors of the supplied dimension."""
        self.dimension = dimension
        self.index = faiss.IndexIDMap2(faiss.IndexFlatIP(dimension))

    @property
    def size(self) -> int:
        """Return the number of vectors currently in the index."""
        return self.index.ntotal

    def add(self, entry_id: int, vector: np.ndarray) -> None:
        """Add one vector under its SQLite cache-entry ID."""
        assert vector.shape == (self.dimension,), (
            f"Expected ({self.dimension},), got {vector.shape}"
        )
        self.index.add_with_ids(
            vector.reshape(1, -1),
            np.array([entry_id], dtype=np.int64),
        )

    def add_batch(self, entry_ids: list[int], vectors: np.ndarray) -> None:
        """Add a batch of vectors under their SQLite cache-entry IDs."""
        assert vectors.shape[1] == self.dimension
        assert len(entry_ids) == vectors.shape[0]
        self.index.add_with_ids(vectors, np.array(entry_ids, dtype=np.int64))

    def search(
        self, query_vector: np.ndarray, top_k: int = 5
    ) -> list[tuple[int, float]]:
        """Return the top-k (entry_id, cosine-similarity) matches."""
        if self.index.ntotal == 0:
            return []

        k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(query_vector.reshape(1, -1), k)
        return [
            (int(entry_id), float(score))
            for score, entry_id in zip(scores[0], indices[0])
            if entry_id != -1
        ]

    def search_timed(
        self, query_vector: np.ndarray, top_k: int = 5
    ) -> tuple[list[tuple[int, float]], float]:
        """Search and return both matches and elapsed milliseconds."""
        start = time.time()
        results = self.search(query_vector, top_k)
        return results, (time.time() - start) * 1000

    def remove(self, entry_id: int) -> bool:
        """Remove one vector by cache-entry ID."""
        try:
            removed = self.index.remove_ids(np.array([entry_id], dtype=np.int64))
            return removed > 0
        except Exception:
            return False

    def save(self, path: Path | str | None = None) -> None:
        """Persist the FAISS index to disk."""
        if path is None:
            from app.utils.paths import get_data_dir

            path = get_data_dir() / "faiss_index.bin"
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path))

    def load(self, path: Path | str | None = None) -> None:
        """Load a persisted FAISS index from disk."""
        if path is None:
            from app.utils.paths import get_data_dir

            path = get_data_dir() / "faiss_index.bin"
        self.index = faiss.read_index(str(Path(path)))
