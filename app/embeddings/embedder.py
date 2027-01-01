"""
Query embedding using sentence-transformers.

Loads a MiniLM-class model (CPU, ~80MB, free) and produces 384-dim
normalized vectors suitable for cosine similarity via FAISS IndexFlatIP.

First call downloads the model from HuggingFace — expect ~80MB.
Subsequent calls use the cached model.
"""

from collections import OrderedDict
from concurrent.futures import Future
from hashlib import sha256
from threading import Lock
import time
import numpy as np
from sentence_transformers import SentenceTransformer

from config.config import load_config


class Embedder:
    """
    Singleton-style embedding model wrapper.

    Usage:
        embedder = Embedder()                      # loads model
        vector = embedder.embed("How do I sort?")   # 384-dim numpy array
        vectors = embedder.embed_batch(["q1", "q2"])  # (2, 384) numpy array
    """

    _vector_limit = 1024

    def __init__(self, model_name: str | None = None, normalize: bool = True):
        """
        Args:
            model_name: HuggingFace model ID. Defaults to config value.
            normalize: L2-normalize output vectors. Must be True if using
                       IndexFlatIP for cosine similarity.
        """
        expected_dimension = None
        if model_name is None:
            config = load_config()
            model_name = config.embedding.model_name
            normalize = config.embedding.normalize
            expected_dimension = config.embedding.dimension

        self.model_name = model_name
        self.normalize = normalize
        self.model = SentenceTransformer(model_name)
        # Each model instance owns its vectors. Never retain prompts or answers.
        self._vectors: OrderedDict[bytes, np.ndarray] = OrderedDict()
        self._pending: dict[bytes, Future] = {}
        self._lock = Lock()
        self.dimension = self.model.get_embedding_dimension()
        if expected_dimension is not None and self.dimension != expected_dimension:
            raise ValueError(
                f"Embedding model {model_name} produces {self.dimension} dimensions, "
                f"but config expects {expected_dimension}."
            )

    def embed(self, text: str) -> np.ndarray:
        """
        Embed a single query string.

        Returns:
            1-D numpy array of shape (dimension,), dtype float32.
            L2-normalized if self.normalize is True.
        """
        key = sha256(text.encode("utf-8")).digest()
        with self._lock:
            if key in self._vectors:
                self._vectors.move_to_end(key)
                return self._vectors[key].copy()
            pending = self._pending.get(key)
            owner = pending is None
            if owner:
                pending = self._pending[key] = Future()

        # Only identical concurrent inputs wait for one another. Inference and
        # waits must stay outside the lock so unrelated queries can progress.
        if not owner:
            return pending.result().copy()
        try:
            vector = self.model.encode(
                text, convert_to_numpy=True, normalize_embeddings=self.normalize,
            ).astype(np.float32)
            with self._lock:
                self._vectors[key] = vector
                if len(self._vectors) > self._vector_limit:
                    self._vectors.popitem(last=False)
        except BaseException as exc:
            pending.set_exception(exc)
            raise
        else:
            pending.set_result(vector)
            return vector.copy()
        finally:
            with self._lock:
                del self._pending[key]

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        """
        Embed a batch of queries.

        Returns:
            2-D numpy array of shape (len(texts), dimension), dtype float32.
        """
        vectors = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize,
            batch_size=32,
            show_progress_bar=False,
        )
        return vectors.astype(np.float32)

    def embed_timed(self, text: str) -> tuple[np.ndarray, float]:
        """
        Embed and return (vector, latency_ms).
        Used in the request path to populate latency_embed_ms.
        """
        start = time.time()
        vector = self.embed(text)
        latency_ms = (time.time() - start) * 1000
        return vector, latency_ms


    def embed_batch_timed(self, texts: list[str]) -> tuple[np.ndarray, float]:
        """
        Embed a batch of queries and return (vectors, latency_ms).

        Useful for offline evaluation, bulk operations, and performance testing.

        Args:
            texts: List of query strings to embed.

        Returns:
            Tuple of (vectors, latency_ms) where:
            - vectors: 2-D numpy array of shape (len(texts), dimension)
            - latency_ms: Total time taken in milliseconds
        """
        start = time.time()
        vectors = self.embed_batch(texts)
        latency_ms = (time.time() - start) * 1000
        return vectors, latency_ms
