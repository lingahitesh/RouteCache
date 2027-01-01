"""Router that predicts P(large model needed) from the query's sentence embedding.

On the project's own labels the 7 handcrafted features reach cross-validated AUROC ~0.61 and the embedding ~0.70, so this
is the router to use once it has been trained with scripts/train_embedding_router.py. It has the same interface as
LogisticRouter (predict(features) -> probability), reads features.raw_query, and embeds it with the cache's embedding model.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Callable

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from app.errors import RouterUnavailableError
from config.config import load_config

FORMAT = "embedding_router_v1"


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def fit_calibrated(E: np.ndarray, y: np.ndarray, C: float):
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) != 2 or counts.min() < 3:
        raise ValueError("Router training requires both classes and at least three samples per class.")
    base = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
    return CalibratedClassifierCV(base, cv=3, method="sigmoid").fit(E, y)


class EmbeddingRouter:
    def __init__(self, embed: Callable[[str], np.ndarray] | None = None):
        config = load_config()
        self.model_path = config.router.model_path
        self.threshold = config.router.threshold
        self.embedding_model = config.embedding.model_name
        self.model: Any | None = None
        self.C: float | None = None
        self._is_trained = False
        self._embed = embed          # injected in tests; otherwise the embedder loads on the first prediction

    def _embedder(self) -> Callable[[str], np.ndarray]:
        if self._embed is None:
            from app.embeddings.embedder import Embedder
            self._embed = Embedder().embed
        return self._embed

    def train(self, E: np.ndarray, y: np.ndarray, C: float) -> dict:
        self.model = fit_calibrated(np.asarray(E, dtype=np.float64), np.asarray(y), C)
        self.C, self._is_trained = C, True
        return {"n_samples": len(y), "n_features": int(np.shape(E)[1]), "C": C}

    def predict(self, features) -> float:
        if not self._is_trained or self.model is None:
            raise RouterUnavailableError("Router not trained. Run scripts/train_embedding_router.py.")
        try:
            v = np.asarray(self._embedder()(features.raw_query), dtype=np.float64).reshape(1, -1)
            return float(self.model.predict_proba(v)[0][1])
        except Exception as exc:
            raise RouterUnavailableError("Router prediction failed") from exc

    def _path(self) -> Path:
        """A relative model_path means "relative to the project root", wherever the script was started from."""
        return _project_root() / self.model_path

    def save(self) -> None:
        if not self._is_trained or self.model is None:
            raise RouterUnavailableError("Cannot save an untrained router.")
        path = self._path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump({"format": FORMAT, "model": self.model, "embedding_model": self.embedding_model, "C": self.C}, f)

    def load(self) -> None:
        """Load a deployment-trusted local pickle; the same path rules as LogisticRouter."""
        path = self._path().resolve()
        if _project_root() not in path.parents:
            raise RouterUnavailableError("Router model path must remain inside the project directory.")
        if path.is_symlink():
            raise RouterUnavailableError("Refusing to load a router model through a symlink.")
        if not path.exists():
            raise FileNotFoundError(f"Router model not found at {self.model_path}. Train it with scripts/train_embedding_router.py.")
        try:
            with path.open("rb") as f:
                blob = pickle.load(f)
        except Exception as exc:
            raise RouterUnavailableError(f"Unable to load router model from {self.model_path}.") from exc
        if not (isinstance(blob, dict) and blob.get("format") == FORMAT):
            raise RouterUnavailableError(f"{self.model_path} is not an embedding router (config says embedding_logistic). Retrain with scripts/train_embedding_router.py.")
        if blob.get("embedding_model") != self.embedding_model:
            raise RouterUnavailableError(f"Router was trained on {blob.get('embedding_model')} embeddings but the cache uses "
                                         f"{self.embedding_model}. Retrain the router.")
        self.model, self.C, self._is_trained = blob["model"], blob.get("C"), True
