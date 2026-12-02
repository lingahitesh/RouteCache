"""Logistic-regression router trained to estimate P(large model needed)."""

import pickle
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from app.errors import RouterUnavailableError
from app.router.features import RouterFeatures
from config.config import load_config


class LogisticRouter:
    """Persisted, scaled and calibrated logistic router."""

    def __init__(self):
        config = load_config()
        self.model_path = config.router.model_path
        self.threshold = config.router.threshold
        self.model: Any | None = None
        self._is_trained = False

    def train(self, X: np.ndarray, y: np.ndarray) -> dict:
        """Fit a calibrated model. Labels are 1=large needed, 0=small sufficient."""
        classes, counts = np.unique(y, return_counts=True)
        if len(classes) != 2 or counts.min() < 3:
            raise ValueError(
                "Router training requires both classes and at least three samples per class "
                "for three-fold calibration."
            )

        # Scaling is inside the persisted estimator, so inference receives the
        # exact same feature transformation used during calibration/training.
        base = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))
        self.model = CalibratedClassifierCV(base, cv=3, method="sigmoid")
        self.model.fit(X, y)
        self._is_trained = True
        predictions = self.model.predict(X)
        return {
            "accuracy": float(np.mean(predictions == y)),
            "n_samples": len(y),
            "n_features": X.shape[1],
            "class_counts": {int(label): int(count) for label, count in zip(classes, counts)},
        }

    def predict(self, features: RouterFeatures) -> float:
        """Return P(large_needed), mapping unavailable-model failures to a typed error."""
        if not self._is_trained or self.model is None:
            raise RouterUnavailableError(
                "Router not trained. Train the corrected router-label pipeline first."
            )
        try:
            x = features.to_vector().reshape(1, -1)
            return float(self.model.predict_proba(x)[0][1])
        except Exception as exc:
            raise RouterUnavailableError("Router prediction failed") from exc

    def save(self) -> None:
        """Save the trained, scaled and calibrated model."""
        if not self._is_trained or self.model is None:
            raise RouterUnavailableError("Cannot save an untrained router.")
        path = Path(self.model_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as file:
            pickle.dump(self.model, file)

    def load(self) -> None:
        """Load a deployment-trusted local pickle; never use user/downloaded artifacts."""
        path = Path(self.model_path).resolve()
        project_root = Path(__file__).resolve().parents[2]
        if project_root not in path.parents:
            raise RouterUnavailableError("Router model path must remain inside the project directory.")
        if path.is_symlink():
            raise RouterUnavailableError("Refusing to load a router model through a symlink.")
        if not path.exists():
            raise FileNotFoundError(
                f"Router model not found at {self.model_path}. "
                "Train it with scripts/generate_router_labels.py."
            )
        try:
            with path.open("rb") as file:
                self.model = pickle.load(file)
            self._is_trained = True
        except Exception as exc:
            raise RouterUnavailableError(
                f"Unable to load router model from {self.model_path}."
            ) from exc
