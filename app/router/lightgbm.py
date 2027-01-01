"""Optional calibrated LightGBM router using the existing seven query features."""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from sklearn.calibration import CalibratedClassifierCV

from app.errors import RouterUnavailableError
from config.config import load_config

FORMAT = "lightgbm_router_v1"
FEATURES = ("length", "token_count", "has_code", "has_math", "reasoning_signal", "entity_count", "risk_feature_count")
ROOT = Path(__file__).resolve().parents[2]


class LightGBMRouter:
    def __init__(self, model_path: str | None = None):
        config = load_config()
        self.model_path = model_path or config.router.model_path
        self.threshold = config.router.threshold
        self.model = None
        self._is_trained = False

    def _path(self) -> Path:
        raw = Path(self.model_path)
        if not raw.is_absolute():
            raw = ROOT / raw
        resolved = raw.resolve()
        if raw.is_symlink() or not resolved.is_relative_to(ROOT):
            raise RouterUnavailableError("Router artifact must be a regular project-local file.")
        return resolved

    def train(self, X, y) -> dict:
        values, labels = np.asarray(X, dtype=np.float64), np.asarray(y)
        if values.ndim != 2 or values.shape[1] != len(FEATURES) or not np.isfinite(values).all():
            raise ValueError("Expected finite rows of seven router features.")
        if labels.ndim != 1 or len(labels) != len(values):
            raise ValueError("Expected one binary label per feature row.")
        classes, counts = np.unique(labels, return_counts=True)
        if not np.array_equal(classes, [0, 1]) or counts.min() < 3:
            raise ValueError("Both binary classes need at least three samples for calibration.")
        try:
            from lightgbm import LGBMClassifier
        except ImportError as exc:
            raise RouterUnavailableError("Install the optional router dependency: pip install '.[lightgbm]'") from exc
        classifier = LGBMClassifier(n_estimators=100, num_leaves=15, min_child_samples=10,
                                    learning_rate=.05, random_state=42, n_jobs=1,
                                    deterministic=True, force_col_wise=True, verbosity=-1)
        model = CalibratedClassifierCV(classifier, cv=3, method="sigmoid").fit(values, labels)
        self.model, self._is_trained = model, True
        return {"n_samples": len(labels), "n_features": values.shape[1],
                "training_accuracy": float(np.mean(model.predict(values) == labels)),
                "scope": "Training-set diagnostic; independent evaluation is still required."}

    def predict(self, features) -> float:
        if not self._is_trained or self.model is None:
            raise RouterUnavailableError("LightGBM router is not trained or loaded.")
        try:
            vector = np.asarray(features.to_vector(), dtype=np.float64)
            if vector.shape != (len(FEATURES),) or not np.isfinite(vector).all():
                raise ValueError("Invalid feature vector")
            score = float(self.model.predict_proba(vector.reshape(1, -1))[0][1])
            if not np.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("Invalid routing probability")
            return score
        except Exception as exc:
            raise RouterUnavailableError("LightGBM prediction failed.") from exc

    def save(self) -> None:
        if not self._is_trained or self.model is None:
            raise RouterUnavailableError("Cannot save an untrained router.")
        path = self._path()
        path.parent.mkdir(parents=True, exist_ok=True)
        # Never replace an existing artifact, especially the active embedding router.
        with path.open("xb") as stream:
            pickle.dump({"format": FORMAT, "features": FEATURES, "model": self.model}, stream)

    def load(self) -> None:
        """Load a trusted local artifact; downloaded/user-supplied pickles are not safe inputs."""
        path = self._path()
        self.model, self._is_trained = None, False
        if not path.is_file():
            raise FileNotFoundError(f"LightGBM router artifact not found: {path}")
        try:
            with path.open("rb") as stream:
                artifact = pickle.load(stream)
            if not isinstance(artifact, dict) or artifact.get("format") != FORMAT or artifact.get("features") != FEATURES:
                raise ValueError("Artifact format or feature schema mismatch")
            model = artifact["model"]
            if (getattr(model, "n_features_in_", None) != len(FEATURES)
                    or not np.array_equal(getattr(model, "classes_", None), [0, 1])):
                raise ValueError("Invalid calibrated classifier")
            probe = np.asarray(model.predict_proba(np.zeros((1, len(FEATURES)))), dtype=float)
            if probe.shape != (1, 2) or not np.isfinite(probe).all() or not ((0 <= probe) & (probe <= 1)).all():
                raise ValueError("Invalid classifier output")
            self.model, self._is_trained = model, True
        except Exception as exc:
            raise RouterUnavailableError(f"Unable to load LightGBM router from {path}.") from exc
