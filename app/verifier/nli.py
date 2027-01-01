"""Score equivalence using the lower of the two directional entailment probabilities.

The NLI and cross-encoder verifiers share worker supervision, timeouts and
the parity guard. Compare question-pair performance with
scripts/compare_verifiers.py before selecting an NLI checkpoint.
"""
from __future__ import annotations

import math

from app.verifier.cross_encoder import CrossEncoderVerifier
from app.verifier.nli_math import combined_score
from config.config import load_config

DEFAULT_NLI_MODEL = "cross-encoder/nli-MiniLM2-L6-H768"


class NLIVerifier(CrossEncoderVerifier):
    worker_mode = "nli"

    def __init__(self, model_name: str | None = None, pass_threshold: float | None = None, timeout_ms: int | None = None):
        config = load_config()
        if model_name is None:
            # config.verifier.model_name only names an NLI model when the config says the verifier IS an NLI one
            model_name = config.verifier.model_name if config.verifier.type == "nli" else DEFAULT_NLI_MODEL
        super().__init__(model_name=model_name, pass_threshold=pass_threshold, timeout_ms=timeout_ms)

    @staticmethod
    def _decode(value) -> tuple[float, float]:
        if not isinstance(value, (tuple, list)) or len(value) != 2:
            raise ValueError("NLI worker must return two entailment probabilities.")
        forward, backward = value
        return float(forward), float(backward)

    @staticmethod
    def _valid_score(score) -> bool:
        return len(score) == 2 and all(math.isfinite(value) and 0 <= value <= 1 for value in score)

    def _model_score(self, new_query: str, cached_query: str):
        forward, backward = self._predict_with_timeout(new_query, cached_query)
        return combined_score(forward, backward), {"source": "model", "forward": forward, "backward": backward}
