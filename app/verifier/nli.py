"""
NLI verifier: bidirectional entailment between the new query and the cached query.

    forward  = P(entailment | premise=new,    hypothesis=cached)
    backward = P(entailment | premise=cached, hypothesis=new)
    score    = min(forward, backward)            SAFE only if score >= pass_threshold

It reuses the supervised worker process, the timeout/restart handling and the deterministic parity guard of
CrossEncoderVerifier; only the model call and the scoring differ. NLI models are trained on statements, not questions,
so whether this beats a similarity cross-encoder on YOUR pairs is an empirical question (RQ2): measure it with
scripts/compare_verifiers.py before switching verifier.type.

To use it:   verifier:  type: "nli"   model_name: "cross-encoder/nli-MiniLM2-L6-H768"   pass_threshold: <from calibration>

Traceability: FR-2.6 (C1), RQ2
"""
from __future__ import annotations

import time

from app.verifier.base import VerifierResult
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
        forward, backward = value
        return float(forward), float(backward)

    def check(self, new_query: str, cached_query: str) -> VerifierResult:
        start = time.monotonic()
        mismatch_reason = self._deterministic_mismatch(new_query, cached_query)
        if mismatch_reason:
            return VerifierResult(
                verdict="UNSAFE", score=None,
                detail={"source": "deterministic", "mismatch_type": mismatch_reason},
                latency_ms=(time.monotonic() - start) * 1000,
            )
        forward, backward = self._predict_with_timeout(new_query, cached_query)
        score = combined_score(forward, backward)
        return VerifierResult(
            verdict="SAFE" if score >= self.pass_threshold else "UNSAFE",
            score=score,
            detail={"source": "model", "forward": forward, "backward": backward},
            latency_ms=(time.monotonic() - start) * 1000,
        )
