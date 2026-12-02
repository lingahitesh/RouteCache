"""Cross-encoder verifier for borderline semantic-cache hits."""

import multiprocessing as mp
import time
from queue import Empty

from sentence_transformers import CrossEncoder as STCrossEncoder

from app.errors import VerifierUnavailableError
from app.risk.risk import NEGATION_PATTERN, NUMBER_PATTERN, TEMPORAL_PATTERN
from app.verifier.base import VerifierResult
from config.config import load_config


def _predict_in_worker(model_name: str, pair: tuple[str, str], result_queue) -> None:
    """Run model inference in a process that can be terminated on deadline."""
    try:
        model = STCrossEncoder(model_name, max_length=512)
        result_queue.put(("score", float(model.predict([pair])[0])))
    except Exception as exc:
        result_queue.put(("error", str(exc)))


class CrossEncoderVerifier:
    """Verify query equivalence with a killable, timeout-bounded inference worker."""

    def __init__(self, model_name: str | None = None, pass_threshold: float | None = None, timeout_ms: int | None = None):
        config = load_config()
        self.model_name = model_name or config.verifier.model_name
        self.pass_threshold = pass_threshold or config.verifier.pass_threshold
        configured_timeout = config.verifier.timeout_ms if timeout_ms is None else timeout_ms
        if configured_timeout <= 0:
            raise ValueError("Verifier timeout_ms must be positive.")
        self.timeout_seconds = configured_timeout / 1000

    @staticmethod
    def _normalized_matches(pattern, text: str) -> list[str]:
        values = [match.group().strip().lower().replace(",", "") for match in pattern.finditer(text)]
        negations = {"not", "n't", "cannot", "can't", "won't", "don't", "doesn't", "didn't", "isn't", "aren't", "wasn't", "weren't", "hasn't", "haven't", "hadn't", "wouldn't", "shouldn't", "couldn't"}
        return ["not" if value in negations else value for value in values]

    def _deterministic_mismatch(self, new_query: str, cached_query: str) -> str | None:
        """Reject only exact numeric, temporal, and negation changes before scoring."""
        for reason, pattern in (("number_mismatch", NUMBER_PATTERN), ("temporal_mismatch", TEMPORAL_PATTERN), ("negation_mismatch", NEGATION_PATTERN)):
            if self._normalized_matches(pattern, new_query) != self._normalized_matches(pattern, cached_query):
                return reason
        return None

    def _predict_with_timeout(self, new_query: str, cached_query: str) -> float:
        context = mp.get_context("spawn")
        result_queue = context.Queue(maxsize=1)
        process = context.Process(
            target=_predict_in_worker,
            args=(self.model_name, (new_query, cached_query), result_queue),
        )
        start = time.monotonic()
        process.start()
        process.join(self.timeout_seconds)
        try:
            if process.is_alive():
                process.terminate()
                process.join()
                raise VerifierUnavailableError("Verifier prediction timed out.")
            try:
                kind, value = result_queue.get_nowait()
            except Empty as exc:
                raise VerifierUnavailableError("Verifier worker exited without a result.") from exc
            if kind != "score":
                raise VerifierUnavailableError(f"Verifier prediction failed: {value}")
            return float(value)
        finally:
            if process.is_alive():
                process.terminate()
                process.join()
            result_queue.close()
            result_queue.join_thread()

    def check(self, new_query: str, cached_query: str) -> VerifierResult:
        """Return SAFE only when deterministic checks and model scoring agree."""
        start = time.monotonic()
        mismatch_reason = self._deterministic_mismatch(new_query, cached_query)
        if mismatch_reason:
            return VerifierResult(
                verdict="UNSAFE", score=None,
                detail={"source": "deterministic", "mismatch_type": mismatch_reason},
                latency_ms=(time.monotonic() - start) * 1000,
            )
        try:
            score = self._predict_with_timeout(new_query, cached_query)
        except VerifierUnavailableError:
            raise
        except Exception as exc:
            raise VerifierUnavailableError("Verifier prediction failed.") from exc
        return VerifierResult(
            verdict="SAFE" if score >= self.pass_threshold else "UNSAFE",
            score=score,
            detail={"source": "model", "paraphrase_score": score},
            latency_ms=(time.monotonic() - start) * 1000,
        )
