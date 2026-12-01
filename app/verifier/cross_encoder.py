"""Cross-encoder verifier for borderline semantic-cache hits."""

from concurrent.futures import ThreadPoolExecutor, TimeoutError
import time

from sentence_transformers import CrossEncoder as STCrossEncoder

from app.errors import VerifierUnavailableError
from app.risk.risk import NEGATION_PATTERN, NUMBER_PATTERN, TEMPORAL_PATTERN
from app.verifier.base import VerifierResult
from config.config import load_config


class CrossEncoderVerifier:
    """Verify query equivalence, reserving deterministic rejection for exact high-risk changes."""

    def __init__(
        self,
        model_name: str | None = None,
        pass_threshold: float | None = None,
        timeout_ms: int | None = None,
    ):
        config = load_config()
        self.model_name = model_name or config.verifier.model_name
        self.pass_threshold = pass_threshold or config.verifier.pass_threshold
        self.timeout_seconds = (timeout_ms or config.verifier.timeout_ms) / 1000
        try:
            self.model = STCrossEncoder(self.model_name, max_length=512)
        except Exception as exc:
            raise VerifierUnavailableError(
                f"Unable to load verifier model {self.model_name}."
            ) from exc

    @staticmethod
    def _normalized_matches(pattern, text: str) -> list[str]:
        values = [match.group().strip().lower().replace(",", "") for match in pattern.finditer(text)]
        # Equivalent English negation spellings should not trigger a mismatch.
        return ["not" if value in {"not", "n't", "cannot", "can't", "won't", "don't", "doesn't", "didn't", "isn't", "aren't", "wasn't", "weren't", "hasn't", "haven't", "hadn't", "wouldn't", "shouldn't", "couldn't"} else value for value in values]

    def _deterministic_mismatch(self, new_query: str, cached_query: str) -> str | None:
        """Reject only exact numeric, temporal, and negation changes before model scoring.

        Entity and general math-word matching are deliberately left to the
        cross-encoder: regexes cannot distinguish Japan/China reliably or
        tell `calculate` from `compute` without creating false rejections.
        """
        for reason, pattern in (
            ("number_mismatch", NUMBER_PATTERN),
            ("temporal_mismatch", TEMPORAL_PATTERN),
            ("negation_mismatch", NEGATION_PATTERN),
        ):
            if self._normalized_matches(pattern, new_query) != self._normalized_matches(pattern, cached_query):
                return reason
        return None

    def check(self, new_query: str, cached_query: str) -> VerifierResult:
        """Return SAFE only when deterministic checks and model scoring agree."""
        start = time.time()
        mismatch_reason = self._deterministic_mismatch(new_query, cached_query)
        if mismatch_reason:
            return VerifierResult(
                verdict="UNSAFE",
                score=None,
                detail={"source": "deterministic", "mismatch_type": mismatch_reason},
                latency_ms=(time.time() - start) * 1000,
            )

        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(self.model.predict, [(new_query, cached_query)])
        try:
            scores = future.result(timeout=self.timeout_seconds)
        except TimeoutError as exc:
            future.cancel()
            raise VerifierUnavailableError("Verifier prediction timed out.") from exc
        except Exception as exc:
            raise VerifierUnavailableError("Verifier prediction failed.") from exc
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

        score = float(scores[0])
        return VerifierResult(
            verdict="SAFE" if score >= self.pass_threshold else "UNSAFE",
            score=score,
            detail={"source": "model", "paraphrase_score": score},
            latency_ms=(time.time() - start) * 1000,
        )
