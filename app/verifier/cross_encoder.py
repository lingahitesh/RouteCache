"""Cross-encoder verifier using one supervised, restartable inference process."""

import multiprocessing as mp
import threading
import time
import math
from queue import Empty, Full

from sentence_transformers import CrossEncoder as STCrossEncoder

from app.errors import VerifierUnavailableError
from app.pair_preprocessing import load_pair_max_length
from app.risk.parity import candidate_conflict, integer_operation
from app.verifier.nli_math import bidirectional_entailment, entailment_index
from app.verifier.base import VerifierResult
from config.config import load_config


def _id2label(model):
    """The model's own output-label map (e.g. {0: contradiction, 1: entailment, 2: neutral}), or None if it has none."""
    return getattr(getattr(getattr(model, "model", None), "config", None), "id2label", None)


def _worker_main(model_name: str, requests, responses, mode: str = "score") -> None:
    """Load the model once, then process one bounded request at a time. mode "score": one similarity score; "nli": entailment both ways."""
    try:
        # NLI is a separate pretrained mode; score-mode models share the
        # training/calibration settings, including the legacy 96-token default.
        max_length = 512 if mode == "nli" else load_pair_max_length(model_name)
        model = STCrossEncoder(model_name, max_length=max_length)
        ent = entailment_index(_id2label(model)) if mode == "nli" else None
    except Exception as exc:
        responses.put((None, "error", f"model load failed: {exc}"))
        return
    while True:
        item = requests.get()
        if item is None:
            return
        request_id, pair = item
        try:
            if mode == "nli":
                fwd_row, bwd_row = model.predict([pair, (pair[1], pair[0])])
                responses.put((request_id, "score", bidirectional_entailment(fwd_row, bwd_row, ent)))
            else:
                responses.put((request_id, "score", float(model.predict([pair])[0])))
        except Exception as exc:
            responses.put((request_id, "error", str(exc)))


class CrossEncoderVerifier:
    """Verify equivalence with a persistent worker that is replaced after timeout/failure."""

    worker_mode = "score"

    def __init__(self, model_name: str | None = None, pass_threshold: float | None = None, timeout_ms: int | None = None):
        config = load_config()
        self.model_name = model_name or config.verifier.model_name
        self.pass_threshold = config.verifier.pass_threshold if pass_threshold is None else pass_threshold
        configured_timeout = config.verifier.timeout_ms if timeout_ms is None else timeout_ms
        if configured_timeout <= 0:
            raise ValueError("Verifier timeout_ms must be positive.")
        self.timeout_seconds = configured_timeout / 1000
        self._context = mp.get_context("spawn")
        self._requests = None
        self._responses = None
        self._process = None
        self._ready = False
        self._request_id = 0
        self._lock = threading.Lock()  # one in-flight request; queue remains bounded

    @staticmethod
    def _deterministic_mismatch(new_query: str, cached_query: str) -> str | None:
        """Same rule the API applies in every zone (app/risk/parity.py): one definition of "cannot be the same question"."""
        return candidate_conflict(new_query, cached_query)

    @staticmethod
    def _decode(value) -> float:
        return float(value)

    @staticmethod
    def _valid_score(score) -> bool:
        return math.isfinite(score)

    def _start_worker(self) -> None:
        self._requests = self._context.Queue(maxsize=1)
        self._responses = self._context.Queue(maxsize=1)
        self._process = self._context.Process(
            target=_worker_main,
            args=(self.model_name, self._requests, self._responses, self.worker_mode),
            daemon=True,
        )
        self._process.start()

    def _stop_worker(self) -> None:
        self._ready = False
        if self._process is not None and self._process.is_alive():
            self._process.terminate()
            self._process.join(timeout=0.2)
            if self._process.is_alive():
                self._process.kill()
                self._process.join(timeout=0.2)
        for queue in (self._requests, self._responses):
            if queue is not None:
                # A terminated reader cannot drain pending requests. Never
                # block timeout recovery waiting for a queue's feeder thread.
                queue.cancel_join_thread()
                queue.close()
        self._process = self._requests = self._responses = None

    def close(self) -> None:
        """Release the worker during controlled application shutdown/tests."""
        with self._lock:
            self._stop_worker()

    @property
    def ready(self) -> bool:
        return bool(getattr(self, "_ready", False) and self._process is not None and self._process.is_alive())

    def warmup(self) -> None:
        """Exercise loading and inference without the exact-match/guard shortcuts."""
        self._predict_with_timeout("What is a library?", "Define a library.", cold_start=True)

    def _predict_with_timeout(self, new_query: str, cached_query: str, *, cold_start=False) -> float | tuple[float, float]:
        # Loading the checkpoint on CPU may exceed the per-request budget.
        timeout = max(180, self.timeout_seconds) if cold_start else self.timeout_seconds
        deadline = time.monotonic() + timeout
        if not self._lock.acquire(timeout=timeout):
            # Another caller still owns the worker; do not terminate it.
            raise VerifierUnavailableError("Verifier timed out waiting for an available worker.")

        def remaining() -> float:
            budget = deadline - time.monotonic()
            if budget <= 0:
                raise Empty
            return budget

        try:
            remaining()
            if self._process is None or not self._process.is_alive():
                self._stop_worker()
                self._start_worker()
            self._request_id += 1
            request_id = self._request_id
            self._requests.put((request_id, (new_query, cached_query)), timeout=remaining())
            received_id, kind, value = self._responses.get(timeout=remaining())
            remaining()
            if received_id != request_id or kind != "score":
                self._stop_worker()
                raise VerifierUnavailableError(f"Verifier worker failed: {value}")
            try:
                score = self._decode(value)
                valid = self._valid_score(score)
            except (TypeError, ValueError, OverflowError) as exc:
                self._stop_worker()
                raise VerifierUnavailableError("Verifier returned an invalid score.") from exc
            if not valid:
                self._stop_worker()
                raise VerifierUnavailableError("Verifier returned an invalid or nonfinite score.")
            self._ready = True
            return score
        except (Empty, Full) as exc:
            self._stop_worker()
            raise VerifierUnavailableError("Verifier deadline exceeded; worker reset.") from exc
        finally:
            self._lock.release()

    def check(self, new_query: str, cached_query: str) -> VerifierResult:
        start = time.monotonic()
        mismatch_reason = self._deterministic_mismatch(new_query, cached_query)
        if mismatch_reason:
            return VerifierResult(
                verdict="UNSAFE", score=None,
                detail={"source": "deterministic", "mismatch_type": mismatch_reason},
                latency_ms=(time.monotonic() - start) * 1000,
            )
        # A rule score of 1 means identical addition expressions, not a
        # probability from the learned model. All other pairs use inference.
        operation = integer_operation(new_query)
        if operation and operation[0] == "plus" and operation == integer_operation(cached_query):
            return VerifierResult(
                verdict="SAFE", score=1.0,
                detail={"source": "deterministic", "rule": "integer_addition"},
                latency_ms=(time.monotonic() - start) * 1000,
            )
        score, detail = self._model_score(new_query, cached_query)
        return VerifierResult(
            verdict="SAFE" if score >= self.pass_threshold else "UNSAFE",
            score=score,
            detail=detail,
            latency_ms=(time.monotonic() - start) * 1000,
        )

    def _model_score(self, new_query: str, cached_query: str):
        score = self._predict_with_timeout(new_query, cached_query)
        return score, {"source": "model", "paraphrase_score": score}
