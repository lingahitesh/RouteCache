"""
Expected token counts per model, learned from real calls instead of the fixed 500-in / 200-out guess.

Two sources of truth, in this order:
  1. every successful model call (observe), kept as a running mean over roughly the last WINDOW calls;
  2. at start-up, the usage stored with each cache entry (cache_entries.generation_tokens_in/out), so a restart does not
     forget what the models really cost.
Until a model has MIN_SAMPLES real calls, the pooled mean of both models is used; with no data at all, the old
500/200 default, and the source is reported as "default" so nobody mistakes a guess for a measurement.

Pure Python, thread-safe, no I/O: unit-tested in tests/test_token_estimator.py.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass


@dataclass
class _Usage:
    n: int = 0
    mean_in: float = 0.0
    mean_out: float = 0.0


@dataclass(frozen=True)
class TokenEstimate:
    tokens_in: float
    tokens_out: float
    source: str        # "observed" | "pooled" | "default", plus "+entry" when the output length came from the cached answer


class TokenEstimator:
    def __init__(self, default_in: int = 500, default_out: int = 200, window: int = 50, min_samples: int = 5):
        self.default_in, self.default_out = default_in, default_out
        self.window, self.min_samples = max(1, window), max(1, min_samples)
        self._usage: dict[str, _Usage] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _valid(tokens_in, tokens_out) -> bool:
        return (isinstance(tokens_in, (int, float)) and isinstance(tokens_out, (int, float))
                and not isinstance(tokens_in, bool) and tokens_in >= 0 and tokens_out >= 0 and (tokens_in + tokens_out) > 0)

    def observe(self, model_key: str, tokens_in, tokens_out) -> bool:
        """Record one real call. Returns False (and records nothing) for missing or impossible counts, such as a failed call."""
        if not self._valid(tokens_in, tokens_out):
            return False
        with self._lock:
            u = self._usage.setdefault(model_key, _Usage())
            u.n += 1
            step = 1.0 / min(u.n, self.window)          # plain mean at first, then a moving average
            u.mean_in += (tokens_in - u.mean_in) * step
            u.mean_out += (tokens_out - u.mean_out) * step
        return True

    def warm_start(self, summary: dict[str, tuple[int, float, float]]) -> None:
        """summary: {model_key: (n_entries, mean_in, mean_out)} from the cache. Never overrides calls already observed."""
        with self._lock:
            for key, (n, mean_in, mean_out) in summary.items():
                if key in self._usage and self._usage[key].n > 0:
                    continue
                if n and self._valid(mean_in, mean_out):
                    self._usage[key] = _Usage(int(n), float(mean_in), float(mean_out))

    def estimate(self, model_key: str, entry_tokens_out: int | None = None) -> TokenEstimate:
        """
        Expected tokens for one call to model_key. If a similar cached answer exists, its recorded output length is the best
        predictor of this answer's length, so it replaces the model average for the output side.
        """
        with self._lock:
            own = self._usage.get(model_key)
            total_n = sum(u.n for u in self._usage.values())
            if own and own.n >= self.min_samples:
                tin, tout, source = own.mean_in, own.mean_out, "observed"
            elif total_n >= self.min_samples:
                tin = sum(u.mean_in * u.n for u in self._usage.values()) / total_n
                tout = sum(u.mean_out * u.n for u in self._usage.values()) / total_n
                source = "pooled"
            else:
                tin, tout, source = float(self.default_in), float(self.default_out), "default"
        if isinstance(entry_tokens_out, (int, float)) and not isinstance(entry_tokens_out, bool) and entry_tokens_out >= 0:
            tout, source = float(entry_tokens_out), source + "+entry"
        return TokenEstimate(tin, tout, source)

    def describe(self) -> dict:
        with self._lock:
            return {k: {"n": u.n, "mean_in": round(u.mean_in, 1), "mean_out": round(u.mean_out, 1)} for k, u in self._usage.items()}
