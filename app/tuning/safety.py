"""Admission checks for automatic cache threshold changes."""

from dataclasses import asdict
import hashlib
import json
import logging
import math

from .optimizer import wilson_bounds

log = logging.getLogger("routecache.tuning")


class AutoGuard:
    def __init__(self, base, params, canary, *, sampling=()):
        self.base = base
        self.params = params
        self.canary = canary
        fingerprint = getattr(canary, "fingerprint", None)
        identity = [1, base, asdict(params), sampling, fingerprint if isinstance(fingerprint, str) else None]
        self.version = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

    def valid(self, pair):
        low, high = pair
        p = self.params
        # A configured boundary (e.g. 1.0) may lie outside the movement limits.
        for value, base, bounds in zip(pair, self.base, (p.t_low_bounds, p.t_high_bounds)):
            if type(value) not in (int, float) or not 0 <= value <= 1:
                return False
            if not min(base, bounds[0]) <= value <= max(base, bounds[1]):
                return False
        return high - low >= p.min_gap - 1e-9

    def check(self, pair):
        """Require internally consistent counts and sufficient evidence at the candidate."""
        if not self.valid(pair):
            return "invalid_thresholds", {}
        if self.canary is None:
            return "canary_unavailable", {}
        try:
            result = self.canary(*pair)
            n, errors, reported = result["served"], result["wrong"], result["wrong_rate"]
            if (type(n) is not int or type(errors) is not int or not 0 <= errors <= n
                    or type(reported) not in (int, float)
                    or not math.isclose(reported, errors / n if n else 0.0)):
                return "canary_invalid", {}
        except Exception as exc:
            log.warning("Canary evaluation failed (%s)", type(exc).__name__)
            return "canary_unavailable", {}
        upper = wilson_bounds(reported, n, self.params.z)[1]
        stats = dict(served=n, wrong=errors, wrong_rate=reported, upper=upper)
        if reported > self.params.ceiling:
            return "canary_blocked", stats
        if not n or n < self.params.min_n_eff or upper > self.params.ceiling:
            return "canary_insufficient", stats
        return "ok", stats

    def compare(self, current, candidate, info):
        """Check the absolute error budget and regression against the active setting."""
        status, new = self.check(candidate)
        info["canary"] = {"current": current, "candidate": new}
        if status == "ok" and new["wrong_rate"] > current["wrong_rate"]:
            return "canary_blocked"
        return status
