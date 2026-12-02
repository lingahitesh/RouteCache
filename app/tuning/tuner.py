"""
ThresholdTuner — keeps t_low / t_high calibrated from live evidence.

Where the evidence comes from (no user feedback required):
  1. VERIFY-zone requests already run the verifier -> free labels (record_verification).
  2. A random fraction of directly-served SERVE-zone hits is re-checked by the
     verifier in a background task (audit_rate)       -> labels for the "trust it" region.
  3. A small fraction of candidates just BELOW t_low is also checked (explore_rate)
     -> the only way to learn that t_low could safely be lowered.
  Each sampled case carries its sampling probability, so estimates stay unbiased.

Safety rails: mode off/shadow/auto, minimum evidence, confidence bounds, smoothing,
fast-tighten / slow-loosen, hard bounds, optional canary on labelled offline pairs,
full history in SQLite, restore-on-restart.
"""
from __future__ import annotations

import logging
import random
import threading
from dataclasses import fields
from typing import Callable

from .optimizer import TuneParams, next_thresholds, propose
from .store import TuningStore

log = logging.getLogger("routecache.tuning")


class ThresholdTuner:
    def __init__(self, store: TuningStore, base_t_low: float, base_t_high: float,
                 params: TuneParams | None = None, *, mode: str = "off",
                 audit_rate: float = 0.10, explore_rate: float = 0.05, explore_margin: float = 0.05,
                 retune_every: int = 50, window: int = 3000,
                 verifier=None, canary: Callable[[float, float], dict] | None = None,
                 rng: random.Random | None = None):
        assert mode in ("off", "shadow", "auto")
        self.store, self.P, self.mode = store, params or TuneParams(), mode
        self.audit_rate, self.explore_rate, self.explore_margin = audit_rate, explore_rate, explore_margin
        self.retune_every, self.window = retune_every, window
        self.verifier, self.canary = verifier, canary
        self._rng = rng or random.Random()
        self._lock = threading.RLock()
        self._low, self._high = base_t_low, base_t_high
        self._last_eligible_id = store.latest_eligible_id()
        if mode == "auto":                                   # survive restarts
            saved = store.latest_applied()
            if saved:
                self._low, self._high = saved
                log.info("Tuner restored thresholds t_low=%.3f t_high=%.3f", *saved)

    @classmethod
    def from_config(cls, tcfg, base_t_low: float, base_t_high: float, ceiling: float, db_path: str,
                    verifier=None, canary=None) -> "ThresholdTuner":
        names = {f.name for f in fields(TuneParams)}
        raw = {k: v for k, v in tcfg.model_dump().items() if k in names}
        for k in ("t_high_bounds", "t_low_bounds"):
            if k in raw:
                raw[k] = tuple(raw[k])
        P = TuneParams(ceiling=ceiling, **raw)
        return cls(TuningStore(db_path), base_t_low, base_t_high, P, mode=tcfg.mode,
                   audit_rate=tcfg.audit_rate, explore_rate=tcfg.explore_rate,
                   explore_margin=tcfg.explore_margin, retune_every=tcfg.retune_every,
                   window=tcfg.window, verifier=verifier, canary=canary)

    # ── read side (called on every request; must be cheap) ───────────
    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    def thresholds(self) -> tuple[float, float]:
        with self._lock:
            return self._low, self._high

    # ── evidence collection ──────────────────────────────────────────
    def audit_propensity(self, similarity: float, served_unverified: bool,
                         eff_t_low: float, eff_t_high: float) -> float | None:
        """Return the sampling probability if this case should be audited, else None."""
        if not self.enabled or self.verifier is None:
            return None
        if served_unverified:
            p = self.audit_rate
        elif eff_t_low - self.explore_margin <= similarity < eff_t_low:
            p = self.explore_rate
        else:
            return None
        return p if self._rng.random() < p else None

    def record_verification(self, request_id: str | None, similarity: float, verdict: str, score: float | None,
                            risk_flags: int, propensity: float = 1.0) -> None:
        if not self.enabled:
            return
        self.store.add_observation(similarity, verdict == "SAFE", "verifier", propensity, request_id, risk_flags, score)
        self._maybe_retune()

    def record_gold(self, request_id: str | None, similarity: float, correct: bool,
                    source: str = "judge", risk_flags: int = 0) -> None:
        """Ground-truth label (LLM judge, human, offline pair). Weighted higher than verifier labels."""
        if not self.enabled:
            return
        self.store.add_observation(similarity, correct, source, 1.0, request_id, risk_flags)
        self._maybe_retune()

    def audit(self, request_id: str, new_query: str, cached_query: str, similarity: float,
              risk_flags: int, propensity: float) -> None:
        """Background task: run the verifier on a sampled case and store the verdict."""
        try:
            r = self.verifier.check(new_query=new_query, cached_query=cached_query)
            self.record_verification(request_id, similarity, r.verdict, r.score, risk_flags, propensity)
        except Exception as e:                                # an audit must never affect users
            log.warning("Tuner audit failed: %s", e)

    # ── optimisation ─────────────────────────────────────────────────
    def _maybe_retune(self) -> None:
        if self.store.latest_eligible_id() - self._last_eligible_id >= self.retune_every:
            try:
                self.retune()
            except Exception as e:
                log.warning("Tuner retune failed: %s", e)

    def retune(self, force: bool = False) -> dict | None:
        if self.mode == "off":
            return None
        with self._lock:
            max_eligible_id = self.store.latest_eligible_id()
            if not force and max_eligible_id - self._last_eligible_id < self.retune_every:
                return None
            obs = self.store.observations(self.window)
            low, high = self._low, self._high
            prop = propose(obs, low, high, self.P)
            cand_low, cand_high = next_thresholds(prop, low, high, self.P)
            reason = "ok"

            loosening = cand_high < high or cand_low < low
            if loosening and self.canary is not None:
                cur, new = self.canary(low, high), self.canary(cand_low, cand_high)
                if new["wrong_rate"] > max(cur["wrong_rate"], self.P.ceiling):
                    cand_low, cand_high, reason = low, high, "canary_blocked"
                prop.info["canary"] = {"current": cur, "candidate": new}

            changed = (cand_low, cand_high) != (low, high)
            applied = self.mode == "auto" and changed
            self.store.save_history(cand_low, cand_high, self.mode, reason, prop.info, applied)
            if applied:
                self._low, self._high = cand_low, cand_high
                log.info("Thresholds t_low %.3f->%.3f  t_high %.3f->%.3f", low, cand_low, high, cand_high)
            self._last_eligible_id = max_eligible_id
            return {"t_low": cand_low, "t_high": cand_high, "applied": applied, "reason": reason, "info": prop.info}


def make_canary(pairs: list[dict], embed_fn: Callable[[str], object], safe_fn: Callable[[str, str], bool]):
    """
    Build a canary from labelled pairs (e.g. eval/stress_sets/adversarial_pairs.json:
    keys query_a, query_b, label in {"equivalent","non_equivalent"}).
    Replays each pair through the zone rules for given thresholds and reports the
    wrong-hit rate on that fixed set. Verifier verdicts are computed once.
    """
    import numpy as np
    rows = []
    for p in pairs:
        a, b = p["query_a"], p["query_b"]
        sim = float(np.dot(embed_fn(a), embed_fn(b)))
        rows.append((sim, bool(safe_fn(a, b)), p["label"] == "non_equivalent"))

    def canary(t_low: float, t_high: float) -> dict:
        served = wrong = 0
        for sim, safe, bad in rows:
            if sim >= t_high or (sim >= t_low and safe):
                served += 1
                wrong += bad
        return {"served": served, "wrong": wrong, "wrong_rate": (wrong / served) if served else 0.0}
    return canary
