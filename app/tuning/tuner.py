"""
ThresholdTuner — keeps t_low / t_high calibrated from live evidence.

Where the evidence comes from (no user feedback required):
  1. VERIFY-zone requests already run the verifier -> free labels (record_verification).
  2. A random fraction of directly-served SERVE-zone hits is re-checked by the
     verifier in a background task (audit_rate)       -> labels for the "trust it" region.
  3. A small fraction of candidates just BELOW t_low is also checked (explore_rate)
     -> the only way to learn that t_low could safely be lowered.
  Each sampled case carries its sampling probability for inverse-probability weighting.

Safety rails: mode off/shadow/auto, minimum evidence, confidence bounds, smoothing,
fast-tighten / slow-loosen, hard bounds, mandatory canary for automatic changes,
versioned restart checks and rollback to the configured baseline.
"""
from __future__ import annotations

import logging
import hashlib
import json
import random
import threading
from dataclasses import fields
from typing import Callable

from .optimizer import TuneParams, kish_n, next_thresholds, propose, wilson_bounds
from .safety import AutoGuard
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
        self._base = (base_t_low, base_t_high)
        sampling = (audit_rate, explore_rate, explore_margin, retune_every, window)
        if store.semantic_only:
            sampling += ("semantic",)
        self._guard = AutoGuard(self._base, self.P, canary, sampling=sampling)
        self._review_after = None
        self.paused = False
        if mode == "auto":
            self._restore()
            if store.semantic_only and not self.paused:
                saved = store.last_evidence_cursor(self._guard.version)
                if saved is not None and saved <= self._last_eligible_id:
                    self._last_eligible_id = saved
                else:
                    store.save_history(self._low, self._high, mode, "observing", {
                        "guard": self._guard.version, "evidence_through": self._last_eligible_id
                    }, False)

    def _restore(self):
        saved = self.store.last_change()
        if not saved:
            return
        mode, reason, pair, stats = saved
        if reason == "rollback":
            self.paused = True
            return
        if mode != "auto" or reason != "ok" or pair == self._base:
            return
        cursor = stats.get("review_after")
        if (stats.get("guard") != self._guard.version or stats.get("proposed") != list(pair)
                or type(cursor) is not int
                or not 0 <= cursor <= self.store.request_cursor()):
            self.rollback("untrusted_history", previous=pair)
            return
        status, _ = self._check_active(pair)
        if status == "ok" and self._review_failed(cursor):
            status = "review_ceiling"
        if status != "ok":
            self.rollback(status, previous=pair)
            return
        self._low, self._high = pair
        self._review_after = cursor

    def _check_active(self, pair):
        # Replacing a canary requires a fresh approval under the new identity.
        if self.canary is not self._guard.canary:
            return "canary_unavailable", {}
        status, base_stats = self._guard.check(self._base)
        if status != "ok" or pair == self._base:
            return status, base_stats
        info = {}
        status = self._guard.compare(base_stats, pair, info)
        return status, info["canary"]["candidate"]

    def _review_failed(self, cursor):
        review = self.store.reviewed_pairs if self.store.semantic_only else self.store.reviewed_hits
        n, wrong = review(cursor, self.window)
        return n > 0 and n >= self.P.min_n_eff and wrong / n > self.P.ceiling

    def status(self) -> dict:
        """Expose independent rolling review metrics without exposing any query text."""
        def summary(counts):
            n, errors = counts
            rate = errors / n if n else None
            upper = wilson_bounds(rate, n, self.P.z)[1] if n else None
            state = ("unreviewed" if not n else "above_ceiling" if rate > self.P.ceiling
                     else "insufficient" if n < self.P.min_n_eff or upper > self.P.ceiling else "within_ceiling")
            return dict(reviewed=n, failures=errors, rate=rate, upper95=upper, status=state)

        with self._lock:
            canary, stats = self._check_active(self.thresholds())
            return dict(mode=self.mode, paused=self.paused,
                        review_metric="semantic" if self.store.semantic_only else "answer",
                        thresholds=dict(t_low=self._low, t_high=self._high),
                        ceiling=self.P.ceiling, canary=dict(status=canary, **stats),
                        new_observations=self.store.eligible_since(self._last_eligible_id),
                        retune_every=self.retune_every, window=self.window,
                        semantic_reviews=summary(self.store.reviewed_pairs(0, self.window)),
                        answer_reviews=summary(self.store.reviewed_hits(0, self.window, pair_fallback=False)))

    def rollback(self, cause="operator", *, previous=None):
        """Reset immediately and latch automatic changes off, including after restart."""
        if self.mode != "auto":
            raise ValueError("Rollback requires an automatic tuner")
        with self._lock:
            info = {"cause": cause, "previous": previous or self.thresholds()}
            self._low, self._high = self._base
            self._review_after = None
            self.paused = True
            self.store.save_history(*self._base, "auto", "rollback", info, True)
            log.warning("Automatic tuning paused and reset to configured thresholds (%s)", cause)
            return {"t_low": self._low, "t_high": self._high, "applied": True,
                    "reason": "rollback", "info": info}

    @classmethod
    def from_config(cls, tcfg, base_t_low: float, base_t_high: float, ceiling: float, db_path: str,
                    verifier=None, canary=None) -> "ThresholdTuner":
        names = {f.name for f in fields(TuneParams)}
        raw = {k: v for k, v in tcfg.model_dump().items() if k in names}
        for k in ("t_high_bounds", "t_low_bounds"):
            if k in raw:
                raw[k] = tuple(raw[k])
        P = TuneParams(ceiling=ceiling, **raw)
        store = TuningStore(db_path, semantic_only=tcfg.review_metric == "semantic")
        return cls(store, base_t_low, base_t_high, P, mode=tcfg.mode,
                   audit_rate=tcfg.audit_rate, explore_rate=tcfg.explore_rate,
                   explore_margin=tcfg.explore_margin, retune_every=tcfg.retune_every,
                   window=tcfg.window, verifier=verifier, canary=canary)

    # read side (called on every request; must be cheap)
    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    def thresholds(self) -> tuple[float, float]:
        with self._lock:
            return self._low, self._high

    # evidence collection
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
        with self._lock:
            if self._review_after is not None and self._review_failed(self._review_after):
                self.rollback("review_ceiling")
                return
        self._maybe_retune()

    def audit(self, request_id: str, new_query: str, cached_query: str, similarity: float,
              risk_flags: int, propensity: float) -> None:
        """Background task: run the verifier on a sampled case and store the verdict."""
        try:
            r = self.verifier.check(new_query=new_query, cached_query=cached_query)
            self.record_verification(request_id, similarity, r.verdict, r.score, risk_flags, propensity)
        except Exception as e:                                # an audit must never affect users
            log.warning("Tuner audit failed: %s", e)

    # optimisation
    def _maybe_retune(self) -> None:
        if not self.paused and self.store.eligible_since(self._last_eligible_id) >= self.retune_every:
            try:
                self.retune()
            except Exception as e:
                log.warning("Tuner retune failed: %s", e)

    def retune(self, force: bool = False) -> dict | None:
        if self.mode == "off":
            return None
        with self._lock:
            if self.paused:
                return None
            max_eligible_id = self.store.latest_eligible_id()
            if not force and self.store.eligible_since(self._last_eligible_id) < self.retune_every:
                return None
            obs = self.store.observations(self.window)
            low, high = self._low, self._high
            prop = propose(obs, low, high, self.P)
            cand_low, cand_high = next_thresholds(prop, low, high, self.P)
            reason = "ok"

            if self.mode == "auto":
                reason, current = self._check_active((low, high))
                prop.info["proposed"] = [cand_low, cand_high]
                prop.info["canary"] = {"current": current}
                if self._review_after is not None:
                    if reason != "ok":
                        return self.rollback(reason)
                    if self._review_failed(self._review_after):
                        return self.rollback("review_ceiling")
                if reason == "ok" and (low, high) != (cand_low, cand_high):
                    if kish_n([o.weight for o in obs]) < self.P.min_n_eff:
                        reason = "insufficient_evidence"
                    elif cand_low < low:
                        # Do not loosen on the strength of a few high-weight explorations alone.
                        regular = self.store.observations(self.window, exclude_propensity=self.explore_rate)
                        stable = propose(regular, low, high, self.P)
                        if next_thresholds(stable, low, high, self.P)[0] >= low:
                            reason = "unstable_exploration"
                    if reason == "ok":
                        reason = self._guard.compare(current, (cand_low, cand_high), prop.info)
                if reason != "ok":
                    cand_low, cand_high = low, high
            elif self.canary is not None and (cand_high < high or cand_low < low):
                # Preserve the existing shadow preview without applying it.
                cur, new = self.canary(low, high), self.canary(cand_low, cand_high)
                if new["wrong_rate"] > max(cur["wrong_rate"], self.P.ceiling):
                    cand_low, cand_high, reason = low, high, "canary_blocked"
                prop.info["canary"] = {"current": cur, "candidate": new}

            changed = (cand_low, cand_high) != (low, high)
            applied = self.mode == "auto" and changed
            if self.mode == "auto" and self.store.semantic_only:
                prop.info.update(guard=self._guard.version, evidence_through=max_eligible_id)
            if applied:
                cursor = self._review_after if self._review_after is not None else self.store.request_cursor()
                prop.info.update(guard=self._guard.version, review_after=cursor)
            self.store.save_history(cand_low, cand_high, self.mode, reason, prop.info, applied)
            if applied:
                self._low, self._high = cand_low, cand_high
                self._review_after = None if self.thresholds() == self._base else cursor
                log.info("Thresholds t_low %.3f->%.3f  t_high %.3f->%.3f", low, cand_low, high, cand_high)
            self._last_eligible_id = max_eligible_id
            return {"t_low": cand_low, "t_high": cand_high, "applied": applied, "reason": reason, "info": prop.info}


_NEGATIVE_LABELS = {"non_equivalent", "different"}
_POSITIVE_LABELS = {"equivalent"}


def make_canary(pairs: list[dict], embed_fn: Callable[[str], object], safe_fn: Callable[[str, str], bool]):
    """
    Build a fixed-threshold canary from development-only labelled pairs:
    keys query_a, query_b, label in {"equivalent","non_equivalent","different"}; any other label raises, because a
    mislabelled negative would silently count as a correct hit).
    Checks normalization, deterministic conflicts and mandatory verification of
    nonidentical candidates. It assumes large-tier provenance and does not model
    retrieval or adaptive per-query thresholds. Verifier verdicts are computed once.
    """
    import numpy as np
    from app.risk.parity import candidate_conflict, normalize_query
    rows = []
    seen = {}
    for p in pairs:
        a, b = normalize_query(p["query_a"]), normalize_query(p["query_b"])
        if p["label"] not in _NEGATIVE_LABELS | _POSITIVE_LABELS:
            raise ValueError(f"canary: unknown label {p['label']!r} (use 'equivalent' or 'different'/'non_equivalent')")
        bad = p["label"] in _NEGATIVE_LABELS
        if (a, b) in seen:
            if seen[a, b] != bad:
                raise ValueError("canary: contradictory labels for the same query pair")
            continue
        seen[a, b] = bad
        sim = float(np.dot(embed_fn(a), embed_fn(b)))
        if not np.isfinite(sim):
            raise ValueError("canary: embedding similarity must be finite")
        conflict = candidate_conflict(a, b)
        safe = False if conflict else safe_fn(a, b)
        if type(safe) is not bool:
            raise ValueError("canary: verifier must return a boolean verdict")
        rows.append((sim, safe, bad, a == b, conflict))

    def canary(t_low: float, t_high: float) -> dict:
        served = wrong = 0
        for sim, safe, bad, exact, conflict in rows:
            if not conflict and ((sim >= t_high and exact) or (sim >= t_low and safe)):
                served += 1
                wrong += bad
        return {"served": served, "wrong": wrong, "wrong_rate": (wrong / served) if served else 0.0}
    canary.fingerprint = hashlib.sha256(json.dumps([list(seen), rows]).encode()).hexdigest()
    return canary
