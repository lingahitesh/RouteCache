"""Build the threshold tuner from configuration without using evaluation data."""

from __future__ import annotations

import logging
from pathlib import Path

from app.pair_schema import development_pairs
from .tuner import ThresholdTuner, make_canary

log = logging.getLogger("routecache.tuning")
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _development_canary(path_value: str | None, embed_fn, verifier):
    """Load an explicitly configured development-only canary dataset."""
    if not path_value:
        return None
    path = Path(path_value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    pairs = development_pairs(path)
    batch = getattr(getattr(embed_fn, "__self__", None), "embed_batch", None)
    if callable(batch) and pairs:
        from app.risk.parity import normalize_query
        texts = list(dict.fromkeys(normalize_query(p[key]) for p in pairs for key in ("query_a", "query_b")))
        vectors = dict(zip(texts, batch(texts), strict=True))
        embed_fn = vectors.__getitem__

    def safe(first, second):
        decision = verifier.check(new_query=first, cached_query=second).verdict
        if decision not in ("SAFE", "UNSAFE"):
            raise ValueError("Invalid verifier verdict in development canary")
        return decision == "SAFE"

    return make_canary(pairs, embed_fn, safe)


def build_tuner(config, embed_fn, verifier) -> ThresholdTuner:
    tcfg = config.tuning
    canary = None
    if tcfg.mode != "off" and tcfg.use_canary:
        try:
            canary = _development_canary(tcfg.canary_path, embed_fn, verifier)
            if canary:
                log.info("Development tuning canary loaded from %s", tcfg.canary_path)
        except Exception as exc:
            # Tuning must never silently fall back to the held-out test set.
            log.warning("Development tuner canary unavailable: %s", exc)
    if tcfg.mode == "auto" and canary is None:
        log.warning("No development canary available. Automatic threshold changes are blocked.")
    return ThresholdTuner.from_config(
        tcfg,
        config.cache.t_low,
        config.cache.t_high,
        config.decision.wrong_hit_ceiling,
        config.logging.db_path,
        verifier=verifier,
        canary=canary,
    )
