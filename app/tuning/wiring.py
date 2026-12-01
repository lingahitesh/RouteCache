"""Build the threshold tuner from configuration without using evaluation data."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from .tuner import ThresholdTuner, make_canary

log = logging.getLogger("routecache.tuning")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVALUATION_DIR = PROJECT_ROOT / "eval" / "stress_sets"


def _development_canary(path_value: str | None, embed_fn, verifier):
    """Load an explicitly configured development-only canary dataset."""
    if not path_value:
        return None
    path = Path(path_value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if EVALUATION_DIR in path.parents:
        raise ValueError("Evaluation stress sets cannot be used as tuning canaries.")
    pairs = json.loads(path.read_text(encoding="utf-8"))
    return make_canary(
        pairs,
        embed_fn,
        lambda first, second: verifier.check(
            new_query=first, cached_query=second
        ).verdict == "SAFE",
    )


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
    return ThresholdTuner.from_config(
        tcfg,
        config.cache.t_low,
        config.cache.t_high,
        config.decision.wrong_hit_ceiling,
        config.logging.db_path,
        verifier=verifier,
        canary=canary,
    )
