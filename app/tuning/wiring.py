"""Builds the tuner from config.yaml. Imported once from routes.py."""
from __future__ import annotations

import json
import logging
from pathlib import Path

from .tuner import ThresholdTuner, make_canary

log = logging.getLogger("routecache.tuning")
PAIRS = Path(__file__).resolve().parents[2] / "eval" / "stress_sets" / "adversarial_pairs.json"


def build_tuner(config, embed_fn, verifier) -> ThresholdTuner:
    tcfg = config.tuning
    canary = None
    if tcfg.mode != "off" and tcfg.use_canary and PAIRS.exists():
        try:
            pairs = json.loads(PAIRS.read_text(encoding="utf-8"))
            canary = make_canary(pairs, embed_fn,
                                 lambda a, b: verifier.check(new_query=a, cached_query=b).verdict == "SAFE")
            log.info("Tuner canary built from %d labelled pairs", len(pairs))
        except Exception as e:                       # a broken canary must not stop the server
            log.warning("Tuner canary unavailable: %s", e)
    return ThresholdTuner.from_config(
        tcfg, config.cache.t_low, config.cache.t_high, config.decision.wrong_hit_ceiling,
        config.logging.db_path, verifier=verifier, canary=canary)
