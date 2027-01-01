"""Replay frozen settings on development data, without starting RouteCache or a provider."""
import argparse
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")


def run(output):
    import numpy as np
    from app.embeddings.embedder import Embedder
    from app.pair_schema import development_pairs, pair_key
    from app.risk.parity import candidate_conflict
    from app.risk.risk import compute_risk_score, extract, resolve_thresholds
    from app.tuning.tuner import make_canary
    from app.tuning.optimizer import wilson_bounds, TuneParams
    from app.verifier import create_verifier
    from config.config import load_config

    cfg = load_config()
    assert (cfg.tuning.mode, cfg.cache.t_low, cfg.cache.t_high) == ("shadow", .82, 1.)
    assert cfg.verifier.pass_threshold == .9999
    scenarios = {"configured": (.82, 1.), "shadow_step": (.815, 1.),
                 "saved_start": (.847, .93), "saved_step": (.842, .948)}
    dev = development_pairs(ROOT / "data/pairs/dev.json")
    logs = development_pairs(ROOT / "data/pairs/from_logs_batch_02.json")
    batches = {"log_batch_02": logs}
    for source in ("paws", "qqp"):
        batches[source] = random.Random(42).sample([p for p in dev if p["source"] == source], 256)
    previous = development_pairs(ROOT / "data/pairs/from_logs_batch_01.json")
    shared = {q for p in previous for q in pair_key(p)}
    groups = development_pairs(ROOT / "data/pairs/from_groups.json")
    train = development_pairs(ROOT / "data/pairs/ft_train.json")
    training_queries = {q for p in groups + train for q in pair_key(p)}
    output.mkdir(exist_ok=False, parents=True)
    encoder = Embedder()
    verifier = create_verifier()
    try:
        verifier.warmup()
        results = {}
        for name, pairs in batches.items():
            print("Checking", name, len(pairs), flush=True)
            verdicts = {}
            vectors = {}
            def embed(q):
                if q not in vectors:
                    vectors[q] = encoder.embed(q)
                return vectors[q]

            def safe(a, b):
                if (a, b) not in verdicts:
                    verdicts[a, b] = verifier.check(a, b).verdict == "SAFE"
                return verdicts[a, b]

            fixed = make_canary(pairs, embed, safe)
            summary = {"pairs": len(pairs), "labels": Counter(p["label"] for p in pairs),
                       "query_shared_with_batch_01": sum(bool(shared.intersection(pair_key(p))) for p in pairs),
                       "query_shared_with_training_files": sum(bool(training_queries.intersection(pair_key(p))) for p in pairs),
                       "fixed": {}, "adaptive": {}}
            baseline = set()
            for scenario, (low, high) in scenarios.items():
                summary["fixed"][scenario] = fixed(low, high)
                hits, errors, checks = set(), set(), 0
                for i, pair in enumerate(pairs):
                    a, b = pair_key(pair)
                    if candidate_conflict(a, b):
                        continue
                    risk = extract(a)
                    lo, hi = resolve_thresholds(risk, compute_risk_score(risk), low, high,
                                                cfg.risk.policy, cfg.risk.adaptive_slope)
                    sim = float(np.dot(embed(a), embed(b)))
                    if sim < lo:
                        continue
                    if a != b or (sim < hi and not np.isclose(sim, 1, rtol=0, atol=1e-6)):
                        checks += 1
                        if not safe(a, b):
                            continue
                    hits.add(i)
                    if pair["label"] == "different":
                        errors.add(i)
                if scenario == "configured":
                    baseline = hits
                n = len(hits)
                rate = len(errors) / n if n else None
                summary["adaptive"][scenario] = dict(
                    served=n, incompatible=len(errors), wrong_rate=rate, verifier_checks=checks,
                    added=len(hits - baseline), removed=len(baseline - hits),
                    added_incompatible=len(errors - baseline),
                    descriptive_upper=wilson_bounds(rate, n, TuneParams().z)[1] if n else None)
            results[name] = summary
            print(name, summary["adaptive"]["configured"], flush=True)
            with (output / f"{name}.json").open("x", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
        with (output / "pairs.json").open("x", encoding="utf-8") as f:
            json.dump(dict(scenarios=scenarios, results=results), f, indent=2)
    finally:
        verifier.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
