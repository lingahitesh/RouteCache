"""Simulate successful provider responses with source IDs. Never fabricate answers."""
import argparse
import os
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from score_candidates import ROOT, save
from eval.finalization import read_json, verify_frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--study", type=Path, required=True)
    opt = parser.parse_args()
    verify_frozen(opt.run)
    queries = read_json(opt.study / "routes.json")
    assert [{k:v for k,v in q.items() if k!="p_large"} for q in queries] == read_json(opt.run/"workload.json")
    from app.cache.faiss_index import FaissIndex
    from app.cache.cache_manager import cache_zone
    from app.cache.models import CacheCandidate, Provenance
    from app.decision import create_decision_policy
    from app.embeddings.embedder import Embedder
    from app.risk.parity import candidate_conflict, normalize_query
    from app.risk.risk import extract, compute_risk_score, resolve_thresholds
    from app.router.features import extract_router_features
    from config.config import load_config
    cfg = load_config()
    embedder = Embedder()
    vectors = [embedder.embed(normalize_query(q["query"])) for q in queries]
    policy = create_decision_policy()
    rng = random.Random(42)
    rows = []
    try:
        for arm in ("full", "always_small", "always_large", "random", "router_only",
                    "exact", "unverified", "verified_fixed"):
            index = FaissIndex(embedder.dimension)
            stored = {}
            for phase in ("initial", "warm"):
                counts = Counter()
                for i, q in enumerate(queries):
                    text = normalize_query(q["query"])
                    route = "large" if q["p_large"] >= cfg.router.threshold else "small"
                    match = None
                    score = None
                    verified = False
                    if arm.startswith("always_"):
                        route = arm.split("_")[1]
                    elif arm == "random":
                        route = rng.choice(["small", "large"])
                    elif arm == "exact":
                        match = i if i in stored else None
                    elif arm != "router_only" and stored:
                        j, score = index.search(vectors[i], cfg.cache.top_k)[0]
                        cached = normalize_query(queries[j]["query"])
                        if arm == "unverified":
                            if score >= cfg.cache.t_low:
                                match = j
                        else:
                            risk = extract(text, cfg.risk.features)
                            level = compute_risk_score(risk)
                            low, high = resolve_thresholds(risk, level, cfg.cache.t_low, cfg.cache.t_high,
                                "fixed" if arm == "verified_fixed" else cfg.risk.policy, cfg.risk.adaptive_slope)
                            if score >= low and not candidate_conflict(text, cached):
                                tier = stored[j]
                                candidate = CacheCandidate(j, cached, "", score,
                                    Provenance(tier, tier, False, datetime.now(timezone.utc)))
                                zone = cache_zone(score, low, high, exact_match=text == cached)
                                trace = policy.decide(candidate, risk, extract_router_features(text,risk),
                                                      zone, level, low, high)
                                verified = trace.verifier_result is not None
                                if trace.action.value == "serve":
                                    match = j
                                else:
                                    route = trace.action.value
                    if match is not None:
                        route = "cache"
                    elif arm in {"full", "exact", "unverified", "verified_fixed"} and i not in stored:
                        index.add(i, vectors[i])
                        stored[i] = route
                    assert route in ("small","large","cache")
                    counts[route] += 1
                    # Only the seed and paraphrase in one group are labelled interchangeable.
                    wrong = match is not None and match != i and (
                        queries[match]["group"] != q["group"] or
                        "different" in (queries[match]["kind"], q["kind"]))
                    rows.append(dict(arm=arm, phase=phase, id=q["id"], group=q["group"], route=route,
                                     source=queries[match]["id"] if match is not None else None,
                                     sim=score, verified=verified, label_mismatch=wrong))
                print(arm, phase, counts, flush=True)
    finally:
        policy.verifier.close()
    save(opt.study / "simulated_routes.json", rows)


if __name__ == "__main__":
    main()
