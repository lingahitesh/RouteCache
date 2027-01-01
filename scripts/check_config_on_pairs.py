"""
Fresh-data check of the setting that is in config.yaml (t_low, t_high, verifier.pass_threshold). Nothing is tuned or searched.

    python scripts/check_config_on_pairs.py data/pairs/from_logs_batch_02.json
    python scripts/check_config_on_pairs.py data/pairs/from_logs_batch_01.json data/pairs/from_logs_batch_02.json    # pooled

Use held-out labelled pairs. Accepted labels are "equivalent", "different" and
"non_equivalent" (an alias for "different"). Unknown labels stop the check.
Prints how many pairs the deployed setting would serve, how many of those were wrong, and the ~95% upper bound on the wrong rate
against decision.wrong_hit_ceiling. PASS needs the upper bound at or below the ceiling with at least --min-served served pairs.
Reserve eval/stress_sets for evaluation after model and threshold selection.

Uses the configured decision policy and risk thresholds, with supplied candidates
instead of cache retrieval. query_a is the new query; query_b is the cached query.
source_model may be "small" or "large" per pair (default: --source-model).
This checks reuse decisions, not generated-answer quality or cache retrieval.
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.tuning.calibrate import PairFeatures, check_deployed  # noqa: E402
from app.risk.parity import candidate_conflict, normalize_query  # noqa: E402
from app.pair_schema import PAIR_DIRECTION, canonical_label


def load_pairs(paths, source_model="large"):
    """Deduplicate only identical directed candidates under live normalization."""
    pairs, seen = [], {}
    for path in paths:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if not isinstance(data, list):
            raise ValueError(f"{path}: expected a list of pairs")
        for i, p in enumerate(data, 1):
            if not isinstance(p, dict):
                raise ValueError(f"{path}: pair {i} must be an object")
            label = canonical_label(p.get("label"))
            if p.get("pair_direction", PAIR_DIRECTION) != PAIR_DIRECTION or (
                p.get("source") == "log" and p.get("pair_direction") != PAIR_DIRECTION
            ):
                raise ValueError(f"{path}: migrate legacy log direction with scripts/migrate_log_pairs.py before checking")
            if any(not isinstance(p.get(k), str) or not p[k].strip() for k in ("query_a", "query_b")):
                raise ValueError(f"{path}: pair {i} needs two nonempty query strings")
            a, b = normalize_query(p["query_a"]), normalize_query(p["query_b"])
            tier = p.get("source_model", source_model)
            if tier not in ("small", "large"):
                raise ValueError(f"{path}: pair {i} has invalid source_model")
            key = (a, b, tier)
            if key in seen:
                if seen[key] != label:
                    raise ValueError(f"{path}: pair {i} has conflicting labels for the same directed candidate")
                continue
            seen[key] = label
            pairs.append({**p, "label": label, "query_a": a, "query_b": b, "source_model": tier})
    return pairs


def check_pairs(pairs, embed, policy, cfg, *, ceiling=None, min_served=20, progress=None):
    """Run the production guard/risk/policy path, without provider calls or DB writes.

    Any evaluation exception aborts the check; dropping failed rows could produce
    an apparently passing report from an incomplete evaluation.
    """
    import numpy as np
    from app.cache.cache_manager import cache_zone
    from app.cache.models import CacheCandidate, Provenance
    from app.decision.base import Action
    from app.risk.risk import extract, compute_risk_score, resolve_thresholds
    from app.router.features import extract_router_features

    features, decisions, rows, vectors = [], [], [], {}
    def vec(query):
        if query not in vectors:
            vectors[query] = embed(query)
        return vectors[query]

    for i, pair in enumerate(pairs, 1):
        label = canonical_label(pair.get("label"))
        query, cached = normalize_query(pair["query_a"]), normalize_query(pair["query_b"])
        tier = pair.get("source_model", "large")
        if tier not in ("small", "large"):
            raise ValueError(f"Pair {i} has invalid source_model")
        similarity = float(np.dot(vec(query), vec(cached)))
        if not np.isfinite(similarity):
            raise ValueError(f"Pair {i} has nonfinite similarity")
        risk = extract(query, cfg.risk.features)
        risk_score = compute_risk_score(risk)
        low, high = resolve_thresholds(risk, risk_score, cfg.cache.t_low, cfg.cache.t_high,
                                      cfg.risk.policy, cfg.risk.adaptive_slope)
        zone = cache_zone(similarity, low, high, exact_match=query == cached)
        conflict = candidate_conflict(query, cached)
        candidate = CacheCandidate(i, cached, "", similarity,
                                   Provenance(tier, tier, False, datetime.now(timezone.utc)))
        trace = policy.decide(None if conflict else candidate, risk, extract_router_features(query, risk),
                              "MISS" if conflict else zone, risk_score, low, high)
        result = trace.verifier_result
        served = trace.action == Action.SERVE
        score = result.score if result else None
        features.append(PairFeatures(query, cached, int(label == "equivalent"), similarity,
                                     conflict, score, pair.get("category", "")))
        decisions.append(served)
        rows.append({
            "query_a": query, "query_b": cached, "label": label, "source_model": tier,
            "sim": similarity, "zone": zone, "conflict": conflict,
            "thresholds": {"t_low": low, "t_high": high}, "risk_score": risk_score,
            "action": trace.action.value, "served": served, "router_score": trace.router_score,
            "verifier_score": score, "verifier_verdict": result.verdict if result else None,
            "provenance_override": trace.provenance_override,
        })
        if progress:
            progress(i, len(pairs))
    report = check_deployed(features, cfg.cache.t_low, cfg.cache.t_high, cfg.verifier.pass_threshold,
                            cfg.decision.wrong_hit_ceiling if ceiling is None else ceiling,
                            min_served, served_decisions=decisions)
    report.update(policy=cfg.decision.policy, risk_policy=cfg.risk.policy,
                  source_models=sorted({row["source_model"] for row in rows}), rows=rows,
                  scope="Supplied candidate pairs; base config thresholds with risk adjustment. "
                        "No retrieval, live tuner state, answer generation, or answer-quality measurement. "
                        "The confidence bound assumes independent observations; related pairs need group-aware evaluation.")
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs", nargs="+")
    ap.add_argument("--ceiling", type=float, default=None, help="default: decision.wrong_hit_ceiling")
    ap.add_argument("--min-served", type=int, default=20)
    ap.add_argument("--source-model", choices=("small", "large"), default="large",
                    help="candidate provenance when a pair has no source_model (default: large)")
    ap.add_argument("--output", type=Path, help="write the report and per-pair decisions to a NEW JSON file")
    a = ap.parse_args()
    if a.min_served < 1 or (a.ceiling is not None and not 0 <= a.ceiling <= 1):
        ap.error("--min-served must be positive and --ceiling must be between 0 and 1")
    pairs = load_pairs(a.pairs, a.source_model)
    if not pairs:
        print("No labelled pairs found.")
        return 2

    from config.config import load_config
    from app.embeddings.embedder import Embedder
    from app.decision import create_decision_policy
    cfg = load_config()
    ceiling = a.ceiling if a.ceiling is not None else cfg.decision.wrong_hit_ceiling
    policy, output = None, None
    try:
        output = a.output.open("x", encoding="utf-8") if a.output else None
        embedder = Embedder()
        policy = create_decision_policy()
        def progress(i, total):
            if i % 25 == 0 or i == total:
                print(f"Checked {i}/{total} candidate pairs", flush=True)
        r = check_pairs(pairs, embedder.embed, policy, cfg, ceiling=ceiling,
                        min_served=a.min_served, progress=progress)
        if output:
            json.dump(r, output, indent=2, ensure_ascii=False)
    finally:
        if output:
            output.close()
        if policy is not None:
            policy.verifier.close()

    print(f"\n{r['n_pairs']} labelled pairs ({r['positives']} equivalent, {r['n_pairs'] - r['positives']} different)")
    print(f"Setting: t_low={r['t_low']}  t_high={r['t_high']}  pass_threshold={r['pass_threshold']}   ceiling={ceiling:.1%}")
    print(f"Policy: {r['policy']} / risk={r['risk_policy']}; candidate source(s): {', '.join(r['source_models'])}")
    print(r["scope"])
    print(f"Served {r['served']}   wrong {r['wrong']}   hit rate {r['hit_rate']:.1%}" if r["hit_rate"] is not None else f"Served {r['served']}")
    if r["wrong_rate_upper"] is not None:
        print(f"Wrong rate {r['wrong_rate']:.2%}   95% upper bound {r['wrong_rate_upper']:.2%}")
    print(f"Guard stopped {r['guard_blocked_different']} different pairs and wrongly stopped {r['guard_blocked_equivalent']} equivalent ones")
    for w in r["wrong_pairs"]:
        print(f"  WRONG HIT  sim={w['sim']} verifier={w['verifier_score']}\n    new:    {w['query_a']}\n    cached: {w['query_b']}")
    msg = {"PASS": f"PASS: upper bound is at or below {ceiling:.1%}.",
           "TOO_FEW": f"TOO FEW served pairs ({r['served']} < {a.min_served}): collect more before judging.",
           "FAIL": f"FAIL: upper bound is above {ceiling:.1%}. Read each wrong hit above before changing anything."}[r["verdict"]]
    print("\n" + msg)
    return 0 if r["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
