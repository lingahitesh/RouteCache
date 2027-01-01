"""
Offline front-end for the threshold tuner. Run from the project root.

  python scripts/tune_thresholds.py status
  python scripts/tune_thresholds.py propose [--window 3000]       # dry run, changes nothing
  python scripts/tune_thresholds.py rollback                       # stopped worker: reset and pause auto
  python scripts/tune_thresholds.py resume                         # stopped worker: clear pause at configured baseline
  python scripts/tune_thresholds.py seed-pairs data/calibration_seed_pairs.json
  python scripts/tune_thresholds.py router [--miss-penalty 0.001]  # router threshold from data/router_labels.json

Use --db/--t-low/--t-high to skip loading config.yaml.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.tuning.optimizer import TuneParams, next_thresholds, optimize_router_threshold, propose  # noqa: E402
from app.tuning.store import TuningStore  # noqa: E402


def load_base(a):
    if a.db and a.t_low is not None and a.t_high is not None:
        return a.db, a.t_low, a.t_high, 0.02, None
    from config.config import load_config
    cfg = load_config()
    return a.db or cfg.logging.db_path, cfg.cache.t_low, cfg.cache.t_high, cfg.decision.wrong_hit_ceiling, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["status", "propose", "apply", "rollback", "resume", "seed-pairs", "router"])
    ap.add_argument("path", nargs="?")
    ap.add_argument("--db"); ap.add_argument("--t-low", type=float); ap.add_argument("--t-high", type=float)
    ap.add_argument("--window", type=int, default=3000)
    ap.add_argument("--miss-penalty", type=float, default=0.001)
    a = ap.parse_args()
    if a.cmd == "apply":
        ap.error("Unchecked manual settings cannot be applied. Use propose for a preview.")
    if a.cmd == "seed-pairs":
        from app.pair_schema import development_pairs
        if not a.path:
            raise ValueError("seed-pairs requires an explicit development dataset path")
        pairs_path = Path(a.path)
        pairs = development_pairs(pairs_path)
    db, low0, high0, ceiling, cfg = load_base(a)
    store = TuningStore(db, semantic_only=bool(cfg and cfg.tuning.review_metric == "semantic"))
    P = TuneParams(ceiling=ceiling)
    low, high = low0, high0

    if a.cmd in ("rollback", "resume"):
        change = store.last_change()
        if a.cmd == "resume" and (not change or change[1] != "rollback"):
            ap.error("No rollback pause to clear")
        store.save_history(low, high, "manual", a.cmd, {"cause": "operator"}, True)
        print("Recorded", a.cmd, "at the configured baseline. Restart the worker to take effect.")
    elif a.cmd == "status":
        print("configured  t_low=%.3f t_high=%.3f" % (low, high))
        print("review metric:", "semantic" if store.semantic_only else "answer")
        print("pair reviews (total, mismatches):", store.reviewed_pairs(0, a.window))
        print("answer reviews (total, failures):", store.reviewed_hits(0, a.window, pair_fallback=False))
        change = store.last_change()
        print("automatic tuning paused by rollback:", bool(change and change[1] == "rollback"))
        print("labels by source:", store.counts_by_source() or "none yet")
        for h in store.history(10):
            print("  ", h)
    elif a.cmd == "propose":
        print("Preview from configured thresholds, before automatic safety checks")
        obs = store.observations(a.window)
        prop = propose(obs, low, high, P)
        nl, nh = next_thresholds(prop, low, high, P)
        print(json.dumps(prop.info, indent=2))
        print("target   t_low=%.3f t_high=%.3f" % (prop.t_low, prop.t_high))
        print("one step t_low=%.3f t_high=%.3f  (rate-limited)" % (nl, nh))
    elif a.cmd == "seed-pairs":
        from app.embeddings.embedder import Embedder
        emb = Embedder()
        import numpy as np
        for i, p in enumerate(pairs):
            sim = float(np.dot(emb.embed(p["query_a"]), emb.embed(p["query_b"])))
            store.add_observation(
                sim, p["label"] == "equivalent", "offline", 1.0,
                observation_key=f"development:{pairs_path.name}:{i}",
                dataset_split="development",
            )
        print(f"seeded {len(pairs)} development labels")
    elif a.cmd == "router":
        from app.risk.risk import extract
        from app.router.features import extract_router_features
        from app.router import create_router
        # The labels the current router was trained from (the old data/router_labels.json is the discarded 89-row set).
        rows = json.load(open("data/router_labels_v2.json", encoding="utf-8-sig"))
        rows = rows if isinstance(rows, list) else rows.get("labels", [])
        rows = [x for x in rows if x.get("label") in (0, 1)]
        print(f"{len(rows)} labelled queries. Note: the router was trained on these, so its scores here are optimistic; "
              "scripts/train_embedding_router.py prints the honest out-of-fold table.")
        r = create_router()
        scores = [r.predict(extract_router_features(x["query"], extract(x["query"]))) for x in rows]
        m = cfg.models
        # real average usage recorded with cache entries; the old fixed 500/200 only if nothing has been recorded yet
        from app.decision.token_estimator import TokenEstimator
        from app.cache.metadata_store import MetadataStore
        est = TokenEstimator()
        est.warm_start(MetadataStore().token_usage_summary())
        es, el = est.estimate("small"), est.estimate("large")
        print(f"token estimates: small {es.tokens_in:.0f} in / {es.tokens_out:.0f} out ({es.source}); large {el.tokens_in:.0f} / {el.tokens_out:.0f} ({el.source})")
        cs = m["small"].price_in * es.tokens_in + m["small"].price_out * es.tokens_out
        cl = m["large"].price_in * el.tokens_in + m["large"].price_out * el.tokens_out
        print(json.dumps(optimize_router_threshold(scores, [int(x["label"]) for x in rows], cs, cl, a.miss_penalty), indent=2))

if __name__ == "__main__":
    main()
