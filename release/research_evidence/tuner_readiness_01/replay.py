"""Inspect a read-only snapshot and run shadow tuning on a disposable database copy."""

import argparse
import json
import sqlite3
import sys
import tempfile
from collections import Counter
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from app.tuning.optimizer import Obs, kish_n, next_thresholds, propose, wilson_bounds
from app.tuning.store import SOURCE_CONFIDENCE
from app.tuning.tuner import ThresholdTuner
from config.config import load_config


def main(output):
    cfg = load_config()
    if cfg.tuning.mode != "shadow" or cfg.tuning.canary_path:
        raise ValueError("This assessment covers the shadow configuration with no canary path")
    source = ROOT / cfg.logging.db_path
    wal = Path(str(source) + "-wal")
    if wal.exists() and wal.stat().st_size:
        raise ValueError("Use a consistent idle database snapshot with no pending WAL records")
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "assessment.db"
        with closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            with closing(sqlite3.connect(copy)) as temp:
                db.backup(temp)
        with closing(sqlite3.connect(copy)) as db:
            db.row_factory = sqlite3.Row
            evidence = db.execute(
                "SELECT dataset_split, similarity, ok, source, propensity FROM tuning_observations "
                "WHERE dataset_split IN ('live','development') ORDER BY id DESC LIMIT ?",
                (cfg.tuning.window,)).fetchall()
            history = [dict(r) for r in db.execute(
                "SELECT id, ts, mode, t_low, t_high, reason, applied FROM threshold_history ORDER BY id")]
            inventory = dict(db.execute("SELECT dataset_split, count(*) FROM tuning_observations GROUP BY 1"))
            requests = dict(db.execute(
                "SELECT count(*) AS total, max(timestamp) AS latest, sum(route='cache') AS hits, "
                "sum(route='cache' AND verifier_ran=0) AS direct FROM request_logs").fetchone())
            requests["labels"] = db.execute("SELECT count(*) FROM wrong_hit_labels").fetchone()[0]
            since = db.execute("SELECT count(*) FROM tuning_observations WHERE dataset_split IN "
                               "('live','development') AND ts > (SELECT max(ts) FROM threshold_history)").fetchone()[0]

        tuner = ThresholdTuner.from_config(cfg.tuning, cfg.cache.t_low, cfg.cache.t_high,
                                          cfg.decision.wrong_hit_ceiling, str(copy))
        try:
            P = tuner.P
            base = tuner.thresholds()
            restored = tuner.store.latest_applied() or base
            assert tuner.retune() is None
            forced = tuner.retune(force=True)
            assert not forced["applied"] and tuner.thresholds() == base
            assert tuner.store.latest_applied() == restored
            obs = tuner.store.observations(tuner.window)
        finally:
            tuner.store.close()

    def simulate(items, start):
        prop = propose(items, *start, P)
        candidate = next_thresholds(prop, *start, P)
        return dict(start=start, raw_target=[prop.t_low, prop.t_high], next_step=candidate,
                    effective_n=kish_n([o.weight for o in items]), diagnostics=prop.info)

    def weighted(row):
        return Obs(row["similarity"], bool(row["ok"]), SOURCE_CONFIDENCE[row["source"]] / row["propensity"])

    assert obs == [weighted(r) for r in evidence]
    tests = {"all": simulate(obs, base), "from_saved": simulate(obs, restored)}
    for key, keep in {
        "live": lambda r: r["dataset_split"] == "live",
        "development": lambda r: r["dataset_split"] == "development",
        "without_exploration": lambda r: r["propensity"] != cfg.tuning.explore_rate,
        "live_without_exploration": lambda r: r["dataset_split"] == "live" and r["propensity"] != cfg.tuning.explore_rate,
    }.items():
        tests[key] = simulate([weighted(r) for r in evidence if keep(r)], base)
    assert tests["all"]["next_step"] == (forced["t_low"], forced["t_high"])
    sensitivity = []
    for i, r in enumerate(evidence):
        if r["propensity"] == cfg.tuning.explore_rate:
            sensitivity.append(dict(similarity=r["similarity"], weight=obs[i].weight, ok=r["ok"],
                                    step_without=simulate(obs[:i] + obs[i+1:], base)["next_step"]))
    tails = {}
    for threshold in [1, .995, .96, .93]:
        subset = [o for o in obs if o.sim >= threshold]
        tails[str(threshold)] = dict(n=len(subset), negative=sum(not o.ok for o in subset),
                                     effective_n=kish_n([o.weight for o in subset]))
    independent_n = next(n for n in range(1,100000) if wilson_bounds(0,n,P.z)[1] <= P.ceiling)
    report = dict(router=cfg.router.threshold, tuning=cfg.tuning.model_dump(), optimizer=asdict(P),
                  request_logs=requests, observations=inventory, eligible_sources=Counter(r["source"] for r in evidence),
                  eligible_since_last_history=since, history=history, shadow_preview=forced,
                  experiments=tests, exploration=sensitivity, similarity_tails=tails,
                  independent_zero_error_wilson_minimum=independent_n)
    with output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print({key: test["next_step"] for key, test in tests.items()})
    print(tails, sensitivity, independent_n)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    main(parser.parse_args().output)
