"""Run the admission checks against the Step 5 snapshot on a disposable database."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

from app.tuning.tuner import ThresholdTuner
from config.config import load_config


def replay():
    cfg = load_config()
    source = ROOT / cfg.logging.db_path
    wal = Path(str(source) + "-wal")
    if wal.exists() and wal.stat().st_size:
        raise RuntimeError("Use an idle database with no pending WAL records")
    old = json.loads((HERE.parent/"tuner_readiness_01/development/pairs.json").read_text())
    base = cfg.cache.t_low, cfg.cache.t_high
    if cfg.tuning.mode != "shadow" or list(base) != old["scenarios"]["configured"]:
        raise RuntimeError("Expected the original shadow baseline")
    result = dict(mode=cfg.tuning.mode, base=base, router=cfg.router.threshold, checks={})
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp)/"copy.db"
        with closing(sqlite3.connect(source.resolve().as_uri()+"?mode=ro&immutable=1", uri=True)) as db:
            with closing(sqlite3.connect(copy)) as out:
                db.backup(out)

        def isolated(canary):
            return ThresholdTuner.from_config(cfg.tuning.model_copy(update={"mode": "auto"}),
                                              *base, cfg.decision.wrong_hit_ceiling, str(copy), canary=canary)

        # These frozen counts describe the baseline only. Never reuse them for a new threshold.
        counts = {name: batch["fixed"]["configured"] for name, batch in old["results"].items()}
        for name, data in {"missing": None, **counts}.items():
            def fixed(*pair):
                assert pair == base
                return data

            t = isolated(fixed if data else None)
            try:
                result["prior_applied"] = t.store.latest_applied()
                result["startup"] = t.thresholds()
                check = t.retune(force=True)
                assert not check["applied"] and t.thresholds() == base
                result["checks"][name] = dict(reason=check["reason"],
                                              **check["info"]["canary"]["current"])
            finally:
                t.store.close()

        # Deliberately idealized test double to isolate the exploration sensitivity check.
        t = isolated(lambda *_: dict(served=200, wrong=0, wrong_rate=0.0))
        try:
            check = t.retune(force=True)
            assert check["reason"] == "unstable_exploration" and not check["applied"]
            result["synthetic_clean_canary"] = dict(reason=check["reason"], proposed=check["info"]["proposed"])
            t.rollback()
        finally:
            t.store.close()
        restarted = isolated(None)
        try:
            assert restarted.paused and restarted.thresholds() == base
            result["paused_after_operator_rollback_and_restart"] = restarted.paused
        finally:
            restarted.store.close()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = replay()
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2)
        out.write("\n")
