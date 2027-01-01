"""Export candidate pairs from request logs for human review.

The export command writes data/pairs/to_label.json. Mark a pair equivalent
only if the cached answer applies to the incoming query. Leave uncertain
pairs unlabelled. The finalize command writes reviewed pairs to
data/pairs/from_logs.json. Requests without a recorded candidate are skipped.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.tuning import pairs as P  # noqa: E402
from app.pair_schema import pair_key, migrate_log_pair


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "finalize"])
    ap.add_argument("--db"); ap.add_argument("--min-similarity", type=float, default=0.0)
    ap.add_argument("--limit", type=int); ap.add_argument("--dir", default="data/pairs")
    a = ap.parse_args()
    d = Path(a.dir); d.mkdir(parents=True, exist_ok=True)
    todo, done = d / "to_label.json", d / "from_logs.json"
    if a.cmd == "export":
        if a.db:
            db = a.db
        else:
            from config.config import load_config
            db = load_config().logging.db_path
        mined = P.mine_from_db(db, min_similarity=a.min_similarity, limit=a.limit)
        if todo.exists():                                           # never overwrite labels you already typed
            prior = [migrate_log_pair(p) for p in json.loads(todo.read_text(encoding="utf-8"))]
            old = {pair_key(p): p for p in prior}
            new_keys = {pair_key(p) for p in mined}
            mined = [old.get(pair_key(p), p) for p in mined] + [v for k, v in old.items() if k not in new_keys]
        todo.write_text(json.dumps(mined, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"{len(mined)} pairs in {todo}. Fill in the labels, then run: python scripts/mine_pairs.py finalize")
        return 0
    kept, stats = P.finalize_labelled(json.loads(todo.read_text(encoding="utf-8")))
    done.write_text(json.dumps(kept, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats), f"-> {done}")
    if stats["invalid"]:
        print('Some labels are not exactly "equivalent" or "different"; they were skipped.')
    return 0


if __name__ == "__main__":
    sys.exit(main())
