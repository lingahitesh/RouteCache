"""
Turn your request log into labelled calibration pairs. Two steps, with YOUR judgement in between.

  1) python scripts/mine_pairs.py export                    # writes data/pairs/to_label.json  ("label": null on every pair)
  2) open that file, set each "label" to "equivalent" or "different" (leave a pair unlabelled if you are unsure)
  3) python scripts/mine_pairs.py finalize                  # writes data/pairs/from_logs.json with only the labelled pairs

Then:  python scripts/calibrate.py data/pairs/from_logs.json

Rule for the label: "would the CACHED answer be correct for the NEW query as written?" Read the "evidence" block only as
context (what the system did): it is not the label, and the system's own decisions are the thing being checked.
Pairs are only recorded when a cached candidate was found (similarity >= t_low). Requests logged before this version, and
not served from the cache, have no recorded candidate and are skipped.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.tuning import pairs as P  # noqa: E402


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
            old = {frozenset((p["query_a"].lower(), p["query_b"].lower())): p for p in json.loads(todo.read_text(encoding="utf-8"))}
            mined = [old.get(frozenset((p["query_a"].lower(), p["query_b"].lower())), p) for p in mined] + [
                v for k, v in old.items() if k not in {frozenset((p["query_a"].lower(), p["query_b"].lower())) for p in mined}]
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
