"""
Keep pairs in --all but not --old, preserving direction, case and meaningful whitespace.

    copy data/pairs/from_logs.json data/pairs/from_logs_batch_01.json       # BEFORE labelling batch 2
    ... label batch 2, run mine_pairs.py finalize ...
    python scripts/new_pairs_only.py --old data/pairs/from_logs_batch_01.json --all data/pairs/from_logs.json --out data/pairs/from_logs_batch_02.json
"""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.pair_schema import pair_key, migrate_log_pair


def _key(p: dict) -> tuple:
    return pair_key(migrate_log_pair(p))


def new_only(old: list[dict], allp: list[dict]) -> list[dict]:
    seen = {_key(p) for p in old}
    return [migrate_log_pair(p) for p in allp if _key(p) not in seen]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True); ap.add_argument("--all", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    old = json.loads(Path(a.old).read_text(encoding="utf-8-sig"))
    allp = json.loads(Path(a.all).read_text(encoding="utf-8-sig"))
    out = new_only(old, allp)
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    n_eq = sum(p.get("label") == "equivalent" for p in out)
    print(f"{len(out)} new pairs ({n_eq} equivalent, {len(out) - n_eq} different) -> {a.out}")
    return 0 if out else 1


if __name__ == "__main__":
    sys.exit(main())
