"""
Fill in the labels of data/pairs/to_label.json for pairs whose two queries both come from data/traffic_batch_01.json.

    python scripts/prelabel_pairs.py                   # then: python scripts/mine_pairs.py finalize

Rule, from how the batch was written:
  seed / paraphrase  vs  seed / paraphrase of the same group  -> equivalent
  seed / paraphrase  vs  near-miss of the same group          -> different
Everything else (a pair across groups, two near-misses, a query that is not in the batch, or a pair you already labelled) is left
alone for you to label by hand or skip. Check a few of the labels yourself; the evidence block shows what the system did.
"""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.risk.parity import normalize_query


def key(q: str) -> str:
    return normalize_query(q or "")


def label_pairs(pairs: list[dict], groups: list[dict]) -> dict:
    kind: dict[str, tuple[int, str] | None] = {}
    def add(q, value):
        k = key(q)
        kind[k] = value if k not in kind or kind[k] == value else None
    for n, g in enumerate(groups):
        for q in [g["seed"], *g["same"]]:
            add(q, (n, "same"))
        for q in g["different"]:
            add(q, (n, "different"))
    stats = {"equivalent": 0, "different": 0, "left": 0, "already": 0}
    for p in pairs:
        if p.get("label") not in (None, ""):
            stats["already"] += 1
            continue
        a, b = kind.get(key(p["query_a"])), kind.get(key(p["query_b"]))
        if a and b and a[0] == b[0] and "same" in (a[1], b[1]):
            p["label"] = "equivalent" if a[1] == b[1] == "same" else "different"
            p["source"] = p.get("source") or "log"
            stats[p["label"]] += 1
        else:
            stats["left"] += 1
    return stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="data/pairs/to_label.json")
    ap.add_argument("--batch", default="data/traffic_batch_01.json")
    a = ap.parse_args()
    path = Path(a.pairs)
    pairs = json.loads(path.read_text(encoding="utf-8"))
    groups = json.loads(Path(a.batch).read_text(encoding="utf-8-sig"))
    stats = label_pairs(pairs, groups)
    path.write_text(json.dumps(pairs, indent=1, ensure_ascii=False), encoding="utf-8")
    print(stats, f"-> {path}")
    print("Labels set from the batch file. Unlabelled pairs are skipped by finalize. Next: python scripts/mine_pairs.py finalize")
    return 0


if __name__ == "__main__":
    sys.exit(main())
