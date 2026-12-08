"""
Write calibration pairs from a small file of question groups: few queries, many labelled pairs, no server needed.

    python scripts/pairs_from_groups.py data/groups.json            # -> data/pairs/from_groups.json

groups.json:
[
  {"topic": "reverse a list",
   "same":      ["How do I reverse a list in Python?", "Python: reverse a list?", "What's the way to reverse a list in Python?"],
   "different": ["How do I sort a list in Python?", "How do I reverse a string in Python?", "How do I reverse a list in JavaScript?"]}
]

"same" = every one of these questions has the same correct answer. "different" = looks similar, but the answer would be wrong
for the "same" questions. The best "different" entries change ONE thing: a negation ("is" / "is not"), a number, a date, who does
what to whom, the language, the entity. 3 same + 3 different = 12 pairs, so about 25 groups give 300 pairs.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.tuning import pairs as P  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("groups")
    ap.add_argument("--out", default="data/pairs/from_groups.json")
    a = ap.parse_args()
    groups = json.loads(Path(a.groups).read_text(encoding="utf-8-sig"))
    pairs = P.pairs_from_groups(groups)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(pairs, indent=1, ensure_ascii=False), encoding="utf-8")
    eq = sum(p["label"] == "equivalent" for p in pairs)
    print(f"{len(pairs)} pairs ({eq} equivalent, {len(pairs) - eq} different) from {len(groups)} groups -> {a.out}")
    if len(pairs) < 300:
        print("Calibration needs about 300 pairs to certify a 2% wrong-answer rate; add more groups.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
