"""
Build leakage-free development / test pair files from public datasets plus the starter set.

    python scripts/prepare_pair_datasets.py --qqp data/qqp/train.tsv --paws data/paws/train.tsv
    python scripts/prepare_pair_datasets.py --qqp data/qqp/train.tsv --dev 3000 --test 3000

Writes data/pairs/dev.json and data/pairs/test.json (no text appears in both). Use dev.json for scripts/calibrate.py and
scripts/compare_verifiers.py. Keep test.json untouched until your thresholds are final, then evaluate once.
The hand-written starter pairs go to dev only.

Where to get the data (not downloaded by this script):
    QQP   GLUE QQP train.tsv  (columns: question1, question2, is_duplicate)
    PAWS  PAWS-Wiki labeled-final train.tsv (columns: sentence1, sentence2, label)
PAWS sentences are long Wikipedia sentences, not chat queries: use them to test "same words, different meaning", and weight
your decisions on QQP and your own logs.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.tuning import pairs as P  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qqp"); ap.add_argument("--paws")
    ap.add_argument("--seed-file", default=str(ROOT / "data" / "calibration_seed_pairs.json"))
    ap.add_argument("--dev", type=int, default=2000, help="pairs per source in dev")
    ap.add_argument("--test", type=int, default=2000, help="pairs per source in test")
    ap.add_argument("--positive-fraction", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", default=str(ROOT / "data" / "pairs"))
    a = ap.parse_args()

    sources = []
    if a.qqp:
        sources.append(("qqp", P.qqp_pairs(P.read_table(a.qqp))))
    if a.paws:
        sources.append(("paws", P.paws_pairs(P.read_table(a.paws))))
    if not sources:
        print("Give --qqp and/or --paws (see the docstring for where to get them).")
        return 2

    dev, test = [], []
    for name, rows in sources:
        rows = P.dedupe(rows)
        parts = P.split_disjoint(rows, {"dev": 0.5, "test": 0.5}, a.seed)           # split FIRST, then sample inside each side
        dev += P.balanced_sample(parts["dev"], a.dev, a.positive_fraction, a.seed)
        test += P.balanced_sample(parts["test"], a.test, a.positive_fraction, a.seed)
        print(f"{name}: {len(rows)} usable pairs")
    seed_path = Path(a.seed_file)
    if seed_path.exists():
        seeds = [{**p, "source": "seed"} for p in json.loads(seed_path.read_text(encoding="utf-8"))]
        seeds = [p for p in seeds if not (P.texts([p]) & P.texts(test))]            # never let a starter text leak into test
        dev += seeds
    P.assert_disjoint({"dev": dev, "test": test})
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for name, data in (("dev", dev), ("test", test)):
        (out / f"{name}.json").write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
        print(name, json.dumps(P.summarize(data)))
    print(f"wrote {out}/dev.json and test.json (verified: no text in both)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
