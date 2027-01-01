"""Run stress pairs through the local proxy. Requests can incur provider charges."""

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.stress_sets.adversarial import save_adversarial_set
from eval.stress_sets.error_analysis import run_adversarial_evaluation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, help="Existing stress-pair JSON file")
    parser.add_argument("--output", type=Path, help="New JSON result file under a writable directory")
    args = parser.parse_args()
    pairs = args.pairs or ROOT / "eval/stress_sets/adversarial_pairs.json"
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output or ROOT / "eval/results" / f"adversarial_{timestamp}.json"
    if args.pairs is None and not pairs.exists():
        save_adversarial_set(pairs)
    run_adversarial_evaluation(pairs_path=pairs, output_path=output)
    print(f"Saved results to {output}")


if __name__ == "__main__":
    main()
