"""Build a reproducible workload from labelled groups without model calls."""
import argparse
import json
from pathlib import Path

from .build import save_workload_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("eval/final_acceptance_pilot.json"))
    parser.add_argument("--output", required=True, type=Path, help="New output directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shuffle", action="store_true", help="Shuffle groups, preserving order inside each group")
    parser.add_argument("--repeats", type=int, default=0, help="Exact repeats per group")
    args = parser.parse_args()
    print(json.dumps(save_workload_bundle(args.dataset, args.output, seed=args.seed,
                                          shuffle=args.shuffle, repeats=args.repeats), indent=2))


if __name__ == "__main__":
    main()
