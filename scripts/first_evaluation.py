"""Estimate savings and wrong-hit rates from paired evaluation records."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.io import read_records
from eval.metrics.bootstrap import bootstrap_cost_saved, bootstrap_wrong_hit_rate


def report(rows, group_field=None):
    for row in rows:
        if type(row.get("is_wrong")) is not bool:
            raise ValueError("is_wrong must be a JSON boolean for each observation")
        if any(type(row.get(key)) not in (int, float) for key in ("system_cost_usd", "baseline_cost_usd")):
            raise ValueError("Expected numeric system_cost_usd and baseline_cost_usd for each observation")

    if group_field is None:
        group_field = next((key for key in ("family", "group_id", "group")
                            if any(key in row for row in rows)), None)
    groups = [row.get(group_field) for row in rows] if group_field is not None else None
    savings, low, high = bootstrap_cost_saved(
        [row["system_cost_usd"] for row in rows], [row["baseline_cost_usd"] for row in rows],
        groups=groups)
    wrong, lower, upper = bootstrap_wrong_hit_rate([row["is_wrong"] for row in rows], groups=groups)
    if groups is None:
        print(f"Assuming {len(rows)} independent observations")
    else:
        print(f"Resampling {len(set(groups))} groups by {group_field} across {len(rows)} observations")
    if savings is None:
        print("Cost savings undefined because baseline cost is zero")
    elif low is None:
        print(f"Cost saved {savings:.1f}% (CI unavailable with insufficient units or a zero-cost draw)")
    else:
        print(f"Cost saved {savings:.1f}% (95% bootstrap CI {low:.1f}% to {high:.1f}%)")
    if lower is None:
        print(f"Wrong-hit rate {wrong:.4f} (CI unavailable with insufficient independent variation)")
    else:
        method = "exact binomial" if wrong in (0, 1) else "bootstrap"
        print(f"Wrong-hit rate {wrong:.4f} (95% {method} CI {lower:.4f} to {upper:.4f})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", help="JSON or JSONL with system_cost_usd, baseline_cost_usd and is_wrong")
    parser.add_argument("--group-field", help="Block ID field (auto-detects family, group_id or group)")
    args = parser.parse_args()
    report(read_records(args.results), args.group_field)


if __name__ == "__main__":
    main()
