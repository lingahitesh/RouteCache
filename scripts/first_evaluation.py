"""Compute preliminary CIs from persisted baseline-run output, never toy arrays."""

import argparse
import json
from pathlib import Path

import numpy as np

from eval.metrics.bootstrap import bootstrap_cost_saved, bootstrap_wrong_hit_rate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", help="JSON array with system_cost_usd, baseline_cost_usd and is_wrong fields")
    args = parser.parse_args()
    rows = json.loads(Path(args.results).read_text(encoding="utf-8"))
    required = {"system_cost_usd", "baseline_cost_usd", "is_wrong"}
    if not rows or any(not required <= row.keys() for row in rows):
        raise ValueError(f"Results must be a non-empty array containing {sorted(required)}")

    system_costs = np.array([row["system_cost_usd"] for row in rows], dtype=float)
    baseline_costs = np.array([row["baseline_cost_usd"] for row in rows], dtype=float)
    is_wrong = np.array([row["is_wrong"] for row in rows], dtype=bool)
    savings, sav_lo, sav_hi = bootstrap_cost_saved(system_costs, baseline_costs)
    wrong_rate, wrong_lo, wrong_hi = bootstrap_wrong_hit_rate(is_wrong)
    print(f"Cost saved:     {savings:.1f}%  (95% CI: {sav_lo:.1f}%–{sav_hi:.1f}%)")
    print(f"Wrong-hit rate: {wrong_rate:.3f}   (95% CI: {wrong_lo:.3f}–{wrong_hi:.3f})")


if __name__ == "__main__":
    main()
