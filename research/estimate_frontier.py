"""Compute development-set tradeoffs for similarity-only reuse without changing serving settings."""
import argparse
import csv
from pathlib import Path

import json


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", type=Path, required=True)
    ap.add_argument("--summary", type=Path, required=True)
    args=ap.parse_args()
    baseline=read_json(args.study/"similarity_baseline.json")
    unit=read_json(args.summary/"profiles.json")["large"]["mean_usd"]
    rows=[]
    for d in baseline["development_grid"]:
        n=baseline["development_n"]
        served=d["accepted"]
        rows.append(dict(threshold=d["threshold"],accepted=served,wrong=d["wrong"],
            estimated_usd=(n-served)*unit, wrong_per_request=d["wrong"]/n,
            wrong_per_hit=d["wrong"]/served if served else None))
    for r in rows:
        a,b=r["estimated_usd"],r["wrong_per_request"]
        r["frontier"]=not any(s["estimated_usd"]<=a and s["wrong_per_request"]<=b and
            (s["estimated_usd"]<a or s["wrong_per_request"]<b) for s in rows)
    with (args.summary/"development_frontier.csv").open("x",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print([r for r in rows if r["threshold"] in (.64,.82,.95,1.)])


if __name__=="__main__":
    main()
