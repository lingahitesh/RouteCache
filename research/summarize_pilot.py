"""Summarize local pair decisions and derive explicitly hypothetical planning costs."""
from collections import Counter
from pathlib import Path
import argparse
import csv

import numpy as np
from sklearn.metrics import roc_auc_score
from score_candidates import ROOT, save
from eval.finalization import read_json


def summarize(rows):
    pos = sum(r["label"]=="equivalent" for r in rows)
    n = sum(r["served"] for r in rows)
    wrong = sum(r["served"] and r["label"]!="equivalent" for r in rows)
    return dict(n=len(rows), positive=pos, served=n, wrong=wrong,
                recall=(n-wrong)/pos if pos else None, wrong_fraction=wrong/n if n else None)


def interval(values):
    return np.quantile(values, [.025,.975]).tolist()


def pair_results(sample, rng):
    results = summarize(sample)
    target = [r["label"]=="equivalent" for r in sample]
    for score in ["raw_nli","raw_cross_encoder","sim"]:
        results[score+"_auc"] = float(roc_auc_score(target,[r[score] for r in sample]))
    results["blocked_equivalents"] = dict(Counter(r["conflict"] or "other" for r in sample
                                              if r["label"]=="equivalent" and not r["served"]))
    results["categories"] = {category:summarize([r for r in sample if r.get("category","pilot")==category])
                             for category in sorted({r.get("category","pilot") for r in sample})}
    if sample[0]["dataset"] != "adversarial":
        positives = [r for r in sample if r["label"]=="equivalent"]
        by = "group" if sample[0]["dataset"]=="pilot" else "family"
        units = sorted({r[by] for r in positives})
        grouped = np.array([[sum(r["served"] for r in positives if r[by]==u),
                             sum(1 for r in positives if r[by]==u)] for u in units])
        boot = grouped[rng.integers(0,len(units),size=(10000,len(units)))].sum(axis=1)
        results["recall_interval"] = interval(boot[:,0]/boot[:,1])
        results["resampling_unit"] = by
    return results


def history():
    # Public list prices per million tokens. Source https://console.groq.com/docs/models
    rates = {"small":(.17,.36),"large":(.33,.71)}
    models = {"openai/gpt-oss-20b":"small","openai/gpt-oss-120b":"large"}
    samples = {tier:[] for tier in rates}
    for p in sorted((ROOT/"data/recorded_outputs").glob("*.json")):
        r = read_json(p)
        tier = models.get(r.get("model_name"))
        if tier and r.get("replayed") is False and r.get("tokens_estimated") is False:
            samples[tier].append([r[k] for k in ("tokens_in","tokens_out","latency_ms")])
    profiles = {}
    for tier,rows in samples.items():
        x = np.array(rows, dtype=float)
        if len(x)==0 or not np.isfinite(x).all() or (x<0).any():
            raise ValueError("No valid recorded usage for "+tier)
        prices = x[:,:2] @ rates[tier] / 1e6
        profiles[tier] = dict(n=len(rows),price_per_million=rates[tier],mean_in=x[:,0].mean(),
                              mean_out=x[:,1].mean(),mean_model_ms=x[:,2].mean(),
                              mean_usd=prices.mean(),median_usd=np.median(prices))
    return profiles


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--profiles",type=Path,help="Use frozen aggregate profiles without local response files")
    a=ap.parse_args()
    profiles=read_json(a.profiles) if a.profiles else history()
    rows=read_json(a.study/"scored.json")
    routes=read_json(a.study/"simulated_routes.json")
    rng=np.random.default_rng(42)
    scores={d:pair_results([r for r in rows if r["dataset"]==d],rng)
            for d in ("pilot","hinglish","adversarial")}
    summary=[]
    unit_cost={k:v["mean_usd"] for k,v in profiles.items()}
    unit_cost["cache"]=0
    # Re-sample groups, keeping each group's three questions paired with always-large.
    for arm in dict.fromkeys(r["arm"] for r in routes):
        for phase in ("initial","warm"):
            sample=[r for r in routes if r["arm"]==arm and r["phase"]==phase]
            assert len(sample)==72 and len({r["id"] for r in sample})==72
            counts=Counter(r["route"] for r in sample)
            groups=sorted({r["group"] for r in sample})
            costs=np.array([sum(unit_cost[r["route"]] for r in sample if r["group"]==g) for g in groups])
            reference=unit_cost["large"]*len(sample)
            boot=costs[rng.integers(len(groups),size=(10000,len(groups)))].sum(axis=1)
            summary.append(dict(arm=arm,phase=phase,cache=counts["cache"],small=counts["small"],
                large=counts["large"],verified=sum(r["verified"] for r in sample),
                reuse_mismatches=sum(r["label_mismatch"] for r in sample),
                estimated_usd=float(costs.sum()),estimated_savings_vs_large=1-costs.sum()/reference,
                estimated_savings_group_interval=interval(1-boot/reference),
                estimated_model_seconds=sum(counts[k]*profiles[k]["mean_model_ms"] for k in profiles)/1000))
    live=[r for r in summary if r["arm"]=="full" or
          (r["phase"]=="initial" and r["arm"] in ("always_large","always_small","router_only"))]
    planning=dict(scope="Planning only. No paid requests, no invoices, no live latency or grades.",
                  rates_source="https://console.groq.com/docs/models",
                  assumptions="One successful call per miss. Historical mean token counts and model time by tier. No retries, overhead, queueing or local compute. Short pilot answers may cost less.",
                  planned_requests=360, expected_calls=sum(r["small"]+r["large"] for r in live),
                  estimated_usd=sum(r["estimated_usd"] for r in live),
                  estimated_model_seconds=sum(r["estimated_model_seconds"] for r in live),
                  answer_accuracy=None, actual_spend=None, measured_http_latency_ms=None)
    out=a.output
    out.mkdir(parents=True,exist_ok=False)
    for k,v in (("profiles",profiles),("pair_metrics",scores),("simulated_baselines",summary),("estimate",planning)):
        save(out/(k+".json"),v)
    with (out/"categories.csv").open("x",encoding="utf8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["dataset","category","pairs","equivalent","served","wrong","recall","wrong_fraction"])
        for d,res in scores.items():
            for c,s in res["categories"].items():
                w.writerow([d,c,*s.values()])
    print(planning)
    for d,s in scores.items():
        print(d,{k:v for k,v in s.items() if k not in ("categories","blocked_equivalents")})


if __name__=="__main__":
    main()
