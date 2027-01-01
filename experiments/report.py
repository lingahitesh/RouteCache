"""Summarise the frozen numeric observations. Does not import serving code."""
import numpy as np
from scipy.stats import rankdata

from collect import read, record, digest


def ratio(a, b):
    return float(a/b) if b else None


def interval(x):
    valid=np.asarray(x,dtype=float)
    valid=valid[np.isfinite(valid)]
    return np.percentile(valid,[2.5,97.5]).tolist() if len(valid) else None


def sampled_ratio(a,b,idx):
    num=a[idx].sum(axis=1)
    den=b[idx].sum(axis=1)
    return interval(num[den>0]/den[den>0])


def auc(y,scores):
    n=int(y.sum())
    return ratio(rankdata(scores)[y].sum()-n*(n+1)/2,n*(len(y)-n))


def auc_interval(y,scores,idx):
    # Rank within each bootstrap sample, averaging ties including repeated rows.
    yy=y[idx]
    n=yy.sum(axis=1)
    ranks=rankdata(scores[idx],axis=1)
    valid=(n>0)&(n<len(y))
    return interval(((ranks*yy).sum(axis=1)-n*(n+1)/2)[valid]/(n*(len(y)-n))[valid])


def routing(raw,cfg):
    rows=raw["rows"]
    y=np.array([bool(r["label"]) for r in rows])
    rng=np.random.default_rng(cfg["seed"])
    idx=rng.integers(len(y),size=(cfg["bootstrap_draws"],len(y)))
    features={}
    for name in ("length","handcrafted","embedding","combined"):
        s=np.array([r[name] for r in rows])
        correct=(s>=raw["threshold"])==y
        features[name]={"accuracy":float(correct.mean()),"accuracy_ci":interval(correct[idx].mean(1)),
                        "auc":auc(y,s),"auc_ci":auc_interval(y,s,idx)}
    matched=[r for r in rows if "small" in r and "large" in r]
    if not matched:
        raise ValueError("No matched records")
    def series(key):
        return np.array([r[key] for r in matched])
    pred=series("embedding")
    small,large=series("small"),series("large")
    sc=small[:,:2]@raw["prices"]["small"]/1e6
    lc=large[:,:2]@raw["prices"]["large"]/1e6
    pref=series("preference")
    known=pref!="unresolved"
    idx=rng.integers(len(pred),size=(cfg["bootstrap_draws"],len(pred)))
    def evaluate(route,ci=False):
        costs=np.where(route,lc,sc)
        lat=np.where(route,large[:,2],small[:,2])
        acceptable=(pref=="tie")|(route&(pref=="large"))|(~route&(pref=="small"))
        m=dict(large=int(route.sum()),cost=float(costs.sum()),saving=1-float(costs.sum()/lc.sum()),
               agreement=ratio(acceptable.sum(),known.sum()),p50=float(np.median(lat)),p95=float(np.percentile(lat,95)))
        if ci:
            sampled=lat[idx]
            m.update(saving_ci=interval(1-costs[idx].sum(1)/lc[idx].sum(1)),
                     delta_vs_large_ci=interval(
                         (acceptable.astype(int)-np.isin(pref,["large","tie"]).astype(int))[idx].sum(1)
                         /known[idx].sum(1)),
                     agreement_ci=sampled_ratio(acceptable,known,idx),
                     cost_ci=interval(costs[idx].sum(1)),p50_ci=interval(np.median(sampled,axis=1)),
                     p95_ci=interval(np.percentile(sampled,95,axis=1)))
        return m
    choices={"always_large":np.ones(len(pred),dtype=bool),"always_small":np.zeros(len(pred),dtype=bool),
             "random":rng.random(len(pred))<.5, "length_rule":np.array([r["long_query"] for r in matched]),
             "embedding":pred>=raw["threshold"]}
    curve=[dict(threshold=i/100,**evaluate(pred>=i/100)) for i in range(101)]
    for point in curve:
        point["pareto"]=not any(q["cost"]<=point["cost"] and q["agreement"]>=point["agreement"]
             and (q["cost"]<point["cost"] or q["agreement"]>point["agreement"]) for q in curve)
    targets={}
    for target in (.90,.95,.99):
        eligible=[x for x in curve if x["agreement"]>=target]
        targets[str(target)]=min(eligible,key=lambda m:m["cost"]) if eligible else None
    retention={}
    reference=evaluate(choices["always_large"])["agreement"]
    for level in (.9,.95,.99,1.):
        eligible=[x for x in curve if x["agreement"]>=reference*level]
        retention[str(level)]=min(eligible,key=lambda m:m["cost"]) if eligible else None
    return dict(n=len(rows),matched=len(matched),resolved=int(known.sum()),features=features,
                retention=retention,
                threshold=raw["threshold"],models={k:evaluate(v,True) for k,v in choices.items()},
                curve=curve,targets=targets,positive=int(y.sum()),judge=raw["judges"])


def candidates(raw,cfg):
    rows=raw["rows"]
    def values(key):
        return np.array([r[key] for r in rows])
    y=values("label").astype(bool)
    scores=values("cross")
    ok=np.array([not r["conflict"] for r in rows])
    rng=np.random.default_rng(cfg["seed"])
    idx=rng.integers(len(y),size=(cfg["bootstrap_draws"],len(y)))
    def measure(serve,ci=False):
        errors=serve&~y
        correct=serve&y
        m=dict(hits=int(serve.sum()),wrong=int(errors.sum()),wrong_hit=ratio(errors.sum(),serve.sum()),
               wrong_request=float(errors.mean()),recall=ratio(correct.sum(),y.sum()))
        if ci:
            m.update(wrong_ci=sampled_ratio(errors,serve,idx),recall_ci=sampled_ratio(correct,y,idx),
                     wrong_request_ci=interval(errors[idx].mean(1)))
        return m
    def eligible(low,adaptive=True,embedding="sim"):
        return values(embedding)>=np.minimum(1.,low+(raw["slope"]*values("risk") if adaptive else 0))
    threshold=raw["low"]
    passed=scores>=raw["threshold"]
    policies={"full":ok&eligible(threshold)&passed, "fixed":ok&eligible(threshold,False)&passed,
              "bge":ok&eligible(threshold,True,"alternative")&passed,
              "no_guard":eligible(threshold)&passed, "no_verifier":ok&eligible(threshold),
              "cosine":eligible(threshold,False), "dev_f1":eligible(raw["selected_cutoff"],False)}
    curves={}
    for mode in ("adaptive","fixed","cosine"):
        curves[mode]=[]
        for i in range(50,101):
            keep=eligible(i/100,mode=="adaptive")
            if mode!="cosine":
                keep &= ok & passed
            curves[mode].append(dict(threshold=i/100,**measure(keep)))
    return dict(n=len(y),positives=int(y.sum()),models={k:measure(v,True) for k,v in policies.items()},
                curves=curves,threshold=threshold,dev_threshold=raw["selected_cutoff"],
                ranking={k:{"auc":auc(y,values(k)),"ci":auc_interval(y,values(k),idx)}
                         for k in ("sim","alternative","cross","nli")},
                errors=[r["id"] for r,bad in zip(rows,policies["full"]&~y) if bad])


def api(raw,cfg):
    result={}
    rng=np.random.default_rng(cfg["seed"])
    n = cfg["demo_groups"]
    draws = rng.integers(n, size=(cfg["bootstrap_draws"], n))
    expected = [(i,k) for i in range(n) for k in ("seed","same","contrast","repeat")]
    arms = {"full","always_small","always_large","random","exact","exact_top1",
            "unverified","verified_fixed","router_only","fixed_rule","tuned"}
    if {r["arm"] for r in raw["rows"]} != arms or raw["provider_calls"] != 0:
        raise ValueError("Expected a complete set of fixture arms")
    if sum(not r["hit"] for r in raw["rows"]) != raw["fixture_calls"]:
        raise ValueError("Fixture call count mismatch")
    for arm in dict.fromkeys(r["arm"] for r in raw["rows"]):
        rows=[r for r in raw["rows"] if r["arm"]==arm]
        if [(r["group"],r["kind"]) for r in rows] != expected:
            raise ValueError("Unmatched API observations")
        hits=np.array([r["hit"] for r in rows])
        wrong=np.array([not r["correct"] for r in rows])&hits
        mismatch=np.array([r["incompatible"] for r in rows])
        total=np.array([r["client_ms"] for r in rows])
        cost=np.array([0. if r["hit"] else raw["cost_proxy"][r["route"].removesuffix("-model")]
                       for r in rows])
        groups=np.array([[i for i,r in enumerate(rows) if r["group"]==g] for g in range(cfg["demo_groups"])])
        idx=groups[draws].reshape(cfg["bootstrap_draws"],-1)
        result[arm]=dict(n=len(rows),hits=int(hits.sum()),incorrect=int(wrong.sum()),
            projected_cost=float(cost.sum()),projected_cost_ci=interval(cost[idx].sum(1)),
            pair_wrong_hit_ci=sampled_ratio(mismatch,hits,idx),
            pair_wrong_request_ci=interval(mismatch[idx].mean(1)),
            wrong_request_ci=interval(wrong[idx].mean(1)),
            wrong_hit=ratio(wrong.sum(),hits.sum()),wrong_request=float(wrong.mean()),
            pair_wrong_hit=ratio(mismatch.sum(),hits.sum()),pair_wrong_request=float(mismatch.mean()),
            accuracy=float(np.mean([r["correct"] for r in rows])),wrong_hit_ci=sampled_ratio(wrong,hits,idx),
            hit_fraction_ci=interval(hits[idx].mean(axis=1)),p50=float(np.median(total)),
            p95=float(np.percentile(total,95)),p95_ci=interval(np.percentile(total[idx],95,axis=1)),
            verified=sum(r["verified"] is not None for r in rows))
    return result


def build(cfg,source,out):
    from pathlib import Path
    from view import render
    base=Path(__file__).parent
    raw=read(source/"router.json")
    pairs=read(source/"paws.json")
    demo=out/"demo.json" if (out/"demo.json").exists() else source/"demo.json"
    fixture = read(demo) if demo.is_file() else None
    config_hash = digest(base/"config.json")
    for d in [raw,pairs] + ([fixture] if fixture else []):
        if d["settings"] != raw["settings"]:
            raise ValueError("Cannot mix different application configurations")
        if d["experiment"]!=config_hash:
            raise ValueError("Inputs belong to a different config. Recollect in a new directory.")
    result={"router":routing(raw,cfg),"paws":candidates(pairs,cfg),"seed":cfg["seed"],
            "bootstrap":cfg["bootstrap_draws"]}
    if fixture:
        if fixture["tuned"] != pairs["selected_cutoff"]:
            raise ValueError("Inconsistent development cutoffs")
        result["api"]=api(fixture,cfg)
        result["paws"]["fallback_usd"] = fixture["cost_proxy"]["large"]
    record(out/"summary.json",result)
    with (out/"report.html").open("x",encoding="utf8") as f:
        f.write(render(result))
    print("Offline report:",out/"report.html")
