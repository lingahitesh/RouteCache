"""Offline diagnostics and paired analysis for a completed live embedding comparison."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re
import unicodedata

import numpy as np
from experiments.live_embedding import ENCODER, read, save, identity
from experiments.live_embedding_cases import SYSTEM, workload

ARMS = ("original","retrained")
PHASES = ("seed","near","free","changed","repeat")


def load(path):
    return json.loads(read(path))


def key(text):
    return " ".join(text.split())


def validate(out):
    manifest=load(out/"manifest.json")
    if (manifest["rows"]!=workload() or manifest["system"]!=SYSTEM or manifest["smoke"]
            or manifest["identity"]!=identity()):
        raise ValueError("Run definition changed or not a live run")
    return manifest["rows"]


def ci(delta):
    rng=np.random.default_rng(73)
    samples=rng.choice(delta,(5000,len(delta))).mean(axis=1)
    return np.quantile(samples,[.025,.975]).tolist()


def similarity(out):
    from sentence_transformers import SentenceTransformer
    from sklearn.metrics import roc_auc_score
    from config.config import load_config
    cases=validate(out)
    rows=[r for r in cases if r["phase"]!="repeat"]
    if len({key(r["query"]) for r in rows})!=len(rows):
        raise ValueError("Duplicate distinct query")
    scores={}
    seeds=sorted([r for r in rows if r["phase"]=="seed"],key=lambda r:r["group"])
    probes=[r for r in rows if r["phase"]!="seed"]
    y=np.array([r["phase"]!="changed" for r in probes])
    labels=np.array([r["group"]-1 for r in probes])
    reports={}
    for name,path in zip(ARMS,[load_config().embedding.model_name,str(ENCODER.resolve())]):
        model=SentenceTransformer(path,device="cpu",local_files_only=True)
        v=model.encode([key(r["query"]) for r in seeds+probes],batch_size=32,
                       normalize_embeddings=True,show_progress_bar=False)
        product=v[len(seeds):]@v[:len(seeds)].T
        sim=product[np.arange(len(probes)),labels]
        scores[name]=sim
        best=product.argmax(axis=1)
        report=dict(auroc=float(roc_auc_score(y,sim)),correct_first=int(((best==labels)&y).sum()),
                    correct_above_floor=int(((best==labels)&y&(sim>=.82)).sum()),
                    changed_above_floor=int(((~y)&(sim>=.82)).sum()))
        for phase in ("near","free"):
            mask=np.array([r["phase"]==phase for r in probes])
            report[phase]=dict(correct_first=int(((best==labels)&mask).sum()),
                               mean_similarity=float(sim[mask].mean()),
                               above_floor=int(((sim>=.82)&mask).sum()))
        reports[name]=report
    # Every template contributes the same number of probes. Preserve those dependencies.
    from scipy.stats import rankdata
    rng=np.random.default_rng(73)
    blocks=np.array([np.flatnonzero(labels//4==i) for i in range(len(seeds)//4)])
    assert np.all(y[blocks].sum(1)==8)
    deltas=[]
    for draw in np.array_split(rng.integers(len(blocks),size=(5000,len(blocks))),50):
        idx=blocks[draw].reshape(len(draw),-1)
        ranks=[rankdata(scores[k][idx],axis=1) for k in ARMS]
        deltas.extend(((ranks[1]-ranks[0])*y[idx]).sum(1)/(y.sum()*(~y).sum()))
    reports["delta95"]=np.quantile(deltas,[.025,.975]).tolist()
    save(out/"seed_ranking.json",reports)
    save(out/"seed_scores.json",[dict(id=r["id"],**{k:float(scores[k][i]) for k in ARMS})
                                 for i,r in enumerate(probes)])
    print(reports)


def correct(row):
    def clean(text):
        val=unicodedata.normalize("NFKD",text)
        val="".join(c for c in val if not unicodedata.combining(c))
        val=val.strip(" \t\r\n'\"~*_.\x60")
        if row["category"] in ("python","science") or (row["category"]=="spelling" and len(row["reference"])>1):
            return val
        if row["category"]=="books":
            return re.sub(r"[\s.]","",val).casefold()
        return val.casefold()
    ans,ref=clean(row["answer"]),clean(row["reference"])
    if ref.isdecimal():
        return bool(re.fullmatch(r"\d+(?:\.0+)?",ans.replace(",","")) and
                    int(ans.replace(",","").split(".")[0])==int(ref))
    return ans==ref


def compatible(row, candidate):
    return (row["group"]==candidate["group"] and
            (row["phase"]=="changed")== (candidate["phase"]=="changed"))


def aggregate(rows):
    hits=[r for r in rows if r["hit"]]
    return dict(n=len(rows),hits=len(hits),correct=sum(r["correct"] for r in rows),
                wrong_answers_on_hits=sum(not r["correct"] for r in hits),
                mismatches=sum(r["mismatch"] for r in hits),
                verified_hits=sum(r["verified"] for r in hits),
                candidate_conflicts=sum(bool(r["guard"]) for r in rows),
                total_cost=sum(r["cost"] for r in rows),
                median_ms=float(np.median([r["wall"] for r in rows])),
                p95_ms=float(np.percentile([r["wall"] for r in rows],95)))


def summarize(out):
    cases=validate(out)
    known={key(r["query"]):r for r in cases if r["phase"]!="repeat"}
    starts=[load(out/a/"start.json") for a in ARMS]
    if any(starts[0][k]!=starts[1][k] for k in ("router_model","router_sha256","router_probe",
                                              "threshold","tuner","thresholds")):
        raise ValueError("Router or tuner initialization mismatch")
    if starts[0]["cache_probe"]==starts[1]["cache_probe"]:
        raise ValueError("Expected different retrieval vectors")
    report={}
    runs={}
    for arm in ARMS:
        folder=out/arm
        end=load(folder/"end.json")
        calls=[json.loads(line) for line in read(folder/"outcomes.jsonl").splitlines()]
        if len(calls)!=end["attempts"] or set(r["attempt"] for r in calls)!=set(range(1,len(calls)+1)):
            raise ValueError("Incomplete attempt ledger")
        counts=Counter(c["id"] for c in calls)
        if set(counts)-{r["id"] for r in cases}:
            raise ValueError("Unattributed provider call")
        rows=[]
        for case in cases:
            r=load(folder/"requests"/(case["id"]+".json"))
            if not all(case[k]==r[k] for k in case):
                raise ValueError("Workload mismatch")
            m=r["meta"]
            hit=m["cache"] in ("verified_hit","hit")
            if hit == bool(counts[r["id"]]):
                raise ValueError("Miss without a live provider call or hit with a provider call")
            candidate=known.get(key(m["candidate_query"] or ""))
            if hit and not candidate:
                raise ValueError("Unknown source")
            rows.append(dict(**case,hit=hit,verified=m["cache"]=="verified_hit",correct=correct(r),
                             mismatch=hit and not compatible(case,candidate),wall=r["wall_ms"],
                             source=candidate["id"] if candidate else None,
                             p=m["router_score"],cost=m["cost_usd"],calls=counts[case["id"]],
                             sim=m["similarity"],guard=m["candidate_conflict"],route=m["route"],
                             verdict=m["verifier"]["verdict"],thresholds=m["thresholds"]))
        runs[arm]=rows
        report[arm]=dict(**aggregate(rows),attempts=len(calls),reviews=sum(c["review"] for c in calls),
                         statuses=dict(Counter(str(c.get("status","error")) for c in calls)),end=end,
                         paraphrases=aggregate([r for r in rows if r["phase"] in ("near","free")]),
                         phases={s:aggregate([r for r in rows if r["phase"]==s]) for s in PHASES})
    pairs=list(zip(runs["original"],runs["retrained"],strict=True))
    comparable=[(x,y) for x,y in pairs if x["p"] is not None and y["p"] is not None]
    def grouped(field,phases):
        diff=np.array([float(y[field])-float(x[field]) for x,y in pairs if x["phase"] in phases])
        blocks=np.array([(x["group"]-1)//4 for x,y in pairs if x["phase"] in phases])
        return ci(np.array([diff[blocks==i].mean() for i in np.unique(blocks)]))
    report["paired"]=dict(router_common=len(comparable),
        router_max_delta=max(abs(x["p"]-y["p"]) for x,y in comparable),
        threshold_differences=sum(x["thresholds"]!=y["thresholds"] for x,y in pairs),
        original_only=[x["id"] for x,y in pairs if x["hit"] and not y["hit"]],
        retrained_only=[x["id"] for x,y in pairs if y["hit"] and not x["hit"]],
        paraphrase_hit_delta95=grouped("hit",("near","free")),
        accuracy_delta95=grouped("correct",PHASES))
    save(out/"paired.json",runs)
    save(out/"comparison.json",report)
    print(report["paired"])


def candidate_ranking(runs, shared_only=False):
    """Rank actual retrieved questions against the workload's intent groups."""
    original, retrained = (runs[a] for a in ARMS)
    sources = {r["id"]: r for r in original}
    pairs = []
    for x, y in zip(original, retrained, strict=True):
        if x["id"] != y["id"]:
            raise ValueError("Misaligned requests")
        if x["phase"] not in ("near", "free", "changed"):
            continue
        if not x["source"] or not y["source"]:
            raise ValueError("Expected both candidates")
        if not shared_only or x["source"] == y["source"]:
            pairs.append((x, y))

    # Count positive-negative wins by template block, including half credit for ties.
    # A bootstrap draw weights both endpoints of every comparison.
    blocks = np.array([(x["group"] - 1) // 4 for x in original])
    n = int(blocks.max()) + 1
    block = np.array([(x["group"] - 1) // 4 for x, _ in pairs])
    draws = np.random.default_rng(73).multinomial(n, np.full(n, 1 / n), size=5000)
    result = {"n": len(pairs)}
    samples = []
    for i, arm in enumerate(ARMS):
        valid = np.array([compatible(pair[i], sources[pair[i]["source"]]) for pair in pairs])
        score = np.array([pair[i]["sim"] for pair in pairs])
        margins = score[valid, None] - score[~valid]
        wins = (margins > 0) + .5 * (margins == 0)
        by_block = np.zeros((n, n))
        np.add.at(by_block, (block[valid, None], block[~valid]), wins)
        positives = draws @ np.bincount(block[valid], minlength=n)
        negatives = draws @ np.bincount(block[~valid], minlength=n)
        counts = positives * negatives
        if not wins.size or not counts.all():
            raise ValueError("AUROC requires both classes in each draw")
        samples.append(((draws @ by_block) * draws).sum(axis=1) / counts)
        result[arm] = dict(compatible=int(valid.sum()), auroc=float(wins.mean()))
    result["delta95"] = np.quantile(samples[1] - samples[0], [.025, .975]).tolist()
    return result


def publish(out):
    validate(out)
    runs = load(out / "paired.json")
    fixed = {r["id"]: r for r in load(out / "seed_scores.json")}
    ranking = dict(all_probes=candidate_ranking(runs), same_source=candidate_ranking(runs, True))
    table = []
    for pair in zip(*(runs[a] for a in ARMS), strict=True):
        row = {k: pair[0][k] for k in ("id", "group", "phase", "category", "query", "reference")}
        for arm, item in zip(ARMS, pair):
            raw = load(out / arm / "requests" / (item["id"] + ".json"))
            data = {k: item[k] for k in ("hit", "verified", "correct", "mismatch", "source",
                                         "sim", "guard", "verdict", "calls", "cost", "wall", "p")}
            data.update(answer=raw["answer"], source_check=raw["meta"]["source_check"],
                        fixed_similarity=fixed.get(item["id"], {}).get(arm), **item["thresholds"])
            row.update({arm + "_" + k: v for k, v in data.items()})
        table.append(row)
    dest = Path("experiments/evidence") / out.name
    dest.mkdir(parents=True, exist_ok=False)
    for name in ("comparison.json", "seed_ranking.json"):
        save(dest / name, load(out / name))
    save(dest / "candidate_ranking.json", ranking)
    with (dest / "decisions.csv").open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=table[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    print(ranking)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    stages = {"similarity": similarity, "summarize": summarize, "publish": publish}
    cli.add_argument("stage", choices=stages)
    args=cli.parse_args()
    stages[args.stage](args.out)
