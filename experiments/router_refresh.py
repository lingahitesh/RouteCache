"""Train and evaluate query-only router candidates without touching the serving configuration."""
import argparse
from pathlib import Path
import hashlib
import pickle
import re

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from experiments.ranking import ENCODERS, matrix, query_groups, signature
from app.router.embedding_router import FORMAT, fit_calibrated
from app.router.labels import resolve_label
from experiments.router_collect import normalized, read, save, uncertain
from experiments.router_candidate import BLENDS, blend, component_scores, fit_parts, query_features


def corpus(out):
    old = read(Path("data/router_labels_v2.json"))
    fresh = read(out / "questions.json")
    texts = [r["query"] for r in old+fresh]
    if len(set(normalized(q) for q in texts)) != len(set(normalized(q) for q in texts[:len(old)]))+len(fresh):
        raise ValueError("Duplicate or overlapping prompts")
    return old, fresh, texts


def encode(out):
    from sentence_transformers import SentenceTransformer
    old, fresh, texts = corpus(out)
    for name in ["mini", "mpnet", "e5", "bge"]:
        target = out / ("refresh_"+name+".npz")
        if target.exists():
            matrix(out, "refresh", name, texts)
            continue
        model = SentenceTransformer(ENCODERS[name], local_files_only=True, device="cpu")
        batch = ["query: "+q for q in texts] if name=="e5" else texts
        vectors = model.encode(batch, normalize_embeddings=True, show_progress_bar=False, batch_size=32)
        with target.open("xb") as f:
            np.savez(f, vectors=vectors, signature=signature(texts), encoder=ENCODERS[name])
        del model
        print(name, vectors.shape, flush=True)
    _, groups = query_groups(texts, matrix(out, "refresh", "mini", texts))
    test = [i+len(old) for i,r in enumerate(fresh) if r["split"]=="test"]
    exclude = set(groups[test])
    blocked = [i for i,g in enumerate(groups) if g in exclude and i not in test]
    print("Overlaps excluded from training",blocked)


def check_label(row):
    if row["label"] not in (0,1) or resolve_label(row["judge_v1"], row["judge_v2"]) != row["label"]:
        raise ValueError(f"Inconsistent votes for {row.get('id')}")


def prepared(out, texts, old, fresh):
    """Remove near-neighbours of the holdout before fitting. Never read its votes here."""
    data = [dict(r, id=f"O{i:04}", source="original") for i,r in enumerate(old)]
    indices = list(range(len(old)))
    held = []
    for i,item in enumerate(fresh, len(old)):
        if item["split"]=="test":
            held.append(i)
            continue
        if not (out/(item["id"]+".json")).exists() and not (out/("pair_"+item["id"]+".json")).exists():
            continue
        row = read(out/(item["id"]+".json"))
        if any(item[k]!=row[k] for k in item):
            raise ValueError("Frozen prompt changed")
        data.append(dict(row, source="fresh"))
        indices.append(i)
    vectors = matrix(out, "refresh", "mini", texts)
    _, components = query_groups(texts, vectors)
    blocked = set(components[held])
    keep, dropped, group_names = [], [], []
    for i,r in zip(indices, data):
        check_label(r)
        if components[i] in blocked:
            dropped.append(r["id"])
            continue
        group_names.append(r.get("topic", "old:"+str(components[i])))
        review = out/("review_"+r["id"]+".json")
        secondary = None
        if review.exists():
            a = read(review)
            if a["query"]!=texts[i] or a["id"]!=r["id"] or a["label"]!=resolve_label(a["a"],a["b"]):
                raise ValueError("Secondary review does not match prompt")
            secondary = a["label"]
        keep.append(dict(id=r["id"], query=texts[i], source=r["source"], index=i, label=r["label"],
                         judge_v1=r["judge_v1"], judge_v2=r["judge_v2"], secondary=secondary,
                         protocol=r.get("protocol","single"), topic=r.get("topic")))
    # Keep related training topics together, including any near neighbours from the original set.
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    groups = np.array(group_names)
    keys = components[[r["index"] for r in keep]]
    _, g = connected_components(csr_matrix((groups[:,None]==groups) | (keys[:,None]==keys)), directed=False)
    for r,k in zip(keep,g):
        r["group"] = int(k)
    return keep, dropped, held


def training_weights(rows, mode):
    """Disagreement affects training influence only, never validation or test truth."""
    weights = []
    for row in rows:
        weight = 1.
        if mode in ("agreement","fresh") and uncertain(row):
            if row["secondary"] is None:
                weight = .5
            elif row["secondary"]!=row["label"]:
                weight = .2
        if mode == "fresh" and row["source"]=="fresh":
            weight *= 2.
        weights.append(weight)
    return np.array(weights)


def training_examples(rows, indices, mode):
    """A second opinion can supply a fractional target only inside the training fold."""
    selected = [rows[i] for i in indices]
    ix = np.array([r["index"] for r in selected])
    y = np.array([r["label"] for r in selected])
    weights = training_weights(selected, mode)
    if mode == "soft":
        disputed = np.array([r["secondary"] is not None and r["secondary"]!=r["label"] for r in selected])
        weights[disputed] = .65
        return (np.r_[ix,ix[disputed]], np.r_[y,1-y[disputed]],
                np.r_[weights,np.full(disputed.sum(),.35)])
    return ix,y,weights


def features(out, texts):
    x = query_features(texts)
    x.update({k:matrix(out,"refresh",k,texts) for k in ENCODERS})
    return x


def train(out):
    old, fresh, texts = corpus(out)
    rows, dropped, held = prepared(out, texts, old, fresh)
    x = features(out, texts)
    ix = np.array([r["index"] for r in rows])
    y = np.array([r["label"] for r in rows])
    groups = np.array([r["group"] for r in rows])
    recent = ix>=len(old)
    print("training",len(y),"fresh",recent.sum(),"excluded",dropped,"test",len(held),flush=True)
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(ix,y,groups))
    for tr,te in folds:
        if set(groups[tr]) & set(groups[te]):
            raise ValueError("Training fold overlaps validation")
    summary = {}
    all_parts = set().union(*BLENDS.values())
    scores = {}
    for mode in ["uniform","agreement","fresh","soft"]:
        preds = {name:np.zeros(len(rows)) for name in BLENDS}
        for tr, te in folds:
            parts = fit_parts(x, *training_examples(rows,tr,mode), all_parts)
            result = component_scores(parts, x, ix[te])
            for name in BLENDS:
                preds[name][te] = blend(result, name)
        for name,p in preds.items():
            key = mode+"/"+name
            scores[key] = p
            original = float(roc_auc_score(y[~recent],p[~recent]))
            new = float(roc_auc_score(y[recent],p[recent]))
            summary[key] = dict(original=original, fresh=new, mean=(original+new)/2,
                                pooled=float(roc_auc_score(y,p)))
        print(mode, {k:round(v["mean"],4) for k,v in summary.items() if k.startswith(mode)},flush=True)
    chosen = max(summary, key=lambda key:summary[key]["mean"])
    mode, name = chosen.split("/")
    final = training_examples(rows,range(len(rows)),mode)
    parts = fit_parts(x,*final,BLENDS[name])
    cal = LogisticRegression(C=100).fit(scores[chosen][:,None],y)
    if cal.coef_[0,0]<=0:
        raise ValueError("Ranking direction inverted")
    data = dict(format="router_refresh_v1", parts=parts, blend=name, calibration=cal,
                encoders={k:ENCODERS[k] for k in BLENDS[name] if k in ENCODERS}, signature=signature(texts))
    # Compare the exact same model family fitted without any new training examples.
    reference = fit_parts(x, ix[~recent],y[~recent],np.ones((~recent).sum()),
                          set(BLENDS[name]) | set(BLENDS["prior"]))
    with (out/"candidate.pkl").open("xb") as f:
        pickle.dump(data, f)
    with (out/"original_only.pkl").open("xb") as f:
        pickle.dump(reference, f)
    # Also retrain the deployed architecture at its original C, without changing the serving file.
    with Path("data/router_model_v2.pkl").open("rb") as f:
        deployed = pickle.load(f)
    small = fit_calibrated(x["mini"][ix], y, deployed["C"])
    with (out/"minilm_retrained.pkl").open("xb") as f:
        pickle.dump(dict(format=FORMAT, embedding_model=deployed["embedding_model"],
                         C=deployed["C"], model=small), f)
    for r,w in zip(rows,final[2]):
        r["weight"] = float(w)
        if mode=="soft" and w<1:
            r["secondary_weight"] = float(1-w)
    save(out/"training.json",rows)
    report = dict(n=len(rows), n_new=int(recent.sum()), positives=int(y.sum()),
                  n_test=len(held), excluded=dropped, selection=summary, chosen=chosen,
                  secondary=sum(r["secondary"] is not None for r in rows),
                  disagreements=sum(r["secondary"] is not None and r["secondary"]!=r["label"] for r in rows),
                  train_sha256=signature(rows), model_sha256=hashlib.sha256((out/"candidate.pkl").read_bytes()).hexdigest())
    save(out/"selection.json",report)
    print(chosen,summary[chosen])


def topic_intervals(y, scores, topics, n=2000):
    """Paired topic bootstrap. A resampled topic carries all its questions with it."""
    rng = np.random.default_rng(115)
    units = [np.flatnonzero(topics==k) for k in np.unique(topics)]
    draws = {k:[] for k in scores}
    for _ in range(n):
        take = np.concatenate([units[i] for i in rng.integers(0,len(units),size=len(units))])
        if len(np.unique(y[take]))<2:
            continue
        for k,p in scores.items():
            draws[k].append(float(roc_auc_score(y[take], p[take])))
    intervals = {k:np.quantile(v,[.025,.975]).tolist() for k,v in draws.items()}
    for k in ("serving","original_only"):
        delta = np.subtract(draws["candidate"],draws[k])
        intervals["gain_vs_"+k] = np.quantile(delta,[.025,.975]).tolist()
    return intervals


def evaluate(out):
    selection = read(out/"selection.json")
    rows = read(out/"training.json")
    if signature(rows)!=selection["train_sha256"]:
        raise ValueError("Training rows changed")
    if hashlib.sha256((out/"candidate.pkl").read_bytes()).hexdigest()!=selection["model_sha256"]:
        raise ValueError("Selected model changed")
    old, fresh, texts = corpus(out)
    test = []
    for i,q in enumerate(fresh,len(old)):
        if q["split"]!="test":
            continue
        row = read(out/(q["id"]+".json"))
        check_label(row)
        if any(row[k]!=q[k] for k in q):
            raise ValueError("Test question does not match manifest")
        test.append(dict(**q,index=i, label=row["label"], judge_v1=row["judge_v1"],judge_v2=row["judge_v2"]))
    if set(r["topic"] for r in test)&set(r["topic"] for r in rows):
        raise ValueError("Repeated topic in training and test")
    x = features(out, texts)
    idx = np.array([r["index"] for r in test])
    _, groups = query_groups(texts,x["mini"])
    if set(groups[idx])&set(groups[[r["index"] for r in rows]]):
        raise ValueError("Near duplicate in training and test")
    y = np.array([r["label"] for r in test])
    topics = np.array([r["topic"] for r in test])
    with (out/"candidate.pkl").open("rb") as f:
        candidate = pickle.load(f)
    if candidate["signature"]!=signature(texts):
        raise ValueError("Corpus changed after selection")
    with (out/"original_only.pkl").open("rb") as f:
        original = pickle.load(f)
    with Path("data/router_model_v2.pkl").open("rb") as f:
        serving = pickle.load(f)
    with (out/"minilm_retrained.pkl").open("rb") as f:
        retrained = pickle.load(f)
    raw = blend(component_scores(candidate["parts"],x,idx), candidate["blend"])
    probs = candidate["calibration"].predict_proba(raw[:,None])[:,1]
    historical = component_scores(original,x,idx)
    scores = dict(serving=serving["model"].predict_proba(x["mini"][idx])[:,1],
                  minilm_retrained=retrained["model"].predict_proba(x["mini"][idx])[:,1],
                  prior_mpnet=blend(historical,"prior"),
                  original_only=blend(historical,candidate["blend"]),
                  candidate=probs)
    metrics = {k:dict(auroc=float(roc_auc_score(y,p)), ap=float(average_precision_score(y,p)))
               for k,p in scores.items()}
    for k in ("serving","minilm_retrained","candidate"):
        p = scores[k]
        metrics[k].update(brier=float(brier_score_loss(y,p)), large_at_025=int((p>=.25).sum()),
                          misses_at_025=int(((p<.25)&(y==1)).sum()))
    report = dict(test=len(y), topics=len(set(topics)), positives=int(y.sum()), chosen=selection["chosen"],
                  metrics=metrics, ci95=topic_intervals(y,scores,topics), above_target=metrics["candidate"]["auroc"]>.8)
    consistent = np.array([not uncertain(r) for r in test])
    if np.unique(y[consistent]).size==2:
        report["agreement_diagnostic"] = dict(n=int(consistent.sum()), positives=int(y[consistent].sum()),
            auroc={k:float(roc_auc_score(y[consistent],p[consistent])) for k,p in scores.items()})
    for i,row in enumerate(test):
        row.update({k:float(p[i]) for k,p in scores.items()})
    save(out/"predictions.json",test)
    save(out/"holdout.json",report)
    print(report)


def benchmark(out):
    """Replay the earlier 1,000-label folds. New examples can enter only the fitting side."""
    from sklearn.model_selection import StratifiedKFold
    old, fresh, texts = corpus(out)
    rows = read(out/"training.json")
    selection = read(out/"selection.json")
    if signature(rows)!=selection["train_sha256"] or [r["query"] for r in rows[:len(old)]]!=texts[:len(old)]:
        raise ValueError("Historical benchmark rows changed")
    x = features(out,texts)
    y = np.array([r["label"] for r in old])
    _, groups = query_groups(texts[:len(old)], x["mini"][:len(old)])
    _, all_groups = query_groups(texts,x["mini"])
    mode, name = selection["chosen"].split("/")
    names = set(BLENDS[name])|set(BLENDS["prior"])
    extra = np.arange(len(old),len(rows))
    report = {}
    for scheme in ["random","grouped"]:
        scores = {}
        for seed in [13,14,15]:
            if scheme=="grouped":
                splits = StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(y,y,groups)
            else:
                splits = StratifiedKFold(5,shuffle=True,random_state=seed).split(y,y)
            for tr,te in splits:
                forbidden = set(all_groups[te])
                add = [i for i in extra if all_groups[rows[i]["index"]] not in forbidden]
                train_ix = np.concatenate([tr, np.array(add,dtype=int)])
                original = fit_parts(x,tr,y[tr],np.ones(len(tr)),names)
                baseline = component_scores(original,x,te)
                new = fit_parts(x,*training_examples(rows,train_ix,mode),names)
                refreshed = component_scores(new,x,te)
                p = dict(prior=blend(baseline,"prior"),prior_refit=blend(refreshed,"prior"),
                         original_only=blend(baseline,name),candidate=blend(refreshed,name))
                for k,v in p.items():
                    scores.setdefault(k,[]).append(float(roc_auc_score(y[te],v)))
            print(scheme,seed,{k:round(np.mean(v),5) for k,v in scores.items()},flush=True)
        report[scheme] = {k:dict(mean=float(np.mean(v)),folds=v) for k,v in scores.items()}
    save(out/"historical_cv.json",report)


def ablation(out):
    """Development-only comparison of extra data and label reliability on original folds."""
    old, _, texts = corpus(out)
    rows = read(out/"training.json")
    selection = read(out/"selection.json")
    if signature(rows)!=selection["train_sha256"]:
        raise ValueError("Training inputs changed")
    name = selection["chosen"].split("/")[1]
    x = features(out,texts)
    _, groups = query_groups(texts[:len(old)],x["mini"][:len(old)])
    _, all_groups = query_groups(texts,x["mini"])
    y = np.array([r["label"] for r in old])
    scores = {}
    for seed in [13,14,15]:
        for tr,te in StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(y,y,groups):
            forbidden = set(all_groups[te])
            added = [i for i in range(len(old),len(rows)) if all_groups[rows[i]["index"]] not in forbidden]
            for scale in [0.,.25,1.]:
                indices = np.r_[tr,added].astype(int) if scale else tr
                for mode in ("uniform","agreement","soft"):
                    ix,labels,w = training_examples(rows,indices,mode)
                    w[ix>=len(old)] *= scale
                    model = fit_parts(x,ix,labels,w,BLENDS[name])
                    p = blend(component_scores(model,x,te),name)
                    scores.setdefault(f"{mode}/{scale}",[]).append(float(roc_auc_score(y[te],p)))
        print(seed,{k:round(float(np.mean(v)),5) for k,v in scores.items()},flush=True)
    save(out/"data_ablation.json",{k:dict(mean=float(np.mean(v)),folds=v) for k,v in scores.items()})


def snapshot(out):
    """Keep prompt-level votes portable without distributing provider recordings."""
    old, fresh, _ = corpus(out)
    manifest = []
    for item in fresh:
        file = out/(item["id"]+".json")
        if file.exists():
            row = read(file)
            check_label(row)
            assert all(item[k]==row[k] for k in item)
            manifest.append({k:v for k,v in row.items() if k not in ("small_answer","large_answer")})
        elif item["split"]=="train" and not (out/("pair_"+item["id"]+".json")).exists():
            manifest.append(dict(**item, label=None, reason="incomplete_response"))
        else:
            raise ValueError("Missing primary review")
    reviewed = [read(file) for file in sorted(out.glob("review_*.json"))]
    allowed = {f"O{i:04}" for i in range(len(old))} | {r["id"] for r in fresh if r["split"]=="train"}
    if not all(r["id"] in allowed for r in reviewed):
        raise ValueError("Test examples in training review")
    save(Path("data/router_refresh_01.json"),dict(original_sha256=signature(old),rows=manifest,reviews=reviewed))


def restore(out):
    """Rebuild the experiment inputs offline in an empty directory."""
    data = read(Path("data/router_refresh_01.json"))
    if data["original_sha256"]!=signature(read(Path("data/router_labels_v2.json"))):
        raise ValueError("Original router corpus has changed")
    out.mkdir(parents=True,exist_ok=False)
    questions = []
    for row in data["rows"]:
        key = row["id"]
        if not re.fullmatch(r"Q[0-9]{2}-[0-9]{2}",key):
            raise ValueError("Bad question ID")
        questions.append({k:row[k] for k in ("id","topic","query","split")})
        if row["label"] is not None:
            save(out/(key+".json"),row)
    for vote in data["reviews"]:
        if not re.fullmatch(r"Q[0-9]{2}-[0-9]{2}|O[0-9]{4}",vote["id"]):
            raise ValueError("Bad review ID")
        save(out/("review_"+vote["id"]+".json"),vote)
    save(out/"questions.json",questions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    actions = {"encode":encode, "train":train, "evaluate":evaluate, "snapshot":snapshot, "restore":restore,
               "benchmark":benchmark, "ablation":ablation}
    parser.add_argument("stage", choices=actions)
    args = parser.parse_args()
    with threadpool_limits(limits=1, user_api="blas"):
        actions[args.stage](args.directory)
