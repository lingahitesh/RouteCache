"""Optional local inference pass. Write only aggregate inputs and anonymous scores."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(path):
    if Path(path).name == "config.json":
        return hashlib.sha256(Path(path).read_text(encoding="utf8").encode()).hexdigest()
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def record(path, content):
    raw = json.dumps(content, indent=2, allow_nan=False) + "\n"
    with path.open("x", encoding="utf8") as f:
        f.write(raw)


def router(cfg, app, embedder):
    from app.router import create_router
    from app.router.labels import resolve_label, is_position_biased
    from app.router.embedding_router import fit_calibrated
    from app.tuning.router_experiment import handcrafted_matrix
    from sklearn.model_selection import StratifiedKFold
    from threadpoolctl import threadpool_limits

    data = read(cfg["router_data"])
    texts = [r["query"] for r in data]
    if len(set(" ".join(t.casefold().split()) for t in texts)) != len(texts):
        raise ValueError("Duplicate queries must be assigned to the same fold")
    labels = np.asarray([r["label"] for r in data])
    tier_names = ("small", "large")
    predictions = {}
    folds = np.zeros(len(data), dtype=int)
    split = StratifiedKFold(cfg["folds"], shuffle=True, random_state=cfg["seed"])
    indices = list(split.split(texts, labels))
    vectors = embedder.embed_batch(texts).astype(float)
    handmade = handcrafted_matrix(texts)
    c = create_router().C
    # Temporary fold models never call save() or change deployment thresholds.
    with threadpool_limits(limits=1):
        for name, x in [("embedding", vectors), ("handcrafted", handmade),
                        ("length", handmade[:, :1]), ("combined", np.column_stack((vectors, handmade)))]:
            scores = np.empty(len(labels))
            for number, (train, test) in enumerate(indices):
                folds[test] = number
                model = fit_calibrated(x[train], labels[train], c)
                scores[test] = model.predict_proba(x[test])[:, 1]
            predictions[name] = scores

    index = defaultdict(list)
    for path in sorted(Path(cfg["usage_directory"]).glob("*.json")):
        item = read(path)
        if item.get("replayed") is False and item.get("tokens_estimated") is False:
            index[item["model_name"], item["text"], item["tokens_out"]].append(item)
    results = []
    for i, r in enumerate(data):
        first, second = r["judge_v1"], r["judge_v2"]
        if resolve_label(first, second) != r["label"]:
            raise ValueError("Inconsistent order-normalized judge label")
        preference = ("unresolved" if is_position_biased(first, second) else
                      "large" if r["label"] else
                      "small" if resolve_label(second, first) else "tie")
        row = {"fold": int(folds[i]), "label": r["label"], "preference": preference,
               **{k: round(float(v[i]), 9) for k,v in predictions.items()}}
        for tier in tier_names:
            candidates = index[app.models[tier].name, r[tier+"_answer"], r[tier+"_tokens_out"]]
            if len(candidates)==1:
                row[tier] = [candidates[0][k] for k in ("tokens_in","tokens_out","latency_ms")]
        row["long_query"] = len(texts[i]) >= 120
        results.append(row)
    if not any("small" in r and "large" in r for r in results):
        raise ValueError("Local recorded outputs unavailable. Use the included offline replay instead.")
    return dict(rows=results, regularization=c, threshold=app.router.threshold,
                dataset=digest(cfg["router_data"]), prices={k:read(cfg["prices"])[k]["price_per_million"]
                for k in tier_names}, pricing_source=digest(cfg["prices"]),
                judges=sorted(set(r["judge_model"] for r in data)))


def paws_sample(cfg):
    from eval.finalization import historical_queries, audit_key
    from random import Random
    seen = set()
    for path in sorted(Path("data/pairs").glob("*.json")) + [Path("data/groups.json"), Path(cfg["router_data"])]:
        seen.update(audit_key(q) for q in historical_queries(read(path)))
    def records(path):
        with open(path, encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f, delimiter="\t"))
    for name in ("train","dev"):
        for r in records(f"data/paws/{name}.tsv"):
            seen.update(audit_key(r[k]) for k in ("sentence1","sentence2"))
    rows = records(cfg["paws_test"])
    Random(cfg["seed"]).shuffle(rows)
    selected = []
    for r in rows:
        keys = {audit_key(r[k]) for k in ("sentence1","sentence2")}
        if len(keys)!=2 or seen.intersection(keys):
            continue
        seen.update(keys)
        selected.append(r)
        if len(selected)==cfg["paws_pairs"]:
            return selected
    raise ValueError("Insufficient disjoint PAWS pairs")


def pairs(cfg, app, embedder):
    from app.risk.parity import candidate_conflict, normalize_query
    from app.risk.risk import extract, compute_risk_score
    from app.pair_preprocessing import load_pair_max_length
    from app.verifier.cross_encoder import STCrossEncoder, _id2label
    from app.verifier.nli import DEFAULT_NLI_MODEL
    from app.verifier.nli_math import bidirectional_entailment, entailment_index
    from app.embeddings.embedder import Embedder

    sample = paws_sample(cfg)
    prompts = [(normalize_query(x["sentence1"]),normalize_query(x["sentence2"])) for x in sample]
    def similarities(model):
        em = model.embed_batch([q for pair in prompts for q in pair])
        return np.sum(em[0::2] * em[1::2],axis=1)
    primary = similarities(embedder)
    alt = similarities(Embedder(cfg["alternate_embedding"],normalize=True))
    model = app.verifier.model_name
    cross = STCrossEncoder(model,max_length=load_pair_max_length(model))
    scores = cross.predict(prompts,batch_size=16,show_progress_bar=False)
    del cross
    nli = STCrossEncoder(DEFAULT_NLI_MODEL,max_length=512)
    ent = entailment_index(_id2label(nli))
    both = nli.predict([q for a,b in prompts for q in ((a,b),(b,a))],batch_size=16,show_progress_bar=False)
    results=[]
    for i, (a,b) in enumerate(prompts):
        risk = compute_risk_score(extract(a,app.risk.features))
        results.append(dict(id=sample[i]["id"],label=int(sample[i]["label"]),
            risk=float(risk), conflict=candidate_conflict(a,b), sim=float(primary[i]),
            alternative=float(alt[i]),cross=float(scores[i]),
            nli=min(bidirectional_entailment(both[2*i],both[2*i+1],ent))))
    return dict(rows=results, dataset=digest(cfg["paws_test"]), threshold=app.verifier.pass_threshold,
                low=app.cache.t_low, high=app.cache.t_high, slope=app.risk.adaptive_slope,
                selected_cutoff=read(cfg["development_baseline"])["max_f1"]["threshold"],
                model_sha256=digest(Path(model)/"model.safetensors"), nli=DEFAULT_NLI_MODEL,
                embedding=app.embedding.model_name, alternate=cfg["alternate_embedding"])


def collect(cfg, output):
    from app.embeddings.embedder import Embedder
    from config.config import load_config
    app = load_config()
    embedder = Embedder()
    for name, task in (("router", router),("paws", pairs)):
        print("Collecting",name,flush=True)
        result = task(cfg,app,embedder)
        result["settings"] = digest("config/config.yaml")
        result["experiment"] = digest("experiments/config.json")
        record(output/(name+".json"),result)
        print("Wrote",name,len(result["rows"]),flush=True)
