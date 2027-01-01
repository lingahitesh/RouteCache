"""Isolated encoder training and pair scoring, using only local models and frozen evaluations."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from experiments.ranking import contrast, ENCODERS, pair_indices, read, retrieval, save


def benchmarks():
    from eval.stress_sets.code_mixed import generate_code_mixed_pairs
    pilot = [dict(id=f"{r['id']}:{side}", query_a=r[side], query_b=r["seed"],
                  label="equivalent" if side=="same" else "different")
             for r in read("eval/final_acceptance_pilot.json") for side in ("same","different")]
    sets = dict(pilot=pilot, hinglish=generate_code_mixed_pairs(seed=42),
                adversarial=read("eval/stress_sets/adversarial_pairs.json"))
    scores = [json.loads(s) for s in Path("research/pilot_03/pair_scores.jsonl").read_text().splitlines()]
    for name, rows in sets.items():
        selected = [r for r in scores if r["dataset"]==name]
        for i,(r,s) in enumerate(zip(rows,selected,strict=True)):
            if r["label"]=="non_equivalent":
                r["label"]="different"
            if s["id"]!=r.get("id", f"{name}-{i+1:02}") or r["label"]!=s["label"]:
                raise ValueError(f"Frozen pair changed: {name} {i}")
            r.update(sim=s["sim"], nli=s["raw_nli"], cross=s["raw_cross_encoder"])
    paws = read("experiments/evidence/paws.json")
    path = Path("data/paws/test.tsv")
    if hashlib.sha256(path.read_bytes()).hexdigest()!=paws["dataset"]:
        raise ValueError("PAWS file changed")
    with path.open(encoding="utf-8-sig",newline="") as f:
        index = {r["id"]:r for r in csv.DictReader(f,delimiter="\t")}
    sets["paws"] = []
    for obs in paws["rows"]:
        r = index[obs["id"]]
        if int(r["label"])!=obs["label"]:
            raise ValueError("PAWS label changed")
        sets["paws"].append(dict(id=obs["id"],query_a=r["sentence1"],query_b=r["sentence2"],
            label="equivalent" if obs["label"] else "different",
            sim=obs["sim"], cross=obs["cross"], nli=obs["nli"]))
    return sets


def metrics(y,p):
    return dict(auroc=float(roc_auc_score(y,p)),ap=float(average_precision_score(y,p)))


def nli(out):
    import torch
    from scipy.special import logit
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    datasets = benchmarks()
    name = "cross-encoder/nli-deberta-v3-base"
    tok = AutoTokenizer.from_pretrained(name,local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(name,local_files_only=True).eval()
    ent = {v.lower():k for k,v in model.config.id2label.items()}["entailment"]
    report = {}
    for group,rows in datasets.items():
        a,b = [[r[key] for r in rows] for key in ("query_a","query_b")]
        scores = []
        for left,right in ((a,b),(b,a)):
            probs = []
            with torch.inference_mode():
                for i in range(0,len(rows),16):
                    x = tok(left[i:i+16],right[i:i+16],padding=True,truncation=True,max_length=512,return_tensors="pt")
                    probs.extend(model(**x).logits.softmax(-1)[:,ent].tolist())
            scores.append(probs)
        y = np.array([r["label"]=="equivalent" for r in rows])
        signals = {k:np.array([r[k] for r in rows]) for k in ("nli","sim","cross")}
        signals["nli_v3"] = np.minimum(*scores)
        signals["combined"] = logit(signals["cross"].clip(1e-6,1-1e-6)) + .25*logit(signals["nli_v3"].clip(1e-6,1-1e-6))
        report[group] = {k:metrics(y,p) for k,p in signals.items()}
        print(group,{k:round(v["auroc"],4) for k,v in report[group].items()},flush=True)
        save(out/f"nli_{group}.json",dict(forward=scores[0],backward=scores[1]))
    save(out/"nli.json",report)


def task_groups(rows,ids):
    """Each topic contains two intents with four independently phrased queries each."""
    from scripts.contrast_study import render
    topics = {(r["family"],r["topic"]) for r in rows}
    return np.array([[[ids[render(t,topic,side)] for t in family["templates"]] for side in (0,1)]
                     for family in read("data/contrast_sets.json") for topic in family["topics"]
                     if (family["name"],topic) in topics])


def assess(vectors,rows,ids,known):
    i,j,y = pair_indices(rows,ids)
    val = (vectors[i]*vectors[j]).sum(axis=1)
    new = np.array([r["family"] not in known for r in rows])
    return dict(**metrics(y,val),unseen=metrics(y[new],val[new]),
                familiar=metrics(y[~new],val[~new]),**retrieval(vectors,rows,ids))


def objective(v):
    """Pull together paraphrases, separate opposing intents and retain other-topic negatives."""
    import torch
    import torch.nn.functional as F
    x = v.view(-1,4,v.shape[-1])
    sims = x@x.transpose(-1,-2)
    pos = sims[:,~torch.eye(4,dtype=torch.bool)].view(-1,4,3)
    neg = x@x.view(-1,2,4,v.shape[-1]).flip(1).reshape_as(x).transpose(-1,-2)
    hard = F.softplus((.14+neg[...,None]-pos[:,:,None,:])/.055).mean()
    all_sims = v@v.T
    labels = torch.arange(len(v))//4
    same = labels[:,None]==labels
    cross = torch.logsumexp((all_sims/.07).masked_fill(same,-torch.inf),1)
    global_loss = F.softplus(cross[:,None]-pos.reshape(-1,3)/.07).mean()
    return hard+.35*global_loss+.2*(1-pos.mean())


def pooled(hidden,mask):
    import torch.nn.functional as F
    return F.normalize((hidden*mask.unsqueeze(-1)).sum(dim=1),dim=-1)


def train(out):
    import torch
    from copy import deepcopy
    from transformers import AutoTokenizer, AutoModel
    torch.manual_seed(42)
    sets,texts = contrast()
    ids = {q:i for i,q in enumerate(texts)}
    known = {r["family"] for r in sets["train"]}
    groups = task_groups(sets["train"],ids)
    if set(groups.ravel()) & {ids[r[k]] for split in ("validation","test")
                              for r in sets[split] for k in ("query_a","query_b")}:
        raise ValueError("Training and evaluation queries overlap")
    tokenizer = AutoTokenizer.from_pretrained(ENCODERS["mini"],local_files_only=True)
    model = AutoModel.from_pretrained(ENCODERS["mini"],local_files_only=True).eval()
    encoded = tokenizer(texts,padding=True,truncation=True,max_length=256,return_tensors="pt")
    cache,base = [],[]
    mask = encoded["attention_mask"]
    with torch.no_grad():
        for i in range(0,len(texts),128):
            outputs = model(**{k:v[i:i+128] for k,v in encoded.items()},output_hidden_states=True)
            cache.append(outputs.hidden_states[-3])
            base.append(pooled(outputs.last_hidden_state,mask[i:i+128]))
    hidden, original = torch.cat(cache), torch.cat(base)
    tail = model.encoder.layer[-2:]
    def forward(indices):
        h = hidden[indices]
        m = mask[indices]
        att = (1-m[:,None,None,:].float())*torch.finfo(h.dtype).min
        for layer in tail:
            h = layer(h,attention_mask=att)
            if isinstance(h,tuple):
                h = h[0]
        return pooled(h,m)
    with torch.no_grad():
        torch.testing.assert_close(forward(slice(0,128)),original[:128],atol=2e-5,rtol=2e-5)
    opt = torch.optim.AdamW(tail.parameters(),lr=2e-5,weight_decay=.01)
    val = sets["validation"]
    val_ids = sorted({ids[r[k]] for r in val for k in ("query_a","query_b")})
    log = []
    best = -1
    for epoch in range(13):
        if epoch:
            tail.train()
            for idx in torch.randperm(len(groups)).split(12):
                ii = groups[idx.numpy()].ravel()
                z = forward(ii)
                loss = objective(z)+.5*(1-(z*original[ii]).sum(1)).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(tail.parameters(),1.)
                opt.step()
        tail.eval()
        with torch.no_grad():
            vectors = original.clone()
            for i in range(0,len(val_ids),128):
                subset = val_ids[i:i+128]
                vectors[subset] = forward(subset)
            stats = assess(vectors.numpy(),val,ids,known)
        log.append(stats)
        score = .45*stats["auroc"]+.25*stats["unseen"]["auroc"]+.30*stats["top1"]/stats["probes"]
        print(epoch,stats["auroc"],stats["unseen"]["auroc"],stats["top1"],flush=True)
        if score > best+.0001:
            best, best_epoch, params = score, epoch, deepcopy(tail.state_dict())
        elif epoch-best_epoch>=3:
            break
    tail.load_state_dict(params)
    with (out/"minilm_tail.pt").open("xb") as f:
        torch.save(params,f)
    test = sets["test"]
    with torch.no_grad():
        vectors = torch.cat([forward(slice(i,i+128)) for i in range(0,len(texts),128)]).numpy()
        inputs = {k:v[:48] for k,v in encoded.items()}
        torch.testing.assert_close(pooled(model(**inputs).last_hidden_state,mask[:48]),
                                   torch.tensor(vectors[:48]),atol=2e-5,rtol=2e-5)
    result = dict(best_epoch=best_epoch,validation=log,original=assess(original.numpy(),test,ids,known),
                  tuned=assess(vectors,test,ids,known))
    print(result["tuned"],flush=True)
    save(out/"training.json",result)
    with (out/"vectors.npz").open("xb") as f:
        np.savez(f, original=original.numpy(),tuned=vectors,texts=np.array(texts))


def load_embedding(out):
    import torch
    from transformers import AutoTokenizer, AutoModel
    model = AutoModel.from_pretrained(ENCODERS["mini"],local_files_only=True).eval()
    tok = AutoTokenizer.from_pretrained(ENCODERS["mini"],local_files_only=True)
    model.encoder.layer[-2:].load_state_dict(torch.load(out/"minilm_tail.pt",map_location="cpu",weights_only=True))
    return tok,model


def transfer(out):
    import torch
    from scripts.contrast_study import norm
    tok,model = load_embedding(out)
    splits,_ = contrast()
    train_texts = {norm(r[k]) for r in splits["train"] for k in ("query_a","query_b")}
    report = {}
    for name,rows in benchmarks().items():
        texts = sorted({r[k] for r in rows for k in ("query_a","query_b")},key=lambda s:(len(s),s))
        shared = train_texts.intersection(norm(t) for t in texts)
        ids = {q:i for i,q in enumerate(texts)}
        arrays = []
        with torch.inference_mode():
            for i in range(0,len(texts),64):
                x = tok(texts[i:i+64],padding=True,truncation=True,max_length=256,return_tensors="pt")
                arrays.append(pooled(model(**x).last_hidden_state,x["attention_mask"]).numpy())
        x = np.concatenate(arrays)
        i,j,y = pair_indices(rows,ids)
        scores = (x[i]*x[j]).sum(1)
        report[name] = dict(**metrics(y,scores),shared_training_texts=len(shared),pairs=len(rows),
                            positives=int(y.sum()))
        print(name,report[name],flush=True)
    save(out/"transfer.json", report)


def retrieval_stats(scores, truth, novel):
    order = np.argsort(-scores,axis=1,kind="stable")
    correct = order[:,0]==truth
    best = scores[np.arange(len(truth)), order[:,0]]
    return dict(top1=int(correct.sum()), probes=len(best),
                top5=int((order[:,:5]==truth[:,None]).any(1).sum()),
                unseen_top1=int(correct[novel].sum()),unseen_probes=int(novel.sum()),
                correct_above_floor=int(np.sum(correct & (best>=.82))),
                incorrect_above_floor=int(np.sum(~correct & (best>=.82))))


def rerank(out):
    import torch
    from scripts.contrast_study import BASE,load_pair_max_length
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    splits,texts = contrast()
    ids = {q:i for i,q in enumerate(texts)}
    groups = task_groups(splits["test"],ids).reshape(-1,4)
    probes, candidates = groups[:,1:].ravel(),groups[:,0]
    truth = np.repeat(np.arange(len(groups)),3)
    known = {r["family"] for r in splits["train"]}
    novel = {ids[r[k]] for r in splits["test"] if r["family"] not in known for k in ("query_a","query_b")}
    unseen = np.isin(probes,list(novel))
    with np.load(out/"vectors.npz",allow_pickle=False) as data:
        if texts!=data["texts"].tolist():
            raise ValueError("Contrast corpus changed")
        sims = {key:data[key][probes]@data[key][candidates].T for key in ("original","tuned")}
    report = {key:retrieval_stats(matrix,truth,unseen) for key,matrix in sims.items()}
    print(report,flush=True)
    # Score only the union of both shortlists so that exactly the same pair has the same logit.
    neighbours = {k:np.argsort(-m,axis=1,kind="stable")[:,:5] for k,m in sims.items()}
    pairs = sorted({(i,int(j)) for order in neighbours.values() for i,row in enumerate(order) for j in row},
                   key=lambda ij:(len(texts[probes[ij[0]]])+len(texts[candidates[ij[1]]]),ij))
    model = AutoModelForSequenceClassification.from_pretrained(BASE,local_files_only=True).eval()
    tok = AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    scores = np.full(sims["original"].shape,np.nan)
    limit = load_pair_max_length(BASE)
    with torch.inference_mode():
        for start in range(0,len(pairs),32):
            i,j = np.array(pairs[start:start+32]).T
            features = tok([texts[p] for p in probes[i]],[texts[c] for c in candidates[j]],
                           truncation=True,max_length=limit,padding=True,return_tensors="pt")
            scores[i,j] = model(**features).logits.flatten().numpy()
    for key,index in neighbours.items():
        values = np.take_along_axis(scores,index,axis=1)
        if not np.isfinite(values).all():
            raise ValueError("Missing rerank scores")
        for k in (1,2,5):
            top = index[np.arange(len(index)),values[:,:k].argmax(axis=1)]
            right = top==truth
            report[key][f"rerank_{k}"] = dict(correct=int(right.sum()),unseen=int(right[unseen].sum()),
                                              pair_scores=k*len(right))
    print(report)
    save(out/"retrieval.json",report)


def audit(out):
    """Score human question-pair labels only. These samples were selected with the prior encoder."""
    import torch
    from scripts.contrast_study import norm
    splits,_ = contrast()
    seen = {norm(r[k]) for r in splits["train"] for k in ("query_a","query_b")}
    tok,model = load_embedding(out)
    original = type(model).from_pretrained(ENCODERS["mini"],local_files_only=True).eval()
    result = {}
    for i in (2,3,4,5):
        rows = read(f"data/pairs/tuner_audit_{i:02}/review.json")
        texts = sorted({r[k] for r in rows for k in ("query_a","query_b")},key=lambda q:(len(q),q))
        ids = {q:j for j,q in enumerate(texts)}
        left,right,y = pair_indices(rows,ids)
        if set(r["label"] for r in rows)!={"equivalent","different"}:
            raise ValueError("Missing human pair label")
        report = dict(n=len(rows),positives=int(y.sum()),shared_texts=len(seen.intersection(map(norm,texts))))
        for key,encoder in (("original",original),("tuned",model)):
            vectors = []
            with torch.inference_mode():
                for start in range(0,len(texts),64):
                    batch = tok(texts[start:start+64],padding=True,truncation=True,max_length=256,return_tensors="pt")
                    vectors.append(pooled(encoder(**batch).last_hidden_state,batch["attention_mask"]).numpy())
            x = np.concatenate(vectors)
            s = (x[left]*x[right]).sum(1)
            report[key] = dict(**metrics(y,s),matching_above_floor=int(((s>=.82)&y).sum()),
                               different_above_floor=int(((s>=.82)&~y).sum()))
        print(i,report,flush=True)
        result[str(i)] = report
    save(out/"audit.json",result)


def export(out):
    """Export a standalone sentence encoder and verify its vectors after reloading."""
    from sentence_transformers import SentenceTransformer
    import torch
    target = out / "encoder"
    target.mkdir(exist_ok=False)
    encoder = SentenceTransformer(ENCODERS["mini"],device="cpu",local_files_only=True)
    encoder[0].auto_model.encoder.layer[-2:].load_state_dict(
        torch.load(out/"minilm_tail.pt",map_location="cpu",weights_only=True))
    encoder.save_pretrained(str(target),create_model_card=False)
    restored = SentenceTransformer(str(target),device="cpu",local_files_only=True)
    sets,texts = contrast()
    ids = {s:i for i,s in enumerate(texts)}
    expected_indices = sorted({ids[r[k]] for r in sets["test"] for k in ("query_a","query_b")})
    embeddings = restored.encode([texts[i] for i in expected_indices],batch_size=64,
                                 normalize_embeddings=True,show_progress_bar=False)
    with np.load(out/"vectors.npz",allow_pickle=False) as arrays:
        expected = arrays["tuned"][expected_indices]
    np.testing.assert_allclose(embeddings,expected,rtol=1e-4,atol=1e-5)
    hashes = {}
    for file in sorted(target.rglob("*")):
        if file.is_file():
            with file.open("rb") as f:
                hashes[file.relative_to(target).as_posix()] = hashlib.file_digest(f,"sha256").hexdigest()
    result = dict(queries=len(expected_indices), max_error=float(np.max(np.abs(expected-embeddings))),files=hashes)
    print(result["queries"],result["max_error"])
    save(out/"export.json",result)


def intervals(out):
    """Resample whole family/topic units. Paired draws preserve shared wording and scores."""
    from scipy.stats import rankdata
    splits,texts = contrast()
    rows = splits["test"]
    ids = {s:i for i,s in enumerate(texts)}
    known = {r["family"] for r in splits["train"]}
    groups = {}
    for idx,r in enumerate(rows):
        groups.setdefault((r["family"],r["topic"]),[]).append(idx)
    a,b,y = pair_indices(rows,ids)
    with np.load(out/"vectors.npz",allow_pickle=False) as data:
        if data["texts"].tolist()!=texts:
            raise ValueError("Mismatched inputs")
        scores = []
        for key in ("original","tuned"):
            x = data[key]
            scores.append((x[a]*x[b]).sum(1))
    result = {}
    rng = np.random.default_rng(42)
    for tag in ("all","unseen"):
        units = np.array([v for (family,_),v in groups.items() if tag=="all" or family not in known])
        if not np.all(y[units].sum(1)*2==units.shape[1]):
            raise ValueError("Expected balanced units")
        ids_sample = rng.integers(len(units),size=(2000,len(units)))
        draws = []
        for draw in np.array_split(ids_sample,40):
            ii = units[draw].reshape(len(draw),-1)
            n = ii.shape[1]//2
            estimates = []
            for s in scores:
                ranks = rankdata(s[ii],axis=1)
                estimates.append(((ranks*y[ii]).sum(1)-n*(n+1)/2)/(n*n))
            draws.extend(estimates[1]-estimates[0])
        result[tag] = dict(units=len(units),draws=len(draws),gain95=np.quantile(draws,[.025,.975]).tolist())
    print(result)
    save(out/"intervals.json",result)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    tasks = {"nli":nli, "train":train, "transfer":transfer, "rerank":rerank, "audit":audit,
             "export":export, "intervals":intervals}
    cli.add_argument("task",choices=tasks)
    args = cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1,user_api="blas"):
        tasks[args.task](args.out)
