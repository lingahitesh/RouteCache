"""Offline studies of query routing and pair ranking. All artifacts stay in a new directory."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

ENCODERS = {
    "mini": "sentence-transformers/all-MiniLM-L6-v2",
    "mpnet": "sentence-transformers/all-mpnet-base-v2",
    "bge": "BAAI/bge-base-en-v1.5",
    "e5": "intfloat/e5-base-v2",
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, data):
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def router_data():
    rows = read("data/router_labels_v2.json")
    texts = [r["query"] for r in rows]
    labels = np.array([r["label"] for r in rows])
    if len(set(q.casefold().strip() for q in texts)) != len(rows):
        raise ValueError("Group duplicates before cross-validation")
    return texts, labels


def contrast():
    from scripts.contrast_study import build
    sets = build(read("data/contrast_sets.json"))
    questions = sorted({r[k] for rows in sets.values() for r in rows for k in ("query_a", "query_b")})
    return sets, questions


def signature(texts):
    return hashlib.sha256(json.dumps(texts).encode()).hexdigest()


def encode(out):
    from sentence_transformers import SentenceTransformer
    texts, _ = router_data()
    _, questions = contrast()
    out.mkdir(parents=True, exist_ok=False)
    for key, name in ENCODERS.items():
        model = SentenceTransformer(name, device="cpu", local_files_only=True)
        for task, samples in [("router", texts), ("contrast", questions)]:
            if task == "contrast" and key != "mini":
                continue
            batch = ["query: " + q for q in samples] if key == "e5" else samples
            vectors = model.encode(batch, batch_size=32, show_progress_bar=False, normalize_embeddings=True)
            with (out / f"{task}_{key}.npz").open("xb") as f:
                np.savez(f, vectors=vectors, signature=signature(samples), encoder=name)
            print(task, key, vectors.shape, flush=True)
        del model


def matrix(out, task, key, texts):
    with np.load(out / f"{task}_{key}.npz", allow_pickle=False) as data:
        if str(data["signature"]) != signature(texts) or str(data["encoder"]) != ENCODERS[key]:
            raise ValueError("Embedding inputs changed")
        return data["vectors"].astype(float)


def pair_indices(rows, ids):
    a = np.array([ids[r["query_a"]] for r in rows])
    b = np.array([ids[r["query_b"]] for r in rows])
    y = np.array([r["label"] == "equivalent" for r in rows])
    return a, b, y


def fit_metric(x, indices, ridge, power):
    """Whiten typical paraphrase changes and preserve directions that distinguish intents."""
    a, b, match = indices
    delta = x[a] - x[b]

    def moment(d):
        return d.T @ d / len(d)

    same, diff = moment(delta[match]), moment(delta[~match])
    reg = np.eye(x.shape[1]) * (ridge * np.trace(same) / x.shape[1])
    vals, vec = np.linalg.eigh(same + reg)
    white = vec / np.sqrt(vals)
    strength, axes = np.linalg.eigh(white.T @ (diff + reg) @ white)
    return (white @ axes) * np.maximum(strength, 1e-12) ** (power / 2)


def metric_report(x, indices):
    a, b, y = indices
    sim = np.einsum("ij,ij->i", x[a], x[b])
    return dict(auroc=float(roc_auc_score(y, sim)), ap=float(average_precision_score(y, sim)))


def retrieval(x, rows, ids):
    from scripts.contrast_study import render
    topics = {(r["family"], r["topic"]) for r in rows}
    groups = [[ids[render(t, topic, side)] for t in f["templates"]]
              for f in read("data/contrast_sets.json") for topic in f["topics"]
              if (f["name"], topic) in topics for side in (0, 1)]
    g = np.array(groups)
    score = x[g[:, 1:].ravel()] @ x[g[:, 0]].T
    order = np.argsort(-score, axis=1)
    correct = order == np.repeat(np.arange(len(g)), 3)[:, None]
    return dict(probes=len(score), top1=int(correct[:, 0].sum()), top5=int(correct[:, :5].any(axis=1).sum()))


def projection(out):
    sets, texts = contrast()
    ids = {q: i for i, q in enumerate(texts)}
    x = matrix(out, "contrast", "mini", texts)
    train = pair_indices(sets["train"], ids)
    dev = pair_indices(sets["validation"], ids)
    base_recall = retrieval(x, sets["validation"], ids)
    best, params, transform = -1., None, None
    for ridge in (.01, .1, 1., 10., 100.):
        for power in (0., .5, 1., 1.5):
            w = fit_metric(x, train, ridge, power)
            z = normalize(x @ w)
            auc = metric_report(z, dev)["auroc"]
            recall = retrieval(z, sets["validation"], ids)
            if auc > best and recall["top1"] >= base_recall["top1"] - .02 * recall["probes"]:
                best, params, transform = auc, (ridge, power), w
    if transform is None:
        raise ValueError("No candidate within validation recall budget")
    report = dict(ridge=params[0], power=params[1], train_pairs=len(train[0]))
    for name, matrix_ in [("mini", x), ("projected", normalize(x @ transform))]:
        report[name] = {}
        for key in ("validation", "test"):
            rows = sets[key]
            groups = {r["family"] for r in sets["train"]}
            report[name][key] = {**metric_report(matrix_, pair_indices(rows, ids)), **retrieval(matrix_, rows, ids)}
            for seen in (True, False):
                sub = [r for r in rows if (r["family"] in groups) == seen]
                report[name][key]["seen" if seen else "novel"] = metric_report(matrix_, pair_indices(sub, ids))
    with (out / "projection.npy").open("xb") as f:
        np.save(f, transform)
    save(out / "projection.json", report)
    print(report)


def prompt_features(texts):
    """Style and task demands known before calling either provider."""
    patterns = [
        r"^(what|who|which|where|when|is|are|does|can|why)\b",
        r"^(explain|define|describe|tell|summari[zs]e)\b",
        r"\b(prove|derive|disprove|induction|counterexample|show that|justify|proof)\b",
        r"\b(find|calculate|compute|estimate|probability|solve|how many|how much)\b",
        r"\b(implement|class|function|script|algorithm|code|sql|python|java|program)\b",
        r"\b(plan|design|architect|build|implement|create|develop|system)\b",
        r"\b(compare|trade.?off|versus|vs|differences|choose|recommend|evaluate)\b",
        r"\b(debug|likely|cause|causes|diagnose|hypotheses|fix|investigate|failure)\b",
        r"\b(how|why|would|should|could|if|assume|assuming|given|suppose|must)\b",
        r"\b(and|then|also|including|include|with|without|under|while|but|or|each)\b",
        r"\b(one|two|three|four|five|six|seven|eight|nine|ten|at least|at most|exactly)\b",
        r"\b(small|simple|brief|briefly|basic|short|single|quick|beginner|sentence)\b",
        r"\b(the|a|an|to|of|for|in|this|it|that|from)\b",
        r"\b(concurrent|distributed|scalable|replication|consistency|database|requests|latency)\b",
        r"\d+", r"[,;:]", r"[-+*/=<>%]", r"[?]", r"[(){}]", r"[.]", r"""['"]"""
    ]
    rows = []
    for q in texts:
        words = re.findall(r"\w+", q)
        lengths = [len(t) for t in words] or [0]
        rows.append([len(q), len(words), len(set(words)), max(lengths), np.mean(lengths),
                     sum(len(t) > 7 for t in words), sum(w.isupper() for w in words),
                     *[len(re.findall(p, q.lower())) for p in patterns]])
    return np.log1p(rows)


def router_scores(texts, y, matrices, splits, regularization):
    from sklearn.linear_model import LogisticRegression
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.svm import SVC
    from app.router.embedding_router import fit_calibrated
    style = prompt_features(texts)
    names = ["current", *matrices, "style", "word", "character", "kernel", "blend"]
    predictions = {key: np.zeros(len(y)) for key in names}
    results = {key: [] for key in names}
    for tr, te in splits:
        scores = {}
        base = fit_calibrated(matrices["mini"][tr], y[tr], regularization)
        scores["current"] = base.predict_proba(matrices["mini"][te])[:, 1]
        for name, vectors in matrices.items():
            model = LogisticRegression(C=4, max_iter=500).fit(vectors[tr], y[tr])
            scores[name] = model.predict_proba(vectors[te])[:, 1]
        tree = ExtraTreesClassifier(n_estimators=200, min_samples_leaf=6, random_state=42, n_jobs=1)
        scores["style"] = tree.fit(style[tr], y[tr]).predict_proba(style[te])[:, 1]
        kernels = []
        for name, analyzer, ngram in [("word", "word", (1, 2)), ("character", "char_wb", (3, 5))]:
            vectorizer = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram, min_df=2, sublinear_tf=True)
            x = vectorizer.fit_transform([texts[i] for i in tr])
            z = vectorizer.transform([texts[i] for i in te])
            scores[name] = LogisticRegression(C=3, max_iter=500).fit(x, y[tr]).predict_proba(z)[:, 1]
            kernels.append(((x @ x.T).toarray(), (z @ x.T).toarray()))
        scaled = StandardScaler().fit(style[tr]).transform(style)
        from sklearn.metrics.pairwise import rbf_kernel
        sim = sum(x @ x[tr].T for x in matrices.values()) / len(matrices)
        k = .55 * sim + .20 * rbf_kernel(scaled, scaled[tr], gamma=.018)
        kt = k[tr] + .125 * sum(a for a, _ in kernels)
        kv = k[te] + .125 * sum(b for _, b in kernels)
        ranker = SVC(C=2., kernel="precomputed").fit(kt, y[tr])
        scores["kernel"] = 1 / (1 + np.exp(-ranker.decision_function(kv)))
        semantic = np.mean([scores[name] for name in matrices], axis=0)
        scores["blend"] = (.4 * semantic + .25 * scores["style"] + .2 * scores["kernel"]
                           + .075 * (scores["word"] + scores["character"]))
        for name in names:
            results[name].append(float(roc_auc_score(y[te], scores[name])))
            predictions[name][te] = scores[name]
    return results, predictions


def router(out):
    from sklearn.model_selection import StratifiedKFold
    texts, labels = router_data()
    inputs = {key: matrix(out, "router", key, texts) for key in ENCODERS}
    regularization = read("experiments/evidence/router.json")["regularization"]
    report = {"n": len(labels), "large": int(labels.sum()), "regularization": regularization, "seeds": [13, 14, 15]}
    scores = {}
    for seed in report["seeds"]:
        folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(texts, labels))
        results, _ = router_scores(texts, labels, inputs, folds, regularization)
        for name, vals in results.items():
            scores.setdefault(name, []).extend(vals)
        print(seed, {k: round(np.mean(v), 4) for k, v in scores.items()}, flush=True)
    report["repeated_cv"] = {k: dict(mean=float(np.mean(v)), sd=float(np.std(v)), folds=v) for k, v in scores.items()}
    save(out / "router.json", report)


def fusion(out):
    sets, texts = contrast()
    ids = {q: i for i, q in enumerate(texts)}
    x = matrix(out, "contrast", "mini", texts)
    z = normalize(x @ np.load(out / "projection.npy", allow_pickle=False))
    rows = sets["validation"]
    dev = pair_indices(rows, ids)
    floor = retrieval(x, rows, ids)["top1"]
    choices = []
    for weight in np.linspace(0, 1, 21):
        vec = np.column_stack((np.sqrt(1-weight) * x, np.sqrt(weight) * z))
        recall = retrieval(vec, rows, ids)["top1"]
        if recall >= floor:
            choices.append((metric_report(vec, dev)["auroc"], recall, float(weight)))
    best, top1, weight = max(choices)
    vec = np.column_stack((np.sqrt(1-weight) * x, np.sqrt(weight) * z))
    rows = sets["test"]
    known = {r["family"] for r in sets["train"]}
    novel = [r for r in rows if r["family"] not in known]
    report = dict(projected_weight=weight, validation_auroc=best, validation_top1=top1,
                  test={**metric_report(vec, pair_indices(rows, ids)), **retrieval(vec, rows, ids)},
                  novel=metric_report(vec, pair_indices(novel, ids)))
    print(report)
    save(out / "fusion.json", report)


def order_features(first, second):
    """Symmetric order, movement and grammatical context cues for a supplied pair."""
    from collections import Counter
    from difflib import SequenceMatcher
    a, b = sorted((first.split(), second.split()))
    na, nb = len(a), len(b)
    features = [min(na, nb), max(na, nb), abs(na-nb)]
    for n in (1, 2, 3, 4):
        left = Counter(zip(*(a[i:] for i in range(n))))
        right = Counter(zip(*(b[i:] for i in range(n))))
        shared = sum((left & right).values())
        features += [shared, min(na,nb)-n+1-shared, 2*shared/max(1, na+nb-2*n+2)]
    ca, cb = Counter(a), Counter(b)
    pos = {word: j for j, word in enumerate(b) if ca[word] == cb[word] == 1}
    pairs = [(i, pos[w]) for i, w in enumerate(a) if w in pos]
    swaps = [(i, j, k, l) for idx, (i,j) in enumerate(pairs) for k,l in pairs[idx+1:] if j > l]
    displacement = [abs(i-j) for i, j in pairs]
    features += [len(pairs), len(swaps), len(swaps)/max(1,len(pairs)**2),
                 sum(displacement), max(displacement, default=0), displacement.count(0),
                 sum(k-i == j-l for i,j,k,l in swaps),
                 sum(i==l and j==k for i,j,k,l in swaps),
                 sum(a[i].isnumeric() and a[k].isnumeric() for i,_,k,_ in swaps),
                 sum(a[i].istitle() and a[k].istitle() for i,_,k,_ in swaps)]
    blocks = SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()[:-1]
    features += [len(blocks), sum(s.size for s in blocks), max((s.size for s in blocks), default=0)]
    for anchors in [("from","to","by","before","after","between","against","than","over","under"),
                    ("of","on","in","at","with","for"), ("and","or",","), ("is","was","are","were","as")]:
        for offset in (-1,1):
            def links(words):
                return {(w.lower(), words[i+offset]) for i,w in enumerate(words)
                        if 0 <= i+offset < len(words) and w.lower() in anchors}
            x, y = links(a), links(b)
            features.extend([len(x & y), len(x ^ y)])
    return features


def paws(out):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from scipy.special import logit
    from eval.finalization import audit_key
    def data(split):
        with Path(f"data/paws/{split}.tsv").open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f, delimiter="\t"))
    frozen = read("experiments/evidence/paws.json")
    if hashlib.sha256(Path("data/paws/test.tsv").read_bytes()).hexdigest() != frozen["dataset"]:
        raise ValueError("PAWS test data do not match the frozen scores")
    rows = frozen["rows"]
    index = {r["id"]: r for r in data("test")}
    test = [index[r["id"]] for r in rows]
    train = data("train")
    def questions(items):
        return {audit_key(r[k]) for r in items for k in ("sentence1", "sentence2")}
    if questions(test) & questions(train):
        raise ValueError("Training sentence in frozen evaluation")
    def xy(items):
        return (np.array([order_features(r["sentence1"], r["sentence2"]) for r in items]),
                np.array([int(r["label"]) for r in items]))
    x, y = xy(train)
    z, truth = xy(test)
    if not np.array_equal(truth, [r["label"] for r in rows]):
        raise ValueError("Label mismatch")
    model = HistGradientBoostingClassifier(max_iter=160, max_leaf_nodes=24, l2_regularization=2.,
                                           random_state=42, early_stopping=False)
    model.fit(x, y)
    order = model.decision_function(z)
    scores = {k: np.array([r[k] for r in rows]) for k in ("cross", "nli", "sim", "alternative")}
    scores["order"] = order
    # Fixed combinations of ranking scores. They are not calibrated probabilities.
    scores["order_cross"] = order + .25 * logit(np.clip(scores["cross"], 1e-6, 1-1e-6))
    scores["order_nli"] = order + .25 * logit(np.clip(scores["nli"], 1e-6, 1-1e-6))
    report = dict(train=len(train), test=len(test), auroc={k: float(roc_auc_score(truth, v)) for k,v in scores.items()})
    save(out / "paws.json", report)
    print(report)


def rerank(out):
    """Reorder MiniLM's top five using the existing verifier. No retrieval labels enter scoring."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from scripts.contrast_study import BASE, render, load_pair_max_length
    sets, texts = contrast()
    ids = {q: i for i, q in enumerate(texts)}
    x = matrix(out, "contrast", "mini", texts)
    pairs = sets["test"]
    keys = {(r["family"], r["topic"]) for r in pairs}
    groups = [[ids[render(t, topic, side)] for t in family["templates"]]
              for family in read("data/contrast_sets.json") for topic in family["topics"]
              if (family["name"], topic) in keys for side in (0, 1)]
    g = np.array(groups)
    q, c = g[:, 1:].ravel(), g[:, 0]
    similarities = x[q] @ x[c].T
    nearest = np.argsort(-similarities, axis=1)[:, :5]
    model = AutoModelForSequenceClassification.from_pretrained(BASE, local_files_only=True).eval()
    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    def logits(left, right):
        result = []
        with torch.inference_mode():
            for i in range(0, len(left), 32):
                tokens = tokenizer([texts[k] for k in left[i:i+32]], [texts[k] for k in right[i:i+32]],
                                   truncation=True, max_length=load_pair_max_length(BASE), padding=True, return_tensors="pt")
                result.extend(model(**tokens).logits.flatten().tolist())
        return np.array(result)
    predictions = logits(np.repeat(q, 5), c[nearest.ravel()]).reshape(nearest.shape)
    picks = nearest[np.arange(len(q)), predictions.argmax(axis=1)]
    truth = np.repeat(np.arange(len(g)), 3)
    report = dict(probes=len(q), mini_top1=int((nearest[:, 0] == truth).sum()),
                  cross_top1=int((picks == truth).sum()), cross_calls=len(q)*5)
    print(report, flush=True)
    a, b, y = pair_indices(pairs, ids)
    known = {r["family"] for r in sets["train"]}
    novel = np.array([r["family"] not in known for r in pairs])
    raw = logits(a, b)
    report.update(cross_auroc=float(roc_auc_score(y, raw)), novel_auroc=float(roc_auc_score(y[novel], raw[novel])))
    save(out / "rerank.json", report)
    print(report)


def query_groups(texts, x):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse import csr_matrix
    spelling = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), binary=True, use_idf=False).fit_transform(texts)
    edges = (x @ x.T >= .80) | ((spelling @ spelling.T).toarray() >= .75)
    return connected_components(csr_matrix(edges), directed=False)


def grouped_router(out):
    """Repeat with similar queries kept together. Only query text enters the classifiers."""
    from sklearn.model_selection import StratifiedGroupKFold
    texts, labels = router_data()
    inputs = {key: matrix(out, "router", key, texts) for key in ENCODERS}
    x = inputs["mini"]
    count, groups = query_groups(texts, x)
    splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=13).split(x, labels, groups))
    for a, b in splits:
        if set(groups[a]) & set(groups[b]):
            raise ValueError("Group split across folds")
    c = read("experiments/evidence/router.json")["regularization"]
    report = dict(groups=int(count), largest=int(np.bincount(groups).max()))
    for key, data in [("single_encoder", {"mini": x}), ("four_encoders", inputs)]:
        results, _ = router_scores(texts, labels, data, splits, c)
        report[key] = {k: float(np.mean(v)) for k,v in results.items()}
    print(report)
    save(out / "grouped.json", report)


def soft_router(out, grouped=False):
    """Judge agreement as training confidence. Test labels and population remain unchanged."""
    from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
    from app.router.embedding_router import fit_calibrated
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from app.router.labels import resolve_label
    texts, y = router_data()
    judgments = [(r["judge_v1"], r["judge_v2"]) for r in read("data/router_labels_v2.json")]
    if [resolve_label(*j) for j in judgments] != y.tolist():
        raise ValueError("Original labels must match both judgments")
    confidence = np.array([1. if j in {("TIE", "TIE"), ("A", "B"), ("B", "A")} else .5
                           for j in judgments])
    x = matrix(out, "router", "mpnet", texts)
    style = prompt_features(texts)
    results = {key: [] for key in ["soft", "uniform"]}
    if grouped:
        mini = matrix(out, "router", "mini", texts)
        _, groups = query_groups(texts, mini)
        regularization = read("experiments/evidence/router.json")["regularization"]
        results.update(current=[], mpnet=[])
    for seed in (13, 14, 15):
        if grouped:
            folds = StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(texts, y, groups)
        else:
            folds = StratifiedKFold(5, shuffle=True, random_state=seed).split(texts, y)
        for train, test in folds:
            if grouped:
                base = fit_calibrated(mini[train], y[train], regularization)
                results["current"].append(float(roc_auc_score(y[test], base.predict_proba(mini[test])[:, 1])))
            for key in ("soft", "uniform"):
                w = confidence[train] if key == "soft" else np.ones(len(train))
                emb = LogisticRegression(C=4, max_iter=500).fit(x[train], y[train], sample_weight=w)
                if grouped and key == "uniform":
                    results["mpnet"].append(float(roc_auc_score(y[test], emb.predict_proba(x[test])[:, 1])))
                cues = make_pipeline(StandardScaler(), LogisticRegression(C=.15, max_iter=500))
                cues.fit(style[train], y[train], logisticregression__sample_weight=w)
                forest = ExtraTreesClassifier(n_estimators=160, random_state=13, min_samples_leaf=7)
                forest.fit(style[train], y[train], sample_weight=w)
                p = (.65 * emb.predict_proba(x[test])[:, 1] + .15 * cues.predict_proba(style[test])[:, 1]
                     + .20 * forest.predict_proba(style[test])[:, 1])
                results[key].append(float(roc_auc_score(y[test], p)))
    summary = {k: dict(mean=float(np.mean(v)), sd=float(np.std(v)), folds=v) for k,v in results.items()}
    save(out / ("confidence_grouped.json" if grouped else "confidence.json"), summary)
    print({k: v["mean"] for k,v in summary.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    stages = {"encode": encode, "projection": projection, "router": router,
              "fusion": fusion, "paws": paws, "rerank": rerank, "grouped": grouped_router,
              "confidence": soft_router, "confidence_grouped": lambda path: soft_router(path, grouped=True)}
    parser.add_argument("stage", choices=list(stages))
    args = parser.parse_args()
    with threadpool_limits(limits=1, user_api="blas"):
        stages[args.stage](args.output)
