"""CPU retraining on contrast sets. Run from the project root with a new output path."""
import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
import random
import re
import sys
import time
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.risk.parity import candidate_conflict
from app.tuning.finetune import load_pair_max_length, save_pair_max_length

SEED = 51071
BASE = ROOT / "models/verifier_ft_deberta"


def save(path, data):
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)


def norm(text):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).casefold())


def render(template, topic, side):
    text = re.sub(r"\[([^][]+)\]", lambda m: m[1].split("/")[side], template)
    if "<" in text:
        left, right = topic.split(" and ")
        text = text.replace("<", left).replace(">", right)
    return text.replace("@", topic)


def build(bank):
    """Split before pairing. Each family/topic combination belongs to one split."""
    rng = random.Random(SEED)
    sets = {"train": [], "validation": [], "test": []}
    seen = set()
    for j, family in enumerate(bank):
        topics = list(family["topics"])
        rng.shuffle(topics)
        for i, topic in enumerate(topics):
            if j >= 28:
                split = "validation" if j < 30 else "test"
            else:
                split = "train" if i < 16 else "validation" if i < 18 else "test"
            forms = [[render(t, topic, side) for t in family["templates"]] for side in range(2)]
            keys = {norm(q) for q in sum(forms, [])}
            if len(keys) != 8 or seen & keys:
                raise ValueError(f"Repeated question for {topic}: {seen & keys}")
            seen.update(keys)
            alternatives = list(itertools.product(*forms))
            # Include the closest same-frame contrasts and balance the two labels.
            off_diagonal = [pair for k, pair in enumerate(alternatives) if k % 5]
            negatives = list(zip(*forms)) + rng.sample(off_diagonal, 8)
            positives = [pair for group in forms for pair in itertools.combinations(group, 2)]
            for label, examples in [("different", negatives), ("equivalent", positives)]:
                for a, b in examples:
                    if rng.randrange(2):
                        a, b = b, a
                    sets[split].append(dict(query_a=a, query_b=b, label=label, family=family["name"],
                                            topic=topic, split=split,
                                            dataset_split="development" if split == "train" else "test"))
    return sets


def encode(model, tokenizer, rows, batch, directory):
    import torch
    cache = directory / "features.pt"
    if cache.exists():
        raise FileExistsError("Use a new study directory to avoid reusing stale encoder features")
    model.eval()
    encoded = tokenizer([r["query_a"] for r in rows], [r["query_b"] for r in rows],
                        truncation=True, max_length=load_pair_max_length(BASE))
    order = sorted(range(len(rows)), key=lambda i: len(encoded["input_ids"][i]))
    features = torch.empty((len(rows), model.config.hidden_size))
    start = time.monotonic()
    for i in range(0, len(order), batch):
        ids = order[i:i+batch]
        tokens = tokenizer.pad([{k: values[j] for k, values in encoded.items()} for j in ids],
                               padding=True, return_tensors="pt")
        with torch.no_grad():
            x = model.deberta(**tokens).last_hidden_state[:, :1]
            features[ids] = x[:, 0]
            if i == 0:
                expected = model(**tokens).logits
                torch.testing.assert_close(expected, model.classifier(model.pooler(x)))
        if i % (batch*25) == 0:
            print(i+len(ids), len(rows), round(time.monotonic()-start, 1), "s", flush=True)
    with cache.open("xb") as f:
        torch.save(features, f)
    return features


def train(sets, directory, batch):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from copy import deepcopy
    from sklearn.metrics import roc_auc_score, average_precision_score
    from config.config import load_config
    torch.manual_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(BASE, local_files_only=True)
    rows = sum(sets.values(), [])
    x = encode(model, tokenizer, rows, batch, directory)
    y = torch.tensor([float(r["label"] == "equivalent") for r in rows])
    n, v = len(sets["train"]), len(sets["validation"])
    head = torch.nn.Sequential(model.pooler, model.dropout, model.classifier, torch.nn.Flatten(0))
    start = deepcopy(head.state_dict())
    opt = torch.optim.AdamW(head.parameters(), lr=0.0002)
    loss = torch.nn.BCEWithLogitsLoss()
    trace = []
    best_loss, best, best_epoch = float("inf"), None, 0
    for epoch in range(1, 31):
        head.train()
        for ids in torch.randperm(n).split(128):
            opt.zero_grad()
            err = loss(head(x[ids, None]), y[ids])
            err.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.)
            opt.step()
        head.eval()
        with torch.no_grad():
            score = loss(head(x[n:n+v, None]), y[n:n+v]).item()
        trace.append(score)
        if score < best_loss - 0.0001:
            best_loss, best_epoch, best = score, epoch, deepcopy(head.state_dict())
        if epoch - best_epoch >= 4:
            break
    result = dict(validation_bce=trace, best_epoch=best_epoch, seed=SEED, patience=4)
    truth = y[n+v:].numpy()
    threshold = load_config().verifier.pass_threshold
    allowed = torch.tensor([not candidate_conflict(r["query_a"], r["query_b"]) for r in sets["test"]])
    for name, state in (("baseline", start), ("candidate", best)):
        head.load_state_dict(state)
        with torch.no_grad():
            logits = head(x[n+v:, None])
            probabilities = torch.sigmoid(logits)
            passed = probabilities >= threshold
            ok = y[n+v:].bool()
            result[name] = dict(auc=roc_auc_score(truth, logits.numpy()),
                                ap=average_precision_score(truth, logits.numpy()),
                                bce=loss(logits, y[n+v:]).item(), threshold=threshold,
                                true_accepts=int((passed & ok).sum()), false_accepts=int((passed & ~ok).sum()),
                                guarded_true_accepts=int((passed & allowed & ok).sum()),
                                guarded_false_accepts=int((passed & allowed & ~ok).sum()))
            save(directory / f"{name}_scores.json", probabilities.tolist())
    checkpoint = directory / "candidate"
    checkpoint.mkdir()
    model.save_pretrained(checkpoint)
    tokenizer.save_pretrained(checkpoint)
    save_pair_max_length(checkpoint, load_pair_max_length(BASE))
    save(directory / "training.json", result)
    print(result)


def compare_embeddings(sets, directory):
    """One cached wording per intent, with the other three as retrieval queries."""
    import numpy as np
    from sentence_transformers import SentenceTransformer
    from sklearn.metrics import roc_auc_score

    rows = sets["test"]
    bank = json.loads((ROOT / "data/contrast_sets.json").read_text(encoding="utf8"))
    topics = {(r["family"], r["topic"]) for r in rows}
    groups = [[render(t, topic, side) for t in family["templates"]]
              for family in bank for topic in family["topics"]
              if (family["name"], topic) in topics for side in (0, 1)]
    labels = np.array([r["label"] == "equivalent" for r in rows])
    results = {}
    for name in ("all-MiniLM-L6-v2", "all-mpnet-base-v2"):
        encoder = SentenceTransformer("sentence-transformers/" + name, device="cpu", local_files_only=True)
        questions = sum(groups, [])
        start = time.monotonic()
        vectors = encoder.encode(questions, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        seconds = time.monotonic() - start
        by_text = dict(zip(questions, vectors))
        sims = np.array([by_text[r["query_a"]] @ by_text[r["query_b"]] for r in rows])
        cached = vectors[::4]
        probes = vectors.reshape(len(groups), 4, -1)[:, 1:].reshape(-1, vectors.shape[1])
        correct = np.repeat(np.arange(len(groups)), 3)
        similarities = probes @ cached.T
        order = np.argsort(-similarities, axis=1)
        top = order[:, 0]
        above = similarities.max(axis=1) >= .82
        results[name] = dict(dimensions=int(vectors.shape[1]), encode_seconds=seconds,
                             source_count=len(groups), query_count=len(probes),
                             correct_first=int((top == correct).sum()),
                             recall_at_1=float((top == correct).mean()),
                             recall_at_5=float((order[:, :5] == correct[:, None]).any(axis=1).mean()),
                             incorrect_top_above_floor=int(((top != correct) & above).sum()),
                             negative_median=float(np.median(sims[~labels])),
                             positive_median=float(np.median(sims[labels])),
                             auc=roc_auc_score(labels, sims))
        print(name, results[name], flush=True)
        del encoder
    save(directory / "embeddings.json", results)


def operating_point(rows, scores, cutoff=None):
    """Select by validation coverage or assess one previously fixed cutoff."""
    from app.tuning.optimizer import wilson_bounds
    ranked = sorted(((score, r["label"] == "different")
                     for r, score in zip(rows, scores, strict=True)
                     if not candidate_conflict(r["query_a"], r["query_b"])), reverse=True)
    n = wrong = 0
    best = None

    def metrics(threshold):
        rate = wrong / n if n else None
        return dict(cutoff=threshold, accepted=n, wrong=wrong, error_rate=rate,
                    upper95=wilson_bounds(rate or 0., n, 1.645)[1])

    for score, group in itertools.groupby(ranked, key=lambda item: item[0]):
        if cutoff is not None and score < cutoff:
            break
        for _, different in group:
            n += 1
            wrong += int(different)
        if cutoff is None and metrics(score)["upper95"] <= .02:
            best = metrics(score)
    return best if cutoff is None else metrics(cutoff)


def calibrate(sets, directory):
    """Exploratory validation selection with the saved head. Never change serving config."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    path = directory / "candidate"
    model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True).eval()
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    features = torch.load(directory / "features.pt", map_location="cpu", weights_only=True)
    v = sets["validation"]
    n = len(sets["train"])
    with torch.inference_mode():
        x = features[n:n + len(v), None]
        scores = torch.sigmoid(model.classifier(model.pooler(x))).flatten().tolist()
        # Check the exported checkpoint against the cached feature path.
        tokens = tokenizer([r["query_a"] for r in v[:8]], [r["query_b"] for r in v[:8]],
                           padding=True, truncation=True, max_length=load_pair_max_length(path), return_tensors="pt")
        torch.testing.assert_close(torch.sigmoid(model(**tokens).logits.flatten()),
                                   torch.tensor(scores[:8]), atol=1e-4, rtol=1e-4)
    chosen = operating_point(v, scores)
    result = dict(validation=chosen, test=None, checkpoint_checks=8)
    if chosen:
        heldout = json.loads((directory / "candidate_scores.json").read_text())
        result["test"] = operating_point(sets["test"], heldout, chosen["cutoff"])
    save(directory / "calibration.json", result)
    print(result)


def replay(directory, batch):
    """Retention on historical hits only. These reviews already informed the parity rules."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from config.config import load_config
    rows = json.loads((ROOT / "data/pairs/tuner_audit_05/review.json").read_text(encoding="utf8"))
    if len(rows) != 400 or any(r["label"] not in ("equivalent", "different") for r in rows):
        raise ValueError("Expected all 400 historical pair grades")
    cutoff = json.loads((directory / "calibration.json").read_text())["validation"]["cutoff"]
    report = {}
    for name, path, threshold in [("baseline", BASE, load_config().verifier.pass_threshold),
                                  ("candidate", directory / "candidate", cutoff)]:
        model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True).eval()
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        scores = []
        with torch.inference_mode():
            for i in range(0, len(rows), batch):
                part = rows[i:i+batch]
                tokens = tokenizer([r["query_a"] for r in part], [r["query_b"] for r in part],
                                   truncation=True, padding=True, max_length=load_pair_max_length(path),
                                   return_tensors="pt")
                scores.extend(torch.sigmoid(model(**tokens).logits.flatten()).tolist())
        report[name] = operating_point(rows, scores, threshold)
        print(name, report[name], flush=True)
        del model
    save(directory / "historical_replay.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stage", choices=["prepare", "train", "embed", "calibrate", "replay"], required=True)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    bank = json.loads((ROOT / "data/contrast_sets.json").read_text(encoding="utf8"))
    sets = build(bank)
    if args.stage == "prepare":
        args.output.mkdir(parents=True, exist_ok=False)
        for split, rows in sets.items():
            save(args.output / f"{split}.json", rows)
            print(split, Counter(r["label"] for r in rows))
        return
    for split, rows in sets.items():
        if rows != json.loads((args.output / f"{split}.json").read_text(encoding="utf8")):
            raise ValueError("Contrast data changed since preparation")
    if args.stage == "train":
        train(sets, args.output, args.batch)
    elif args.stage == "calibrate":
        calibrate(sets, args.output)
    elif args.stage == "replay":
        replay(args.output, args.batch)
    else:
        compare_embeddings(sets, args.output)


if __name__ == "__main__":
    main()
