"""Train a cross-encoder on labelled query pairs.

Pairs sharing a query stay in the same split to prevent training and test
overlap. Only training and model scoring require PyTorch.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Callable, Sequence

from app.pair_schema import check_development_path, check_development_rows, development_pairs

from app.pair_preprocessing import (
    DEFAULT_PAIR_MAX_LENGTH, load_pair_max_length, save_pair_max_length, validate_max_length,
)


def refuse_held_out(path) -> None:
    try:
        check_development_path(path)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


def load_pairs(path) -> list[dict]:
    refuse_held_out(path)
    return development_pairs(path, allow_unlabelled=True)


def components(pairs: Sequence[dict]) -> list[list[int]]:
    """Group pair indexes so that pairs sharing any query text are together (union-find over the query strings)."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for p in pairs:
        parent[find(p["query_a"])] = find(p["query_b"])
    groups: dict[str, list[int]] = {}
    for i, p in enumerate(pairs):
        groups.setdefault(find(p["query_a"]), []).append(i)
    return list(groups.values())


def split_by_group(pairs: Sequence[dict], test_fraction: float = 0.25, seed: int = 13) -> tuple[list[dict], list[dict]]:
    """Train/test split where no query text appears on both sides. The test side gets about `test_fraction` of the pairs."""
    comps = components(pairs)
    random.Random(seed).shuffle(comps)
    target, test_idx, n = test_fraction * len(pairs), [], 0
    for comp in comps:
        if n >= target:
            break
        test_idx += comp
        n += len(comp)
    test_set = set(test_idx)
    test = [pairs[i] for i in sorted(test_set)]
    train = [p for i, p in enumerate(pairs) if i not in test_set]
    shared = {q for p in train for q in (p["query_a"], p["query_b"])} & {q for p in test for q in (p["query_a"], p["query_b"])}
    if shared:
        raise AssertionError(f"leak: {len(shared)} query texts are in both train and test")
    return train, test


def training_examples(pairs: Sequence[dict]) -> list[tuple[str, str, float]]:
    """(a, b, 1.0 if same else 0.0), in both orders: "same question" does not depend on which came first. Exact repeats dropped."""
    check_development_rows(pairs)
    seen, out = {}, []
    for p in pairs:
        if p["label"] not in ("equivalent", "different"):
            raise ValueError("Training requires equivalent/different labels")
        y = 1.0 if p["label"] == "equivalent" else 0.0
        for a, b in ((p["query_a"], p["query_b"]), (p["query_b"], p["query_a"])):
            if (a, b) in seen and seen[a, b] != y:
                raise ValueError("Conflicting labels cannot be used for symmetric equivalence training")
            if (a, b) not in seen:
                seen[a, b] = y
                out.append((a, b, y))
    return out


def group_folds(pairs: Sequence[dict], k: int, seed: int = 13) -> list[list[int]]:
    """k folds of pair indexes, balanced by size, with every group of linked pairs inside a single fold."""
    comps = components(pairs)
    random.Random(seed).shuffle(comps)
    comps.sort(key=len, reverse=True)
    folds: list[list[int]] = [[] for _ in range(k)]
    for comp in comps:
        min(folds, key=len).extend(comp)
    return [sorted(f) for f in folds if f]


def out_of_fold_scores(pairs: Sequence[dict], k: int, train_fn: Callable[[list[dict], int], str],
                       scorer_factory: Callable[[str], Callable[[str, str], float]], seed: int = 13,
                       skip: Callable[[dict], bool] | None = None, cleanup: Callable[[str], None] | None = None,
                       log: Callable[[str], None] = lambda s: None) -> list[float | None]:
    """Score every pair with a model that never saw its group. train_fn(train_pairs, fold) -> model folder; scorer_factory(folder) -> scorer.
    Pairs for which skip(pair) is true (the guard stops them, so no verifier ever sees them) get None and are not scored."""
    folds = group_folds(pairs, k, seed)
    scores: list[float | None] = [None] * len(pairs)
    for n, held in enumerate(folds, 1):
        held_set = set(held)
        train = [p for i, p in enumerate(pairs) if i not in held_set]
        log(f"fold {n}/{len(folds)}: train on {len(train)} pairs, score {len(held)} unseen pairs")
        folder = train_fn(train, n)
        scorer = scorer_factory(folder)
        for i in held:
            if not (skip and skip(pairs[i])):
                scores[i] = float(scorer(pairs[i]["query_a"], pairs[i]["query_b"]))
        del scorer
        if cleanup:
            cleanup(folder)
    return scores


def save_scores(path, pairs: Sequence[dict], scores: Sequence[float | None]) -> None:
    if len(pairs) != len(scores):
        raise ValueError("Expected one score per pair")
    rows = [{"query_a": p["query_a"], "query_b": p["query_b"], "score": s} for p, s in zip(pairs, scores) if s is not None]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(rows, stream, indent=1, ensure_ascii=False, allow_nan=False)


def load_score_lookup(path) -> Callable[[str, str], float | None]:
    """Look up the measured direction only; a missing reverse score stays None."""
    table = {}
    for r in json.loads(Path(path).read_text(encoding="utf-8-sig")):
        key, score = (r["query_a"], r["query_b"]), r["score"]
        if score is None:
            continue
        if not isinstance(score, (float, int)) or isinstance(score, bool) or not math.isfinite(score):
            raise ValueError("Saved scores must be finite numbers")
        if key in table and table[key] != score:
            raise ValueError("Conflicting saved scores for the same directed pair")
        table[key] = score
    return lambda a, b: table.get((a, b))


def summary(pairs: Sequence[dict]) -> str:
    eq = sum(p["label"] == "equivalent" for p in pairs)
    return f"{len(pairs)} pairs ({eq} equivalent, {len(pairs) - eq} different), {len(components(pairs))} independent groups"


# the only part that needs torch / transformers

def _device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def train_cross_encoder(examples: Sequence[tuple[str, str, float]], base: str, out_dir: str, epochs: int = 5, lr: float = 2e-5,
                        batch_size: int = 16, max_length: int = DEFAULT_PAIR_MAX_LENGTH, seed: int = 13,
                        on_epoch: Callable[[int, float], None] | None = None) -> str:
    """Fine-tune `base` with a one-score head (binary cross-entropy) and save a folder that CrossEncoder(<folder>) can load."""
    max_length = validate_max_length(max_length)
    Path(out_dir).mkdir(parents=True, exist_ok=False)
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(seed)
    rng = random.Random(seed)
    device = _device()
    tokenizer = AutoTokenizer.from_pretrained(base)
    # num_labels=1 gives one score per pair; a base with a different head (e.g. 3-way NLI) gets a fresh head.
    model = AutoModelForSequenceClassification.from_pretrained(base, num_labels=1, ignore_mismatched_sizes=True).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * ((len(examples) + batch_size - 1) // batch_size)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda s: min((s + 1) / max(1, int(0.1 * steps)), max(0.0, (steps - s) / max(1, steps - int(0.1 * steps)))))
    loss_fn = torch.nn.BCEWithLogitsLoss()
    data = list(examples)
    for epoch in range(1, epochs + 1):
        model.train()
        rng.shuffle(data)
        total = 0.0
        for i in range(0, len(data), batch_size):
            batch = data[i:i + batch_size]
            enc = tokenizer([a for a, _, _ in batch], [b for _, b, _ in batch], truncation=True, max_length=max_length,
                            padding=True, return_tensors="pt").to(device)
            labels = torch.tensor([y for _, _, y in batch], dtype=torch.float32, device=device)
            logits = model(**enc).logits.squeeze(-1)
            loss = loss_fn(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step(); scheduler.step(); optimiser.zero_grad()
            total += loss.item() * len(batch)
        if on_epoch:
            on_epoch(epoch, total / len(data))
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    save_pair_max_length(out_dir, max_length)
    return out_dir


def make_scorer(model_dir: str, max_length: int | None = None) -> Callable[[str, str], float]:
    """Score a pair with a saved folder: the probability that the two queries are the same question."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    saved_length = load_pair_max_length(model_dir)
    if max_length is not None and validate_max_length(max_length) != saved_length:
        raise ValueError("Scoring max_length must match the saved training preprocessing.")
    max_length = saved_length
    device = _device()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()

    def score(a: str, b: str) -> float:
        enc = tokenizer(a, b, truncation=True, max_length=max_length, return_tensors="pt").to(device)
        with torch.no_grad():
            return float(torch.sigmoid(model(**enc).logits.squeeze()))
    return score
