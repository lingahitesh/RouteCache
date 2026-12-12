"""
Fine-tune a small cross-encoder to say "same question?" on YOUR labelled pairs.

Why: the off-the-shelf verifiers were trained on other data (Quora duplicates, Wikipedia paraphrases, entailment). Your pairs are the
cases that matter (one changed word, a swapped role, a different intent). A few thousand of them are enough to teach a small model
what counts as "different" for your traffic.

The part that makes the number trustworthy is the SPLIT: pairs that share any query text always land on the same side, so the model
is never tested on a question it saw in training. Everything except `train_cross_encoder` / `make_scorer` is plain Python and is
tested without torch.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Callable, Sequence


def refuse_held_out(path) -> None:
    if "eval/stress_sets" in Path(path).resolve().as_posix():
        raise SystemExit(f"Refusing to use the held-out evaluation set: {path}")


def load_pairs(path) -> list[dict]:
    refuse_held_out(path)
    rows = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    return [r for r in rows if r.get("label") in ("equivalent", "different") and r.get("query_a") and r.get("query_b")]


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
    seen, out = set(), []
    for p in pairs:
        y = 1.0 if p["label"] == "equivalent" else 0.0
        for a, b in ((p["query_a"], p["query_b"]), (p["query_b"], p["query_a"])):
            if (a, b) not in seen:
                seen.add((a, b))
                out.append((a, b, y))
    return out


def summary(pairs: Sequence[dict]) -> str:
    eq = sum(p["label"] == "equivalent" for p in pairs)
    return f"{len(pairs)} pairs ({eq} equivalent, {len(pairs) - eq} different), {len(components(pairs))} independent groups"


# ---- the only part that needs torch / transformers ---------------------------------------------------------------------------

def _device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def train_cross_encoder(examples: Sequence[tuple[str, str, float]], base: str, out_dir: str, epochs: int = 3, lr: float = 2e-5,
                        batch_size: int = 16, max_length: int = 96, seed: int = 13,
                        on_epoch: Callable[[int, float], None] | None = None) -> str:
    """Fine-tune `base` with a one-score head (binary cross-entropy) and save a folder that CrossEncoder(<folder>) can load."""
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
            total += float(loss) * len(batch)
        if on_epoch:
            on_epoch(epoch, total / len(data))
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    return out_dir


def make_scorer(model_dir: str, max_length: int = 96) -> Callable[[str, str], float]:
    """Score a pair with a saved folder: the probability that the two queries are the same question."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = _device()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()

    def score(a: str, b: str) -> float:
        enc = tokenizer(a, b, truncation=True, max_length=max_length, return_tensors="pt").to(device)
        with torch.no_grad():
            return float(torch.sigmoid(model(**enc).logits.squeeze()))
    return score
