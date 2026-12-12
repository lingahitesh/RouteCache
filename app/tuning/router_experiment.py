"""
Which inputs can a router actually learn from? Cross-validated comparison on your own router labels.

A single 80/20 split of a few hundred labels has only a handful of "large needed" queries in the test part, so its AUROC is
mostly luck. Here every query is scored out-of-fold (5 folds, repeated with different shuffles), which uses all the labels.

Feature sets compared:
  length only            sanity floor: how far does "longer query = harder" go?
  handcrafted (7)        what the router uses today (length, tokens, code, math, reasoning words, entities, risk flags)
  embedding              the query's sentence embedding (you already compute one for the cache)
  handcrafted+embedding  both
Also reported: how well the answers' LENGTH RATIO alone predicts the label. That is not a query feature (it is only known after
both models have answered); if it predicts the label very well, the judge is mostly rewarding the longer answer.
"""
from __future__ import annotations

import json
from typing import Callable, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

GOOD, WEAK = 0.75, 0.65      # AUROC bands used in the verdict
EMBEDDING_C_GRID = (0.001, 0.003, 0.01, 0.03, 0.1)   # smaller C = stronger regularisation; 384 inputs vs a few hundred labels needs a lot


def load_labels(path) -> list[dict]:
    """Rows with a 0/1 label, one per query (the last wins)."""
    rows = json.load(open(path, encoding="utf-8-sig"))
    by_query = {r["query"]: r for r in rows if r.get("label") in (0, 1)}
    return list(by_query.values())


def handcrafted_matrix(queries: Sequence[str]) -> np.ndarray:
    from app.risk.risk import extract as extract_risk
    from app.router.features import extract_router_features
    return np.array([extract_router_features(q, extract_risk(q)).to_vector() for q in queries], dtype=np.float64)


def cv_auroc(X: np.ndarray, y: np.ndarray, C: float = 1.0, folds: int = 5, repeats: int = 3, seed: int = 13) -> dict:
    """Mean and spread of the per-fold AUROC, plus the spread of the out-of-fold scores (a router whose scores barely vary is useless)."""
    y = np.asarray(y)
    if min(np.bincount(y, minlength=2)) < folds:
        raise ValueError(f"need at least {folds} labels of each kind for {folds}-fold cross-validation")
    aucs, last_scores = [], None
    for r in range(repeats):
        scores = np.zeros(len(y))
        for train, test in StratifiedKFold(folds, shuffle=True, random_state=seed + r).split(X, y):
            model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))
            model.fit(X[train], y[train])
            scores[test] = model.predict_proba(X[test])[:, 1]
            aucs.append(roc_auc_score(y[test], scores[test]))
        last_scores = scores
    return {"auroc": float(np.mean(aucs)), "auroc_sd": float(np.std(aucs)), "score_sd": float(np.std(last_scores))}


def compare(rows: Sequence[dict], embed: Callable[[Sequence[str]], np.ndarray], handcrafted=handcrafted_matrix,
            folds: int = 5, repeats: int = 3) -> dict:
    queries = [r["query"] for r in rows]
    y = np.array([r["label"] for r in rows])
    H = np.asarray(handcrafted(queries), dtype=np.float64)
    E = np.asarray(embed(queries), dtype=np.float64)
    sets = [("length only", H[:, :1], 1.0), ("handcrafted (7 features, current)", H, 1.0)]
    sets += [(f"embedding (C={c})", E, c) for c in EMBEDDING_C_GRID]
    sets += [("handcrafted + embedding (C=0.01)", np.hstack([H, E]), 0.01)]
    results = [{"name": n, **cv_auroc(X, y, c, folds, repeats)} for n, X, c in sets]
    out = {"n": len(y), "n_large": int(y.sum()), "results": results, "length_ratio_auroc": None}
    if all("small_chars" in r and "large_chars" in r for r in rows):
        ratio = np.array([r["large_chars"] / max(r["small_chars"], 1) for r in rows])
        out["length_ratio_auroc"] = float(roc_auc_score(y, ratio))
    best = max(results, key=lambda r: r["auroc"])
    out["best"] = best
    out["verdict"] = ("good" if best["auroc"] >= GOOD else "weak" if best["auroc"] >= WEAK else "none")
    return out


def format_comparison(res: dict) -> str:
    lines = [f"Router input comparison: {res['n']} labelled queries, {res['n_large']} 'large needed' ({res['n_large'] / res['n']:.0%}), "
             f"5-fold cross-validation repeated 3 times", "",
             f"{'features':<38}{'AUROC':>8}{'  +/-':>7}{'score sd':>10}"]
    for r in res["results"]:
        lines.append(f"{r['name']:<38}{r['auroc']:>8.3f}{r['auroc_sd']:>7.3f}{r['score_sd']:>10.3f}")
    lines.append("")
    b = res["best"]
    lines.append(f"Best: {b['name']} (AUROC {b['auroc']:.3f}).")
    lines.append({"good": "Good enough to deploy: AUROC >= 0.75.",
                  "weak": "Weak (0.65 to 0.75): routing would help a little and is risky; collect more labels or improve the labels first.",
                  "none": "No usable signal (AUROC < 0.65): these inputs cannot predict which queries need the large model. Do not deploy a trained router."}[res["verdict"]])
    if res["length_ratio_auroc"] is not None:
        lr = res["length_ratio_auroc"]
        lines.append(f"Label check: the answer length ratio (large chars / small chars) alone gives AUROC {lr:.3f} against the labels."
                     + (" That is high: the judge is probably rewarding the longer answer, so the labels measure length more than quality." if lr >= 0.85 else ""))
    lines.append("Differences under about 0.03 are within noise at this sample size.")
    return "\n".join(lines)


def choose_C(X: np.ndarray, y: np.ndarray, grid=EMBEDDING_C_GRID, folds: int = 5, repeats: int = 3) -> tuple[float, dict]:
    """Pick the regularisation strength with the best cross-validated AUROC."""
    scored = {c: cv_auroc(X, y, c, folds, repeats) for c in grid}
    best = max(scored, key=lambda c: scored[c]["auroc"])
    return best, scored[best]


def oof_probabilities(X: np.ndarray, y: np.ndarray, C: float, folds: int = 5, seed: int = 13) -> np.ndarray:
    """Out-of-fold probabilities from the same calibrated model that gets deployed, so thresholds read off here apply to it."""
    from sklearn.calibration import CalibratedClassifierCV
    y = np.asarray(y)
    out = np.zeros(len(y))
    for train, test in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y):
        base = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
        m = CalibratedClassifierCV(base, cv=3, method="sigmoid").fit(X[train], y[train])
        out[test] = m.predict_proba(X[test])[:, 1]
    return out


def operating_points(y: np.ndarray, p: np.ndarray, thresholds=(0.15, 0.20, 0.25, 0.30, 0.40, 0.50)) -> list[dict]:
    """For each router threshold: how many queries go to the small model, and how many 'large needed' queries are wrongly sent there."""
    y = np.asarray(y); p = np.asarray(p)
    rows = []
    for t in thresholds:
        small = p < t
        need = y == 1
        rows.append({"threshold": t, "sent_small": float(small.mean()),
                     "large_needed_sent_small": float((small & need).sum() / max(need.sum(), 1)),
                     "small_ok_sent_small": float((small & ~need).sum() / max((~need).sum(), 1))})
    return rows


def format_operating_points(rows: list[dict]) -> str:
    out = [f"{'threshold':>9}{'to small':>10}{'hard queries wrongly to small':>32}{'easy queries correctly to small':>34}"]
    for r in rows:
        out.append(f"{r['threshold']:>9.2f}{r['sent_small']:>10.0%}{r['large_needed_sent_small']:>32.0%}{r['small_ok_sent_small']:>34.0%}")
    return "\n".join(out)
