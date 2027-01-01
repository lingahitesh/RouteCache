"""
Offline calibration: pick t_low, t_high and the verifier pass-threshold from LABELLED query pairs.

Pure functions only (no models, no I/O), so they are fast to test. scripts/calibrate.py supplies the embeddings and
verifier scores. The default rule models fixed thresholds and large-tier candidates:

    conflict from the parity guard          -> never served
    exact text match and similarity >= t_high -> served with no verifier
    any other similarity >= t_low           -> served only if verifier_score >= pass_threshold
    otherwise                               -> miss

A pair is "equivalent" (label 1: the cached answer is right for the new query) or "different" (label 0: serving it is a wrong hit).
The explicit similarity_only baseline retains the old similarity-only rule for
comparison, never for deployed-policy certification. scripts/check_config_on_pairs.py
calls the actual policy, including adaptive thresholds and provenance.
"""
from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from typing import Callable, Sequence

from app.pair_schema import canonical_label, check_development_rows
from app.risk.parity import candidate_conflict
from app.tuning.optimizer import wilson_bounds


@dataclass
class PairFeatures:
    query_a: str
    query_b: str
    label: int                     # 1 = equivalent, 0 = different
    sim: float
    conflict: str | None           # parity-guard reason, if any
    verifier_score: float | None   # None when the verifier was not run
    category: str = ""


def build_features(pairs: Sequence[dict], embed: Callable[[str], Sequence[float]],
                   verify_score: Callable[[str, str], float | None] | None = None, use_guard: bool = True) -> list[PairFeatures]:
    """pairs: [{"query_a","query_b","label": "equivalent"|"different", "category"?}]. embed must return unit vectors."""
    check_development_rows(pairs)
    labels = [canonical_label(p.get("label")) for p in pairs]
    out = []
    cache: dict[str, Sequence[float]] = {}
    def vec(t):
        if t not in cache:
            cache[t] = embed(t)
        return cache[t]
    for p, label in zip(pairs, labels):
        a, b = p["query_a"], p["query_b"]
        sim = float(sum(x * y for x, y in zip(vec(a), vec(b))))
        conflict = candidate_conflict(a, b) if use_guard else None      # use_guard=False: what the verifier does without the guard
        score = verify_score(a, b) if (verify_score is not None and not conflict) else None
        out.append(PairFeatures(a, b, int(label == "equivalent"), sim, conflict, score, p.get("category", "")))
    return out


def serves(pf: PairFeatures, t_low: float, t_high: float, pass_threshold: float, *,
           similarity_only: bool = False) -> bool:
    if pf.conflict:
        return False
    if pf.sim >= t_high and (similarity_only or pf.query_a == pf.query_b):
        return True
    if similarity_only:
        return False
    if pf.sim >= t_low:
        return pf.verifier_score is not None and pf.verifier_score >= pass_threshold
    return False


def evaluate(pairs: Sequence[PairFeatures], t_low: float, t_high: float, pass_threshold: float, z: float = 1.645,
             *, similarity_only: bool = False, served_decisions: Sequence[bool] | None = None) -> dict:
    if served_decisions is None:
        served_decisions = [serves(p, t_low, t_high, pass_threshold, similarity_only=similarity_only) for p in pairs]
    if len(served_decisions) != len(pairs) or any(type(s) is not bool for s in served_decisions):
        raise ValueError("Expected one boolean serve decision per pair")
    served = [p for p, decision in zip(pairs, served_decisions) if decision]
    wrong = sum(1 for p in served if p.label == 0)
    right = len(served) - wrong
    positives = sum(1 for p in pairs if p.label == 1)
    wrong_rate = wrong / len(served) if served else None
    return {
        "t_low": t_low, "t_high": t_high, "pass_threshold": pass_threshold,
        "served": len(served), "right": right, "wrong": wrong, "positives": positives,
        "hit_rate": right / positives if positives else None,          # share of reusable questions that were reused
        "wrong_rate": wrong_rate,                                      # share of served answers that were wrong
        "wrong_rate_upper": wilson_bounds(wrong_rate, len(served), z)[1] if served else None,   # ~95% upper bound
    }


def check_deployed(pairs: Sequence[PairFeatures], t_low: float, t_high: float, pass_threshold: float,
                   ceiling: float = 0.02, min_served: int = 20, z: float = 1.645, *,
                   served_decisions: Sequence[bool] | None = None) -> dict:
    """
    Judge ONE fixed setting (the one in config.yaml) on pairs it was not tuned on. Nothing is searched or fitted here.
    verdict: "PASS"          wrong-rate upper bound <= ceiling with at least min_served served pairs
             "TOO_FEW"       too few served pairs to say anything (collect more)
             "FAIL"          the upper bound is above the ceiling
    wrong_pairs lists every served pair that was labelled "different": read each one.
    Supply actual policy decisions for adaptive thresholds/provenance. Without them
    this is only the fixed-threshold, large-tier approximation described above.
    """
    if served_decisions is None:
        served_decisions = [serves(p, t_low, t_high, pass_threshold) for p in pairs]
    r = evaluate(pairs, t_low, t_high, pass_threshold, z, served_decisions=served_decisions)
    upper = r["wrong_rate_upper"]
    if r["served"] < min_served or upper is None:
        verdict = "TOO_FEW"
    else:
        verdict = "PASS" if upper <= ceiling else "FAIL"
    r.update({
        "ceiling": ceiling, "verdict": verdict, "n_pairs": len(pairs),
        "wrong_pairs": [{"query_a": p.query_a, "query_b": p.query_b, "sim": round(p.sim, 4), "verifier_score": p.verifier_score}
                        for p, decision in zip(pairs, served_decisions) if decision and p.label == 0],
        "guard_blocked_equivalent": sum(1 for p in pairs if p.conflict and p.label == 1),
        "guard_blocked_different": sum(1 for p in pairs if p.conflict and p.label == 0),
    })
    return r


def _frange(lo: float, hi: float, step: float) -> list[float]:
    n = int(round((hi - lo) / step))
    return [round(lo + i * step, 4) for i in range(n + 1)]


def grid_search(pairs: Sequence[PairFeatures], ceiling: float = 0.02, *, min_served: int = 20,
                t_low_grid: Sequence[float] | None = None, t_high_grid: Sequence[float] | None = None,
                pass_grid: Sequence[float] | None = None, min_gap: float = 0.02,
                similarity_only: bool = False) -> dict:
    """
    Best settings = highest hit rate whose wrong-rate UPPER bound stays under the ceiling.
    With fewer than min_served served pairs the bound is too loose to certify anything, so nothing is "certified".
    Ties go to the stricter setting (higher t_high, higher pass threshold, higher t_low).
    """
    t_low_grid = t_low_grid or _frange(0.70, 0.95, 0.01)
    t_high_grid = t_high_grid or (_frange(0.80, 0.99, 0.01) + [0.995, 1.0])
    has_verifier = any(p.verifier_score is not None for p in pairs)
    # A fine-tuned verifier is nearly 0 or 1, so the strict end of the scale needs finer steps than 0.01.
    pass_grid = (pass_grid or (_frange(0.50, 0.99, 0.01) + [0.995, 0.998, 0.999, 0.9995, 0.9999])) if has_verifier else [1.01]
    rows = []
    for th in t_high_grid:
        for tl in t_low_grid:
            if th - tl < min_gap:
                continue
            for pt in pass_grid:
                rows.append(evaluate(pairs, tl, th, pt, similarity_only=similarity_only))
    key = lambda r: (r["hit_rate"] or 0.0, r["t_high"], r["pass_threshold"], r["t_low"])
    certified = [r for r in rows if r["served"] >= min_served and r["wrong_rate_upper"] is not None and r["wrong_rate_upper"] <= ceiling]
    no_wrong = [r for r in rows if r["served"] > 0 and r["wrong"] == 0]
    return {
        "ceiling": ceiling, "n_pairs": len(pairs), "positives": sum(p.label for p in pairs),
        "best_certified": max(certified, key=key) if certified else None,
        "best_with_zero_wrong": max(no_wrong, key=key) if no_wrong else None,
        "certified_count": len(certified),
    }


def separation(pairs: Sequence[PairFeatures]) -> dict:
    """How well similarity alone separates the two kinds of pair, by category (shows where an embedding is blind)."""
    def stats(xs):
        xs = sorted(xs)
        return {"n": len(xs), "min": xs[0], "median": statistics.median(xs), "max": xs[-1]} if xs else {"n": 0}
    by_cat: dict[str, list[float]] = {}
    for p in pairs:
        by_cat.setdefault(p.category or ("equivalent" if p.label else "different"), []).append(p.sim)
    return {
        "equivalent": stats([p.sim for p in pairs if p.label == 1]),
        "different": stats([p.sim for p in pairs if p.label == 0]),
        "by_category": {k: stats(v) for k, v in by_cat.items()},
    }


def guard_report(pairs: Sequence[PairFeatures]) -> dict:
    """What the parity guard alone does: share of different pairs it stops, and equivalent pairs it wrongly stops."""
    diff = [p for p in pairs if p.label == 0]
    eq = [p for p in pairs if p.label == 1]
    by_cat: dict[str, dict] = {}
    for p in diff:
        c = by_cat.setdefault(p.category or "different", {"n": 0, "blocked": 0})
        c["n"] += 1
        c["blocked"] += bool(p.conflict)
    return {
        "different_blocked": sum(1 for p in diff if p.conflict), "different_total": len(diff),
        "equivalent_wrongly_blocked": sum(1 for p in eq if p.conflict), "equivalent_total": len(eq),
        "by_category": by_cat,
    }


def verifier_auroc(pairs: Sequence[PairFeatures]) -> float | None:
    """Probability that a random equivalent pair gets a higher verifier score than a random different pair (0.5 = blind, 1 = perfect)."""
    pos = [p.verifier_score for p in pairs if p.label == 1 and p.verifier_score is not None]
    neg = [p.verifier_score for p in pairs if p.label == 0 and p.verifier_score is not None]
    if not pos or not neg:
        return None
    wins = sum((a > b) + 0.5 * (a == b) for a in pos for b in neg)
    return wins / (len(pos) * len(neg))


def verifier_operating_point(pairs: Sequence[PairFeatures], ceiling: float = 0.02, min_served: int = 20, z: float = 1.645) -> dict | None:
    """
    The verifier alone, on pairs the guard let through: walk from strict to loose
    thresholds and retain the last passing threshold before the first subsequent
    failure. This conservative search need not find the globally lowest passing
    threshold. None if no threshold meets the sample-size and error-bound criteria.
    """
    scored = [p for p in pairs if p.verifier_score is not None and not p.conflict]
    positives = sum(p.label for p in scored)
    def at(t: float) -> dict | None:
        served = [p for p in scored if p.verifier_score >= t]
        if len(served) < min_served:
            return None
        wrong = sum(1 for p in served if p.label == 0)
        upper = wilson_bounds(wrong / len(served), len(served), z)[1]
        return {"pass_threshold": t, "served": len(served), "wrong": wrong, "wrong_rate_upper": upper,
                "hit_rate": (len(served) - wrong) / positives if positives else None, "_ok": upper <= ceiling}

    # After finding a passing threshold, stop at the first failure rather than
    # accepting a later passing tail diluted by additional easy correct pairs.
    # These are per-threshold bounds, not a simultaneous confidence guarantee.
    best = None
    for t in sorted({p.verifier_score for p in scored}, reverse=True):
        r = at(t)
        if r is None:
            continue                                      # too few served to certify anything yet
        if not r["_ok"]:
            if best is not None:
                break                                     # conservative stop, even if a later tail could pass
            continue                                      # not certifiable yet (small n makes the bound wide): keep loosening
        best = r
    if best is None:
        return None
    # Export a short number only if it is at least as strict as the chosen score, and report the numbers AT THE EXPORTED
    # value. Rounding to nearest could pick a looser threshold that admits extra wrong pairs than the ones certified.
    t = best["pass_threshold"]
    for digits in (4, 6):
        cand = math.ceil(t * 10 ** digits - 1e-9) / 10 ** digits
        if abs(cand - t) < 1e-9:
            cand = t                      # already a short number: export it untouched (no float-noise loss)
        r = at(cand)
        if r is not None and r["_ok"]:
            best = r
            break
    best.pop("_ok", None)
    return best


def suggest_config(report: dict) -> dict:
    """Config values worth copying, only where a setting could be certified; otherwise says what is missing."""
    out: dict = {"cache": {}, "verifier": {}, "notes": []}
    wv, so = report.get("with_verifier"), report["similarity_only"]
    best = (wv or {}).get("best_certified")
    if best:
        out["cache"] = {"t_low": best["t_low"], "t_high": best["t_high"]}
        out["verifier"] = {"pass_threshold": best["pass_threshold"]}
    elif so.get("best_certified"):
        out["notes"].append("Only the similarity-only baseline passed; it is not the deployed policy. "
                            "Do not copy its thresholds into config.yaml.")
    else:
        out["notes"].append("Nothing could be certified: too few labelled pairs, or similarity and the verifier cannot separate "
                            "the two kinds of pair. Do not change the thresholds on this evidence; add labelled pairs (see the guide).")
    return out


def format_suggestion(s: dict) -> str:
    lines = ["Suggested config.yaml values:"]
    if s["cache"]:
        lines += ["  cache:", f"    t_low: {s['cache']['t_low']}", f"    t_high: {s['cache']['t_high']}"]
    if s["verifier"]:
        lines += ["  verifier:", f"    pass_threshold: {s['verifier']['pass_threshold']}"]
    lines += [f"  # {n}" for n in s["notes"]]
    return "\n".join(lines)


def unscored_guard_pairs(pairs: Sequence[dict], verify_score) -> int:
    """Pairs the guard stops that have no verifier score. Saved scores skip them by default, so --no-guard cannot judge them."""
    return sum(1 for p in pairs if candidate_conflict(p["query_a"], p["query_b"]) and verify_score(p["query_a"], p["query_b"]) is None)


def calibration_report(pairs: Sequence[dict], embed, verify_score=None, ceiling: float = 0.02, min_served: int = 20,
                       use_guard: bool = True) -> dict:
    feats = build_features(pairs, embed, verify_score, use_guard)
    # similarity alone, no verifier: the safe-by-similarity threshold
    no_verifier = grid_search([PairFeatures(p.query_a, p.query_b, p.label, p.sim, p.conflict, None, p.category) for p in feats],
                              ceiling, min_served=min_served, similarity_only=True)
    report = {
        "n_pairs": len(feats), "positives": sum(p.label for p in feats),
        "separation": separation(feats), "guard": guard_report(feats),
        "verifier_auroc": verifier_auroc(feats),
        "similarity_only": no_verifier,
        "with_verifier": grid_search(feats, ceiling, min_served=min_served) if verify_score else None,
        "verifier_alone": verifier_operating_point(feats, ceiling, min_served) if verify_score else None,
    }
    report["suggestion"] = suggest_config(report)
    return report


def format_report(r: dict) -> str:
    L = [f"{r['n_pairs']} labelled pairs ({r['positives']} equivalent, {r['n_pairs'] - r['positives']} different)", ""]
    s = r["separation"]
    L.append("Similarity by kind of pair (median, min..max):")
    for k, v in s["by_category"].items():
        L.append(f"  {k:12} n={v['n']:<4} median {v['median']:.3f}   {v['min']:.3f}..{v['max']:.3f}") if v["n"] else None
    g = r["guard"]
    L += ["", f"Parity guard: stops {g['different_blocked']}/{g['different_total']} different pairs, "
              f"wrongly stops {g['equivalent_wrongly_blocked']}/{g['equivalent_total']} equivalent pairs"]
    for k, v in g["by_category"].items():
        L.append(f"  {k:12} {v['blocked']}/{v['n']} stopped")
    if r["verifier_auroc"] is not None:
        a = r["verifier_auroc"]
        L += ["", f"Verifier AUROC {a:.3f}  ({'blind' if a < 0.6 else 'weak' if a < 0.8 else 'usable' if a < 0.95 else 'strong'}; 0.5 = coin flip)"]

    def block(title, res):
        if res is None:
            return []
        out = ["", title, f"  certified settings (wrong-rate upper bound <= {res['ceiling']:.0%}): {res['certified_count']}"]
        for label, key in (("best certified", "best_certified"), ("best with zero wrong (small-sample, NOT certified)", "best_with_zero_wrong")):
            b = res[key]
            if b is None:
                out.append(f"  {label}: none")
            else:
                out.append(f"  {label}: t_low={b['t_low']} t_high={b['t_high']} verifier_pass={b['pass_threshold']}  "
                           f"hit rate {b['hit_rate']:.0%}  wrong {b['wrong']}/{b['served']} served  (upper bound {b['wrong_rate_upper']:.1%})")
        return out
    L += block("Similarity thresholds only (comparison baseline, NOT deployed policy):", r["similarity_only"])
    L += block("Thresholds + verifier:", r["with_verifier"])
    va = r.get("verifier_alone")
    if r.get("with_verifier") is not None:
        L += ["", "Verifier alone (pairs the guard let through): " + (f"pass_threshold {va['pass_threshold']} reuses {va['hit_rate']:.0%} of reusable pairs, {va['wrong']}/{va['served']} wrong (upper bound {va['wrong_rate_upper']:.1%})" if va else "no threshold can be certified")]
    L += ["", format_suggestion(r["suggestion"])]
    L += ["Fixed-threshold calibration assumes large-tier candidates. Check the deployed adaptive policy "
          "on separate labelled pairs with scripts/check_config_on_pairs.py."]
    return "\n".join(x for x in L if x is not None)
