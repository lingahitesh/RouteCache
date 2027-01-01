"""
Pure threshold-optimization maths. No I/O and no heavy imports, so it is
fast to unit-test and safe to call from a background thread.

Vocabulary
  Obs.ok  True  = the cached answer was acceptable (verifier SAFE / judge "correct")
          False = a wrong hit
  Obs.weight = (1 / sampling probability) x (confidence in the label source)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class Obs:
    sim: float
    ok: bool
    weight: float = 1.0


@dataclass
class TuneParams:
    ceiling: float = 0.02                 # max tolerated wrong-hit rate when serving directly
    z: float = 1.645                      # one-sided ~95%: needed to CERTIFY a threshold as safe
    z_violation: float = 2.326            # one-sided ~99%: needed to DECLARE a violation (avoids jumpiness)
    min_n_eff: float = 30.0               # minimum effective sample before trusting a tail
    grid_lo: float = 0.70
    grid_hi: float = 0.995
    grid_step: float = 0.005
    t_high_bounds: tuple = (0.85, 0.99)   # hard limits, never leave these
    t_low_bounds: tuple = (0.70, 0.95)
    min_gap: float = 0.02                 # t_high - t_low must stay >= this
    min_pass_rate: float = 0.25           # verify band must pass at least this often to be worth running
    alpha: float = 0.30                   # smoothing: move this fraction toward the target per cycle
    max_tighten: float = 0.03             # fast to become stricter
    max_loosen: float = 0.005             # slow to become looser


@dataclass
class Proposal:
    t_low: float
    t_high: float
    info: dict


# statistics
def kish_n(weights: Sequence[float]) -> float:
    """Effective sample size for weighted data."""
    s, s2 = sum(weights), sum(w * w for w in weights)
    return (s * s / s2) if s2 > 0 else 0.0


def wilson_bounds(p: float, n: float, z: float) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 1.0
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(max(p * (1 - p) / n + z * z / (4 * n * n), 0.0))
    return max(0.0, (c - m) / d), min(1.0, (c + m) / d)


def _grid(P: TuneParams) -> list[float]:
    n = int(round((P.grid_hi - P.grid_lo) / P.grid_step))
    return [round(P.grid_hi - i * P.grid_step, 4) for i in range(n + 1)]   # descending


def _clamp(x: float, lo_hi: tuple) -> float:
    return min(max(x, lo_hi[0]), lo_hi[1])


# t_high: lowest similarity that is still safe to serve without verification
def optimize_t_high(obs: Sequence[Obs], P: TuneParams) -> tuple[float | None, str, dict]:
    """
    Walk down from the top of the grid. For each candidate t look at every
    observation with sim >= t, estimate its weighted wrong rate, and take the
    Wilson upper bound. Keep the lowest t whose upper bound is <= ceiling;
    stop at the first t that has enough data and fails.

    status: "certified"    -> returned t is the lowest provably safe one
            "violated"     -> data show the wrong rate is above the ceiling
            "insufficient" -> not enough data to certify anything (hold)
    """
    best, best_info, seen_uncertain = None, {}, False
    for t in _grid(P):
        tail = [o for o in obs if o.sim >= t and o.weight > 0]
        if not tail:
            continue
        ws = [o.weight for o in tail]
        n_eff = kish_n(ws)
        if n_eff < P.min_n_eff:
            continue
        rate = sum(o.weight for o in tail if not o.ok) / sum(ws)
        _, ucb = wilson_bounds(rate, n_eff, P.z)
        lcb, _ = wilson_bounds(rate, n_eff, P.z_violation)
        if ucb <= P.ceiling:
            best, best_info = t, {"t": t, "n_eff": round(n_eff, 1), "wrong_rate": round(rate, 4), "ucb": round(ucb, 4)}
        elif lcb > P.ceiling:
            # Errors are demonstrably above the ceiling in this tail.
            if best is None and not seen_uncertain:
                return None, "violated", {"t": t, "n_eff": round(n_eff, 1), "wrong_rate": round(rate, 4), "lcb": round(lcb, 4)}
            break
        elif best is not None:
            break          # lower t is no longer certifiable: keep the last certified one
        else:
            seen_uncertain = True
        # else: not enough evidence at this depth yet (e.g. 0 errors in 40 samples cannot
        # certify 2%) -- keep walking down; the tail grows as t decreases.
    return (best, "certified", best_info) if best is not None else (None, "insufficient", {})



def violated_at(obs: Sequence[Obs], t: float, P: TuneParams) -> bool:
    """True only if data demonstrate that serving everything with sim >= t breaks the ceiling."""
    tail = [o for o in obs if o.sim >= t and o.weight > 0]
    if not tail:
        return False
    ws = [o.weight for o in tail]
    n_eff = kish_n(ws)
    if n_eff < P.min_n_eff:
        return False
    rate = sum(o.weight for o in tail if not o.ok) / sum(ws)
    return wilson_bounds(rate, n_eff, P.z_violation)[0] > P.ceiling


# t_low: where the verifier starts passing often enough to be worth running
def isotonic_increasing(points: list[tuple[float, float, float]]) -> list[float]:
    """Weighted pool-adjacent-violators. points = [(x, y, w)] sorted by x."""
    blocks: list[list[float]] = []
    for _, y, w in points:
        blocks.append([w * y, w, 1])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            b = blocks.pop()
            blocks[-1][0] += b[0]; blocks[-1][1] += b[1]; blocks[-1][2] += b[2]
    out: list[float] = []
    for swy, sw, c in blocks:
        out += [swy / sw] * int(c)
    return out


def optimize_t_low(obs: Sequence[Obs], t_high: float, P: TuneParams) -> tuple[float | None, str, dict]:
    pts = sorted((o.sim, 1.0 if o.ok else 0.0, o.weight) for o in obs if o.sim < t_high and o.weight > 0)
    if not pts:
        return None, "insufficient", {}
    fit = isotonic_increasing(pts)
    for i, (x, _, _) in enumerate(pts):
        if fit[i] >= P.min_pass_rate:
            n_eff = kish_n([w for _, _, w in pts[i:]])
            if n_eff >= P.min_n_eff:
                return round(x, 3), "ok", {"t": round(x, 3), "fitted_pass_rate": round(fit[i], 3), "n_eff": round(n_eff, 1)}
            return None, "insufficient", {}
    return None, "never_passes", {"max_fitted": round(max(fit), 3)}


# put the two together
def propose(obs: Sequence[Obs], cur_low: float, cur_high: float, P: TuneParams) -> Proposal:
    hi, hi_status, hi_info = optimize_t_high(obs, P)
    if violated_at(obs, cur_high, P):
        # Today's value is demonstrably unsafe: tighten to the best provable value, else as far as allowed.
        tgt_high = hi if (hi_status == "certified" and hi > cur_high) else max(P.t_high_bounds[1], cur_high)
    elif hi_status == "certified" and hi <= cur_high:
        tgt_high = hi                          # provably safe lower value exists: loosen toward it
    else:
        tgt_high = cur_high                    # no proof either way: hold (benefit of the doubt)
    if tgt_high != cur_high:               # holding is never clamped: no evidence means no change
        tgt_high = _clamp(tgt_high, P.t_high_bounds)

    lo, lo_status, lo_info = optimize_t_low(obs, tgt_high, P)
    if lo_status == "ok":
        tgt_low = lo
    elif lo_status == "never_passes":
        tgt_low = P.t_low_bounds[1]          # verifying never pays off: shrink the band
    else:
        tgt_low = cur_low
    tgt_low = min(_clamp(tgt_low, P.t_low_bounds), tgt_high - P.min_gap)
    return Proposal(round(tgt_low, 4), round(tgt_high, 4),
                    {"t_high_status": hi_status, "t_high": hi_info, "t_low_status": lo_status, "t_low": lo_info, "n_obs": len(obs)})


def step_toward(cur: float, target: float, P: TuneParams, bounds: tuple) -> float:
    """Smoothed, rate-limited, asymmetric move. Higher threshold = stricter."""
    delta = P.alpha * (target - cur)
    delta = min(delta, P.max_tighten) if delta > 0 else max(delta, -P.max_loosen)
    new = cur + delta
    lo_b, hi_b = bounds
    # Bounds limit how far the tuner may MOVE a value outward; they never drag a value that is already outside them
    # (e.g. a hand-set t_high of 1.0 against a 0.99 cap) back in without evidence. Evidence-backed steps TOWARD the
    # permitted range are allowed, one rate-limited step at a time.
    if delta > 0 and new > hi_b:
        new = max(hi_b, cur)
    elif delta < 0 and new < lo_b:
        new = min(lo_b, cur)
    return round(new, 4)


def next_thresholds(prop: Proposal, cur_low: float, cur_high: float, P: TuneParams) -> tuple[float, float]:
    hi = step_toward(cur_high, prop.t_high, P, P.t_high_bounds)
    lo = step_toward(cur_low, prop.t_low, P, P.t_low_bounds)
    lo = min(lo, round(hi - P.min_gap, 4))
    return lo, hi


# router threshold (same idea, labelled data from router_labels.json)
def optimize_router_threshold(scores: Sequence[float], labels: Sequence[int],
                              c_small: float, c_large: float, miss_penalty: float,
                              step: float = 0.01) -> dict:
    """
    labels: 1 = large model needed, 0 = small is fine. Routes large when score >= tau.
    cost(small) = c_small + miss_penalty if label == 1; cost(large) = c_large.
    """
    n = len(scores)
    if n == 0:
        return {"tau": None, "status": "no_data"}
    mean = sum(scores) / n
    std = math.sqrt(sum((s - mean) ** 2 for s in scores) / n)
    best_cost, best_taus = None, []
    for k in range(int(1 / step) + 2):
        tau = round(k * step, 4)
        cost = sum(c_large if s >= tau else c_small + (miss_penalty if y == 1 else 0.0)
                   for s, y in zip(scores, labels)) / n
        if best_cost is None or cost < best_cost - 1e-15:
            best_cost, best_taus = cost, [tau]
        elif abs(cost - best_cost) <= 1e-15:
            best_taus.append(tau)
    return {"tau": best_taus[len(best_taus) // 2], "mean_cost": best_cost, "score_std": round(std, 4),
            "status": "non_discriminating" if std < 0.05 else "ok", "n": n,
            "share_large_needed": round(sum(labels) / n, 3)}
