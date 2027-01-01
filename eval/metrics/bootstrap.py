"""Paired percentile intervals with optional resampling of whole groups.

Each function returns (estimate, lower, upper). None means undefined or
unavailable. A grouped draw includes every row of each selected group, with
multiplicity, so the estimand remains weighted by requests.
"""

from typing import Callable

import numpy as np

Interval = tuple[float | None, float | None, float | None]


def _vector(values, name):
    array = np.asarray(values)
    if (array.ndim != 1 or array.size == 0 or array.dtype.kind not in "buif"
            or not np.isfinite(array).all()):
        raise ValueError(f"{name} must be a nonempty finite numeric vector")
    return array


def _blocks(groups, n):
    if groups is None:
        return None
    if isinstance(groups, (str, bytes)) or len(groups) != n:
        raise ValueError("Expected one group ID per observation")
    by_id = {}
    for index, key in enumerate(groups):
        if (isinstance(key, (bool, np.bool_)) or not isinstance(key, (str, int, np.integer))
                or not str(key).strip()):
            raise ValueError("Group IDs must be nonempty strings or integers")
        by_id.setdefault(key, []).append(index)
    return [np.array(indices) for indices in by_id.values()]


def _interval(n, statistic, n_bootstrap, confidence, seed, groups):
    if not isinstance(n_bootstrap, (int, np.integer)) or n_bootstrap < 1000:
        raise ValueError("Use at least 1000 bootstrap resamples")
    if not 0 < confidence < 1:
        raise ValueError("Confidence must be between zero and one")
    blocks = _blocks(groups, n)
    count = n if blocks is None else len(blocks)
    rng = np.random.RandomState(seed)

    def evaluate(indices):
        value = statistic(indices)
        if value is None:
            return None
        if not np.isfinite(value):
            raise ValueError("Nonfinite statistic")
        return float(value)

    point = evaluate(np.arange(n))
    if point is None or count < 2:
        return point, None, None
    draws = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        indices = rng.randint(0, count, size=count)
        if blocks is not None:
            indices = np.concatenate([blocks[j] for j in indices])
        value = evaluate(indices)
        if value is None:
            # Dropping undefined draws would condition the sample on positive cost.
            return point, None, None
        draws[i] = value
    tail = (1 - confidence) / 2
    lo, hi = np.quantile(draws, [tail, 1 - tail])
    return point, float(lo), float(hi)


def bootstrap_ci(data: np.ndarray, statistic: Callable = np.mean, n_bootstrap: int = 1000,
                 confidence: float = 0.95, seed: int = 42, *, groups=None) -> Interval:
    """Percentile interval for a scalar statistic of a numeric vector."""
    values = _vector(data, "data")
    return _interval(len(values), lambda idx: statistic(values[idx]), n_bootstrap, confidence, seed, groups)


def bootstrap_cost_saved(system_costs: np.ndarray, baseline_costs: np.ndarray,
                         n_bootstrap: int = 1000, seed: int = 42, *, groups=None) -> Interval:
    """Percentage savings from paired totals. A zero denominator is undefined."""
    system = _vector(system_costs, "system costs").astype(float)
    baseline = _vector(baseline_costs, "baseline costs").astype(float)
    if len(system) != len(baseline):
        raise ValueError("System and baseline costs must have equal length")
    if np.any(system < 0) or np.any(baseline < 0):
        raise ValueError("Costs must be nonnegative")

    def savings(idx):
        denominator = baseline[idx].sum()
        if denominator == 0:
            return None
        return 100 * (1 - system[idx].sum() / denominator)

    return _interval(len(system), savings, n_bootstrap, 0.95, seed, groups)


def bootstrap_wrong_hit_rate(is_wrong: np.ndarray, n_bootstrap: int = 1000,
                             seed: int = 42, *, groups=None) -> Interval:
    """Wrong-hit fraction with a 95% interval. Supply one flag per observation.

    At 0 or 100 percent, use two-sided exact binomial limits only for independent
    rows. Grouped data with no variation cannot support a bootstrap interval.
    """
    flags = _vector(is_wrong, "wrong-hit flags")
    if not np.isin(flags, [0, 1]).all():
        raise ValueError("Wrong-hit flags must be booleans or binary observations")
    rate, lo, hi = bootstrap_ci(flags, n_bootstrap=n_bootstrap, seed=seed, groups=groups)
    if groups is None and rate in (0, 1):
        bound = 0.025 ** (1 / len(flags))
        return (0.0, 0.0, 1 - bound) if rate == 0 else (1.0, bound, 1.0)
    if lo == hi:
        return rate, None, None
    return rate, lo, hi
