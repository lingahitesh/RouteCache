"""Where do the errors come from? Two plain reports over labelled pairs."""
from __future__ import annotations

import collections
from typing import Callable, Sequence

from app.risk.parity import candidate_conflict


def guard_report(pairs: Sequence[dict], examples: int = 4) -> dict:
    """What the parity guard does to the pairs: false blocks (equivalent pairs it stops) by reason, and different pairs it misses."""
    false_blocks, missed = collections.defaultdict(list), []
    stopped_diff = n_eq = n_diff = 0
    for p in pairs:
        reason = candidate_conflict(p["query_a"], p["query_b"])
        if p["label"] == "equivalent":
            n_eq += 1
            if reason:
                false_blocks[reason].append(p)
        else:
            n_diff += 1
            stopped_diff += bool(reason)
            if not reason:
                missed.append(p)
    return {"equivalent": n_eq, "different": n_diff, "false_blocks": dict(false_blocks), "stopped_different": stopped_diff,
            "missed": missed, "examples": examples}


def wrong_served(pairs: Sequence[dict], scorer: Callable[[str, str], float], threshold: float) -> list[dict]:
    """Different pairs that pass the guard AND score at or above the threshold: the wrong hits the verifier lets through, worst first."""
    out = []
    for p in pairs:
        if p["label"] == "equivalent" or candidate_conflict(p["query_a"], p["query_b"]):
            continue
        s = scorer(p["query_a"], p["query_b"])
        if s is not None and s >= threshold:
            out.append({**p, "score": s})
    return sorted(out, key=lambda r: -r["score"])


def format_guard_report(rep: dict) -> str:
    n_fb = sum(len(v) for v in rep["false_blocks"].values())
    lines = [f"Guard: stops {rep['stopped_different']}/{rep['different']} different pairs; wrongly stops {n_fb}/{rep['equivalent']} equivalent pairs "
             f"({n_fb / max(rep['equivalent'], 1):.0%}).", "", "Wrongly stopped equivalent pairs, by reason:"]
    for reason, items in sorted(rep["false_blocks"].items(), key=lambda kv: -len(kv[1])):
        lines.append(f"  {reason}: {len(items)}")
        for p in items[: rep["examples"]]:
            lines.append(f"      {p['query_a'][:70]}  ||  {p['query_b'][:70]}")
    return "\n".join(lines)


def format_wrong_served(rows: Sequence[dict], limit: int = 40) -> str:
    by_cat = collections.Counter(r.get("category", "") for r in rows)
    lines = [f"{len(rows)} different pairs get through the guard and score at or above the threshold.", "By group: " +
             ", ".join(f"{c or '?'} {n}" for c, n in by_cat.most_common(12)), ""]
    for r in rows[:limit]:
        lines.append(f"  {r['score']:.3f}  {r['query_a'][:68]}  ||  {r['query_b'][:68]}")
    return "\n".join(lines)
