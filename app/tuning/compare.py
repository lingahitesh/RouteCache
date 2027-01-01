"""
Compare several verifiers on the same labelled pairs.

For each verifier we report, on the pairs the parity guard lets through (the only ones a verifier ever sees live):
  auroc      how well the score separates equivalent from different pairs (0.5 = blind, 1.0 = perfect)
  operating  the lowest pass-threshold whose wrong-rate upper bound stays under the ceiling, and the hit rate it keeps
  latency    p50 / p95 milliseconds per check
The ranking is by certified hit rate, then AUROC. A verifier with no certifiable threshold ranks last: it cannot be used safely.
"""
from __future__ import annotations

import math
import time
from typing import Callable, Sequence

from app.pair_schema import canonical_label, check_development_rows
from app.risk.parity import candidate_conflict
from app.tuning.calibrate import PairFeatures, verifier_auroc, verifier_operating_point


def percentile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    k = max(0, min(len(s) - 1, math.ceil(q * len(s)) - 1))
    return s[k]


def parse_spec(spec: str) -> tuple[str, str | None]:
    """'nli:cross-encoder/nli-MiniLM2-L6-H768' -> ('nli', model); 'nli' -> ('nli', None) (default model)."""
    kind, _, model = spec.partition(":")
    kind = kind.strip().lower()
    if kind not in ("cross_encoder", "nli"):
        raise ValueError(f"unknown verifier kind {kind!r} in {spec!r} (use cross_encoder:<model> or nli:<model>)")
    return kind, (model.strip() or None)


def score_pairs(pairs: Sequence[dict], scorer: Callable[[str, str], float | None]) -> tuple[list[PairFeatures], list[float]]:
    """Score only guard-passing pairs, timing each call. Similarity is not needed here, so sim is left at 0."""
    check_development_rows(pairs)
    labels = [canonical_label(p.get("label")) for p in pairs]
    feats, latencies = [], []
    for p, label in zip(pairs, labels):
        conflict = candidate_conflict(p["query_a"], p["query_b"])
        score = None
        if not conflict:
            t0 = time.perf_counter()
            score = scorer(p["query_a"], p["query_b"])
            latencies.append((time.perf_counter() - t0) * 1000)
        feats.append(PairFeatures(p["query_a"], p["query_b"], int(label == "equivalent"), 0.0, conflict, score, p.get("category", "")))
    return feats, latencies


def compare(pairs: Sequence[dict], scorers: dict[str, Callable[[str, str], float | None]], ceiling: float = 0.02, min_served: int = 20) -> list[dict]:
    rows = []
    for name, scorer in scorers.items():
        feats, lat = score_pairs(pairs, scorer)
        op = verifier_operating_point(feats, ceiling, min_served)
        rows.append({"name": name, "n_scored": sum(f.verifier_score is not None for f in feats),
                     "auroc": verifier_auroc(feats), "operating_point": op,
                     "p50_ms": percentile(lat, 0.5), "p95_ms": percentile(lat, 0.95)})
    rows.sort(key=lambda r: (r["operating_point"] is None, -(r["operating_point"]["hit_rate"] if r["operating_point"] else 0), -(r["auroc"] or 0)))
    return rows


def format_comparison(rows: Sequence[dict], ceiling: float) -> str:
    lines = [f"Verifier comparison (wrong-answer ceiling {ceiling:.1%}, guard-passing pairs only)", ""]
    lines.append(f"{'verifier':<58}{'AUROC':>7}{'threshold':>11}{'hit rate':>10}{'p50 ms':>8}{'p95 ms':>8}")
    for r in rows:
        op = r["operating_point"]
        f = lambda v, fmt: "—" if v is None else format(v, fmt)           # noqa: E731
        lines.append(f"{r['name']:<58}{f(r['auroc'], '.3f'):>7}{(f(op['pass_threshold'], '.3f') if op else 'none'):>11}"
                     f"{(f(op['hit_rate'], '.1%') if op else '—'):>10}{f(r['p50_ms'], '.0f'):>8}{f(r['p95_ms'], '.0f'):>8}")
    best = rows[0] if rows and rows[0]["operating_point"] else None
    lines.append("")
    lines.append(f"Best certifiable: {best['name']} at pass_threshold {best['operating_point']['pass_threshold']}" if best else
                 "No verifier could be certified under the ceiling: collect more labelled pairs; similarity alone does not justify reuse.")
    lines.append("'none' = no threshold keeps the wrong-rate upper bound under the ceiling with the data given; it is not proof the verifier is bad, but it cannot be trusted yet.")
    return "\n".join(lines)
