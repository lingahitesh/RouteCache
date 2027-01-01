"""Measure reuse decisions for isolated pairs and summarize recorded outcomes."""

import uuid
from collections import defaultdict
from pathlib import Path

import httpx

from eval.io import read_records, write_json


def _expected_hit(pair):
    label = pair.get("label")
    if label not in ("equivalent", "non_equivalent", "different"):
        raise ValueError(f"Unknown stress-pair label {label!r}")
    return label == "equivalent"


def _summary(results):
    stats = defaultdict(lambda: {"total": 0, "correct": 0, "wrong": 0})
    for row in results:
        hit = row["served_from_cache"]
        if type(hit) is not bool:
            raise ValueError("served_from_cache must be a boolean")
        correct = hit == _expected_hit(row)
        if row.get("correct", correct) is not correct:
            raise ValueError("Saved correctness conflicts with the label and cache outcome")
        category = stats[row["category"]]
        category["total"] += 1
        category["correct" if correct else "wrong"] += 1

    for name, counts in stats.items():
        print(f"{name}: {counts['correct']}/{counts['total']} correct, {counts['wrong']} wrong")
    total = sum(counts["correct"] for counts in stats.values())
    print(f"Overall: {total}/{len(results)} correct ({total / len(results):.1%})")
    return dict(stats)


def run_adversarial_evaluation(
    pairs_path: str = "eval/stress_sets/adversarial_pairs.json",
    proxy_url: str = "http://localhost:8000",
    output_path: str = "eval/stress_sets/adversarial_results.json",
) -> dict:
    """Prime with query_a and probe with query_b in a fresh context for each stress pair."""
    output = Path(output_path)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new result file. Already exists: {output}")
    pairs = read_records(pairs_path)
    # Validate the entire set before making any potentially billed requests.
    for pair in pairs:
        _expected_hit(pair)
        for field in ("query_a", "query_b", "category"):
            if not isinstance(pair.get(field), str) or not pair[field].strip():
                raise ValueError(f"Stress pairs require a nonempty {field}")
    output.parent.mkdir(parents=True, exist_ok=True)
    results = []
    with httpx.Client(base_url=proxy_url, timeout=60.0) as client:
        for pair in pairs:
            context = {"role": "system", "content": f"routecache-eval-{uuid.uuid4()}"}
            for key in ("query_a", "query_b"):
                response = client.post("/v1/chat/completions", json={
                    "messages": [context, {"role": "user", "content": pair[key]}],
                })
                response.raise_for_status()
            meta = response.json()["x_routecache"]
            if meta["cache"] not in ("hit", "verified_hit", "miss"):
                raise ValueError(f"Unexpected cache outcome {meta['cache']!r}")
            hit = meta["cache"] in ("hit", "verified_hit")
            results.append({
                **{k: pair[k] for k in ("id", "group", "group_id", "family", "query_a", "query_b",
                                        "category", "label") if k in pair},
                "served_from_cache": hit,
                "correct": hit == _expected_hit(pair),
                "similarity": meta.get("similarity"),
                "zone": meta.get("zone"),
                "risk_flags": meta.get("risk_flags", []),
                "verifier_verdict": (meta.get("verifier") or {}).get("verdict"),
            })
    # Exclusive creation also handles a concurrent writer after the preflight check.
    write_json(output, results)
    return _summary(results)


def analyze_by_category(results_path: str = "eval/stress_sets/adversarial_results.json") -> dict:
    """Validate the recorded decisions before reporting category totals."""
    return _summary(read_records(results_path))
