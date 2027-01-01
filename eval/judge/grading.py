"""Grade recorded answers without changing queries, references or measurements."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
from collections import Counter

from eval.finalization import percentile

HITS = {"hit", "verified_hit"}
CACHE_STATES = HITS | {"miss", "unavailable", "disabled"}


def _number(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite nonnegative number")


def validate_rows(rows: list[dict]) -> None:
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected nonempty live result rows")
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each result must be an object")
        for field in ("id", "mode", "query", "reference"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"Missing nonempty result field: {field}")
        key = (row["mode"], row["id"])
        if key in seen:
            raise ValueError(f"Duplicate result identity: {key}")
        seen.add(key)
        if "group" in row and (not isinstance(row["group"], str) or not row["group"].strip()):
            raise ValueError("group must be a nonempty string when supplied")
        grade = row.get("correct")
        if grade is not None and type(grade) is not bool:
            raise ValueError("correct must be true, false or null; numeric grades are invalid")
        _number(row.get("client_ms"), "client_ms")
        if row.get("error"):
            if grade is not None:
                raise ValueError("Failed requests cannot receive an answer grade")
            continue
        if not isinstance(row.get("answer"), str) or not row["answer"].strip():
            raise ValueError("Completed results need a nonempty answer")
        meta = row.get("metadata")
        if not isinstance(meta, dict) or not isinstance(meta.get("cache"), str) or meta["cache"] not in CACHE_STATES:
            raise ValueError("Completed results need valid cache metadata")
        _number(meta.get("cost_usd"), "cost_usd")


def _review_item(row):
    identity = {field: row[field] for field in ("mode", "id", "query", "reference", "answer")}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return {"review_id": key, "query": row["query"], "reference": row["reference"],
            "answer": row["answer"], "correct": None, "notes": ""}


def prepare_review(rows: list[dict], *, seed: int = 42) -> list[dict]:
    """Shuffle answers and omit model, mode and cache metadata from the review sheet."""
    validate_rows(rows)
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    review = [_review_item(row) for row in rows if not row.get("error")]
    if not review:
        raise ValueError("No completed answers to review")
    random.Random(seed).shuffle(review)
    return review


def apply_review(rows: list[dict], review: list[dict], *, require_complete: bool = False) -> list[dict]:
    """Return a copy with only correctness labels changed; reject missing or altered items."""
    validate_rows(rows)
    if not isinstance(review, list):
        raise ValueError("Expected a list of review items")
    expected = {_review_item(row)["review_id"]: _review_item(row) for row in rows if not row.get("error")}
    grades = {}
    for item in review:
        if not isinstance(item, dict):
            raise ValueError("Invalid review item")
        key = item.get("review_id")
        if not isinstance(key, str) or key not in expected or key in grades:
            raise ValueError("Unknown or duplicate review identity")
        original = expected[key]
        if set(item) != set(original) or any(item[field] != original[field] for field in ("query", "reference", "answer")):
            raise ValueError("Review may change only correct and notes")
        if not isinstance(item["notes"], str):
            raise ValueError("Review notes must be text")
        grade = item["correct"]
        if grade is not None and type(grade) is not bool:
            raise ValueError("correct must be true, false or null")
        if require_complete and grade is None:
            raise ValueError("Review is incomplete")
        grades[key] = grade
    if set(grades) != set(expected):
        raise ValueError("Review must retain every completed answer, including unresolved ones")
    result = copy.deepcopy(rows)
    for row in result:
        if not row.get("error"):
            row["correct"] = grades[_review_item(row)["review_id"]]
    return result


def summarize_answers(rows: list[dict]) -> dict:
    """Keep failed and ungraded counts visible; never treat absent grades as passes."""
    validate_rows(rows)
    summaries = {}
    for mode in sorted({row["mode"] for row in rows}):
        attempted = [row for row in rows if row["mode"] == mode]
        good = [row for row in attempted if not row.get("error")]
        graded = [row for row in good if type(row.get("correct")) is bool]
        hits = [row for row in good if row["metadata"]["cache"] in HITS]
        graded_hits = [row for row in hits if type(row.get("correct")) is bool]
        wrong = sum(not row["correct"] for row in graded_hits)
        complete_hits = len(hits) == len(graded_hits)
        complete_answers = bool(good) and len(good) == len(graded)
        summaries[mode] = {
            "attempted": len(attempted), "completed": len(good), "errors": len(attempted) - len(good),
            "quality_graded": len(graded), "quality_ungraded": len(good) - len(graded),
            "quality_accuracy": sum(row["correct"] for row in graded) / len(graded) if graded else None,
            "quality_status": "complete" if complete_answers else "human_review_required",
            "cache_hits": len(hits), "cache_hits_graded": len(graded_hits),
            "wrong_answer_hits_observed": wrong,
            "wrong_answer_rate_per_graded_hit": wrong / len(graded_hits) if graded_hits else None,
            "wrong_answer_rate_per_hit": wrong / len(hits) if hits and complete_hits else None,
            "wrong_answer_rate_per_request": wrong / len(attempted) if complete_hits else None,
            "reported_cost_usd": sum(row["metadata"]["cost_usd"] for row in good),
            "client_p50_ms": percentile([row["client_ms"] for row in good], .5),
            "client_p95_ms": percentile([row["client_ms"] for row in good], .95),
            "routes": dict(Counter(row["metadata"].get("route", "unknown") for row in good)),
        }
    return {"scope": "Recorded answers with human grades; costs use configured rates and successful responses.",
            "wrong_hit_definition": "Cached answer judged incorrect or insufficient for the incoming request.",
            "request_denominator": "All attempted requests within the mode, including failures.",
            "modes": summaries}
