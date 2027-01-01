"""Directed candidate pairs: query_a is incoming; query_b is cached."""
import json
from pathlib import Path

from app.risk.parity import normalize_query

PAIR_DIRECTION = "incoming_cached_v1"


def canonical_label(label):
    """Accept both negative spellings used by the evaluation tools."""
    if label in ("different", "non_equivalent"):
        return "different"
    if label == "equivalent":
        return "equivalent"
    raise ValueError(f"Unknown pair label {label!r}")


def check_development_path(path):
    """Keep generated results and frozen evaluation files out of model selection."""
    for candidate in (Path(path).absolute(), Path(path).resolve()):
        if "eval" in (part.casefold() for part in candidate.parts[:-1]):
            raise ValueError(f"Refusing held-out evaluation data: {path}")


def check_development_rows(rows):
    for i, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValueError(f"Expected a pair object at row {i}")
        if (row.get("source") == "synthetic_hinglish_templates"
                or row.get("generator_version") == "hinglish_v2"
                or row.get("review_status") == "human_review_pending"
                or row.get("dataset_split") in ("evaluation", "test", "held_out")):
            raise ValueError(f"Refusing held-out evaluation data at row {i}")


def development_pairs(path, *, allow_unlabelled=False):
    check_development_path(path)
    rows = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty array of development pairs")
    check_development_rows(rows)
    pairs = []
    for i, row in enumerate(rows, 1):
        if allow_unlabelled and row.get("label") in (None, "", "?"):
            continue
        label = canonical_label(row.get("label"))
        if any(not isinstance(row.get(k), str) or not row[k].strip() for k in ("query_a", "query_b")):
            if allow_unlabelled:
                continue
            raise ValueError(f"Missing query at row {i}")
        pairs.append({**row, "label": label})
    if not pairs:
        raise ValueError("No labelled development pairs found")
    return pairs


def pair_key(pair):
    """Case and literal/code whitespace are meaningful; direction is preserved."""
    return (normalize_query(pair["query_a"]), normalize_query(pair["query_b"]))


def migrate_log_pair(pair):
    """Upgrade the known legacy log-miner format, without modifying the input."""
    out = dict(pair)
    direction = out.get("pair_direction")
    if direction is not None and direction != PAIR_DIRECTION:
        raise ValueError(f"Unknown pair_direction: {direction}")
    if out.get("source") == "log" and direction is None:
        out["query_a"], out["query_b"] = out["query_b"], out["query_a"]
        out["pair_direction"] = PAIR_DIRECTION
    return out
