"""
Labelled query pairs for calibration and evaluation: loading public datasets and splitting them WITHOUT leakage.

Why the split is by connected text, not by row: in QQP the same question appears in many pairs. A row-level split puts
the same question in dev and test, so test scores look better than reality. Here any two pairs that share a text end up
in the same split (union-find over texts), so no text is ever in two splits.

Output format (everything else in app/tuning/calibrate.py consumes this):
    {"query_a": str, "query_b": str, "label": "equivalent" | "different", "category": str, "source": str}
"""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Iterable, Sequence


def read_table(path: str | Path) -> list[dict]:
    """.tsv / .csv / .json / .jsonl -> list of dict rows (header required for tsv/csv)."""
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix == ".json":
        data = json.loads(text)
        return data if isinstance(data, list) else data.get("data", [])
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    delimiter = "\t" if path.suffix in (".tsv", ".txt") else ","
    return list(csv.DictReader(text.splitlines(), delimiter=delimiter, quoting=csv.QUOTE_NONE if delimiter == "\t" else csv.QUOTE_MINIMAL))


def _first(row: dict, *names: str):
    for n in names:
        if n in row and row[n] not in (None, ""):
            return row[n]
    return None


def _label(value) -> str | None:
    v = str(value).strip().lower()
    if v in ("1", "1.0", "true", "duplicate", "equivalent", "paraphrase"):
        return "equivalent"
    if v in ("0", "0.0", "false", "not_duplicate", "different", "not_paraphrase"):
        return "different"
    return None


def _pair(a, b, label, source: str) -> dict | None:
    a, b, label = " ".join(str(a or "").split()), " ".join(str(b or "").split()), _label(label)
    if not a or not b or label is None or a.lower() == b.lower():
        return None
    return {"query_a": a, "query_b": b, "label": label, "category": source, "source": source}


def qqp_pairs(rows: Iterable[dict]) -> list[dict]:
    """Quora Question Pairs (GLUE tsv: question1, question2, is_duplicate / label)."""
    out = (_pair(_first(r, "question1", "q1"), _first(r, "question2", "q2"), _first(r, "is_duplicate", "label"), "qqp") for r in rows)
    return [p for p in out if p]


def paws_pairs(rows: Iterable[dict]) -> list[dict]:
    """PAWS (tsv: sentence1, sentence2, label). Word-swapped hard negatives: the best test of 'same words, different meaning'."""
    out = (_pair(_first(r, "sentence1", "s1"), _first(r, "sentence2", "s2"), _first(r, "label"), "paws") for r in rows)
    return [p for p in out if p]


def dedupe(pairs: Iterable[dict]) -> list[dict]:
    """Drop repeated unordered pairs; if the same pair is labelled both ways, drop it entirely (the label cannot be trusted)."""
    seen: dict[frozenset, str | None] = {}
    first: dict[frozenset, dict] = {}
    for p in pairs:
        key = frozenset((p["query_a"].lower(), p["query_b"].lower()))
        if key in seen:
            if seen[key] != p["label"]:
                seen[key] = None
            continue
        seen[key], first[key] = p["label"], p
    return [first[k] for k, label in seen.items() if label is not None]


def split_disjoint(pairs: Sequence[dict], fractions: dict[str, float], seed: int = 13) -> dict[str, list[dict]]:
    """
    Split into named parts (fractions sum to 1) so that no query text occurs in more than one part.
    Components of pairs sharing texts are kept together; they are shuffled with `seed` and dealt to the part furthest below its target.
    """
    if abs(sum(fractions.values()) - 1.0) > 1e-9:
        raise ValueError("fractions must sum to 1")
    parent: dict[str, str] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for p in pairs:
        parent[find(p["query_a"].lower())] = find(p["query_b"].lower())
    groups: dict[str, list[dict]] = {}
    for p in pairs:
        groups.setdefault(find(p["query_a"].lower()), []).append(p)
    components = list(groups.values())
    rng = random.Random(seed)
    rng.shuffle(components)
    parts = {name: [] for name in fractions}
    total = len(pairs)
    for comp in components:
        name = max(fractions, key=lambda n: fractions[n] * total - len(parts[n]))
        parts[name].extend(comp)
    return parts


def texts(pairs: Iterable[dict]) -> set[str]:
    return {t.lower() for p in pairs for t in (p["query_a"], p["query_b"])}


def assert_disjoint(parts: dict[str, list[dict]]) -> None:
    names = list(parts)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = texts(parts[a]) & texts(parts[b])
            if shared:
                raise AssertionError(f"{len(shared)} texts appear in both {a} and {b}, e.g. {sorted(shared)[0]!r}")


def balanced_sample(pairs: Sequence[dict], n: int, positive_fraction: float = 0.5, seed: int = 13) -> list[dict]:
    """Up to n pairs with roughly the requested share of equivalent pairs (fewer if one kind runs out)."""
    rng = random.Random(seed)
    pos = [p for p in pairs if p["label"] == "equivalent"]
    neg = [p for p in pairs if p["label"] == "different"]
    rng.shuffle(pos); rng.shuffle(neg)
    want_pos = min(len(pos), round(n * positive_fraction))
    want_neg = min(len(neg), n - want_pos)
    want_pos = min(len(pos), n - want_neg)
    out = pos[:want_pos] + neg[:want_neg]
    rng.shuffle(out)
    return out


def summarize(pairs: Sequence[dict]) -> dict:
    by_source: dict[str, dict] = {}
    for p in pairs:
        s = by_source.setdefault(p.get("source", "?"), {"equivalent": 0, "different": 0})
        s[p["label"]] += 1
    return {"total": len(pairs), "by_source": by_source}


# ── mining pairs from the request log ──────────────────────────────────────────────────────────────────────────────
def mine_from_db(db_path: str | Path, *, min_similarity: float = 0.0, limit: int | None = None) -> list[dict]:
    """
    Rebuild (new query, cached query) pairs from request_logs, for HUMAN labelling.

    The cached query comes from risk_features_json["matched_candidate"] (logged since Part 3) or, for older rows that were
    served from the cache, from cache_entries via served_entry_id. Older rows that were not served have no recoverable
    candidate and are skipped. Each pair carries the evidence the system had (similarity, zone, guard reason, verifier
    score, what it did) and "label": null, which you fill in; evidence is NOT a label (the system may have been wrong).
    """
    import sqlite3
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        rows = con.execute(
            "SELECT r.request_id, r.timestamp, r.query_text, r.cache_zone, r.similarity, r.risk_features_json, r.verifier_verdict, "
            "r.verifier_score, r.route, r.served_entry_id, e.query AS served_query "
            "FROM request_logs r LEFT JOIN cache_entries e ON e.id = r.served_entry_id "
            "WHERE r.similarity IS NOT NULL AND r.similarity >= ? ORDER BY r.rowid", (min_similarity,)).fetchall()
    finally:
        con.close()
    out, seen = [], set()
    for r in rows:
        try:
            feats = json.loads(r["risk_features_json"]) if r["risk_features_json"] else {}
        except (TypeError, ValueError):
            feats = {}
        cached = ((feats.get("matched_candidate") or {}).get("query")) or r["served_query"]
        new = " ".join((r["query_text"] or "").split())
        cached = " ".join((cached or "").split())
        if not new or not cached or new.lower() == cached.lower():
            continue
        key = frozenset((new.lower(), cached.lower()))
        if key in seen:
            continue
        seen.add(key)
        out.append({"query_a": cached, "query_b": new, "label": None, "category": "",
                    "evidence": {"request_id": r["request_id"], "similarity": round(r["similarity"], 4), "zone": r["cache_zone"],
                                 "guard": feats.get("candidate_conflict"), "verifier": r["verifier_verdict"],
                                 "verifier_score": r["verifier_score"], "route": r["route"]},
                    "source": "log"})
        if limit and len(out) >= limit:
            break
    return out


def finalize_labelled(pairs: Iterable[dict]) -> tuple[list[dict], dict]:
    """Keep only pairs a human labelled (equivalent / different); report how many are still unlabelled or invalid."""
    kept, unlabelled, invalid = [], 0, 0
    for p in pairs:
        v = p.get("label")
        if v in (None, ""):
            unlabelled += 1
        elif v in ("equivalent", "different"):
            kept.append({k: p[k] for k in ("query_a", "query_b", "label", "category", "source") if k in p})
        else:
            invalid += 1
    return kept, {"kept": len(kept), "unlabelled": unlabelled, "invalid": invalid}


# ── pairs from hand-written groups ─────────────────────────────────────────────────────────────────────────────────
def pairs_from_groups(groups: Iterable[dict]) -> list[dict]:
    """
    One group = one question asked several ways, plus near-miss questions that look similar but mean something else:

        {"topic": "reverse a list",
         "same": ["How do I reverse a list in Python?", "Python: reverse a list?", "What's the way to reverse a list in Python?"],
         "different": ["How do I sort a list in Python?", "How do I reverse a string in Python?"]}

    Every two "same" queries become an equivalent pair; every "same" x "different" combination becomes a different pair
    (and "different" queries are NOT paired with each other: they need not be the same as one another). 3 same + 2 different
    gives 3 + 6 = 9 pairs from 5 queries. Category is the group's topic (or "category" when given).
    """
    out = []
    for g in groups:
        same = [" ".join(str(q).split()) for q in g.get("same", []) if str(q).strip()]
        diff = [" ".join(str(q).split()) for q in g.get("different", []) if str(q).strip()]
        cat = g.get("category") or g.get("topic") or "group"
        for i, a in enumerate(same):
            for b in same[i + 1:]:
                out.append({"query_a": a, "query_b": b, "label": "equivalent", "category": cat, "source": "groups"})
            for b in diff:
                out.append({"query_a": a, "query_b": b, "label": "different", "category": cat, "source": "groups"})
    return dedupe([p for p in out if p["query_a"].lower() != p["query_b"].lower()])
