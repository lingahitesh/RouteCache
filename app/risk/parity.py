"""
Query parity guard: cheap, deterministic checks that a cached candidate answers the SAME question.

Why this exists
---------------
Embedding similarity cannot tell "X is Y?" from "X is NOT Y?" (they score 0.9+). The risk flags are read from the NEW
query only, and the verifier's mismatch check used to run only inside the VERIFY zone, so a SERVE-zone candidate
(similarity >= t_high) was returned with no check at all. A cached "No, ..." answer was served to the opposite question.

`candidate_conflict(new, cached)` compares the two query TEXTS, in every zone, and returns a short reason when they
differ in something an embedding does not see (a number, a date, a negation, an opposite word, a named thing).
The verifier uses the same function, so there is one definition of "these cannot be the same question".

All checks are pure regex/set logic: microseconds, no model, no network. Unit-tested in tests/test_parity_guard.py.
"""
from __future__ import annotations

import re

from app.risk.risk import NEGATION_PATTERN, NUMBER_PATTERN, TEMPORAL_PATTERN

_NEGATIONS = {"not", "n't", "cannot", "can't", "won't", "don't", "doesn't", "didn't", "isn't", "aren't", "wasn't",
              "weren't", "hasn't", "haven't", "hadn't", "wouldn't", "shouldn't", "couldn't"}

# One word of each pair in one query and the other word in the other query = a different question.
# Deliberately short and unambiguous; extend it from your own logs (see the tuning guide).
ANTONYMS = (
    ("before", "after"), ("enable", "disable"), ("increase", "decrease"), ("add", "remove"), ("buy", "sell"),
    ("start", "stop"), ("open", "close"), ("true", "false"), ("valid", "invalid"), ("ascending", "descending"),
    ("maximum", "minimum"), ("max", "min"), ("include", "exclude"), ("allow", "deny"), ("higher", "lower"),
    ("largest", "smallest"), ("biggest", "smallest"), ("first", "last"), ("left", "right"), ("north", "south"),
    ("east", "west"), ("up", "down"), ("encrypt", "decrypt"), ("compress", "decompress"), ("import", "export"),
    ("push", "pull"), ("win", "lose"), ("always", "never"), ("all", "none"), ("same", "different"),
    ("older", "newer"), ("faster", "slower"), ("cheaper", "costlier"), ("pros", "cons"), ("advantages", "disadvantages"),
)

_WORD = re.compile(r"[A-Za-z][A-Za-z']*")


def _tokens(text: str) -> list[str]:
    """Words with a trailing possessive removed, so "France's" and "France" are the same word."""
    return [re.sub(r"(?:'s|')$", "", t) for t in _WORD.findall(text)]


def normalize_query(text: str) -> str:
    """Trim and collapse whitespace so "delhi?\\n" and "delhi? " are the same query everywhere (embedding, logs, cache)."""
    return " ".join((text or "").split())


def _values(pattern: re.Pattern, text: str) -> list[str]:
    out = [m.group().strip().lower().replace(",", "") for m in pattern.finditer(text)]
    return ["not" if v in _NEGATIONS else v for v in out]


def _words(text: str) -> set[str]:
    return {w.lower() for w in _tokens(text)}


def _proper_nouns(text: str) -> set[str]:
    """Capitalised words that are not the first word of the query (a rough, regex-only named-thing detector)."""
    tokens = _tokens(text)
    return {t.lower() for t in tokens[1:] if t[0].isupper() and not t.isupper()} | {t.lower() for t in tokens[1:] if len(t) > 1 and t.isupper()}


def candidate_conflict(new_query: str, cached_query: str) -> str | None:
    """Return a reason ("number_mismatch", ...) when the two queries cannot share an answer, else None."""
    for reason, pattern in (("number_mismatch", NUMBER_PATTERN), ("temporal_mismatch", TEMPORAL_PATTERN),
                            ("negation_mismatch", NEGATION_PATTERN)):
        if _values(pattern, new_query) != _values(pattern, cached_query):
            return reason
    new_w, old_w = _words(new_query), _words(cached_query)
    for a, b in ANTONYMS:
        if (a in new_w and b in old_w and a not in old_w and b not in new_w) or \
           (b in new_w and a in old_w and b not in old_w and a not in new_w):
            return "antonym_mismatch"
    # A named thing in one query that the other does not mention at all ("France" vs "Germany").
    if (_proper_nouns(cached_query) - new_w) or (_proper_nouns(new_query) - old_w):
        return "entity_mismatch"
    return None
