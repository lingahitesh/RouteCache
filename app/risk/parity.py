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

# Spelled-out numbers count as the same number as their digits ("five" == "5"). "one" is left out on purpose: it is
# mostly a pronoun ("which one"), not a quantity. Compounds ("twenty five") stay unequal to "25", which blocks and is safe.
_NUMBER_WORDS = {"zero": "0", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8",
                 "nine": "9", "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14",
                 "fifteen": "15", "sixteen": "16", "seventeen": "17", "eighteen": "18", "nineteen": "19", "twenty": "20",
                 "thirty": "30", "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70", "eighty": "80",
                 "ninety": "90", "hundred": "100", "thousand": "1000", "million": "1000000"}
_NUMBER_WORD = re.compile(r"\b(" + "|".join(_NUMBER_WORDS) + r")\b", re.IGNORECASE)

# "latest", "most recent", "newest" and "last" (as in "my last commit") ask for the same thing.
_RECENCY = {"latest", "recent", "newest", "last"}
_RECENCY_IN_PATTERN = {"latest", "recent"}

# Short forms and full names of the same thing. Extend from your logs.
_ALIASES = {"js": "javascript", "ts": "typescript", "py": "python", "k8s": "kubernetes", "postgres": "postgresql",
            "pg": "postgresql", "ml": "machinelearning", "ai": "artificialintelligence", "os": "operatingsystem"}


def _tokens(text: str) -> list[str]:
    """Words with a trailing possessive removed, so "France's" and "France" are the same word."""
    return [re.sub(r"(?:'s|')$", "", t) for t in _WORD.findall(text)]


def normalize_query(text: str) -> str:
    """Trim and collapse whitespace so "delhi?\\n" and "delhi? " are the same query everywhere (embedding, logs, cache)."""
    return " ".join((text or "").split())


def _values(pattern: re.Pattern, text: str) -> list[str]:
    out = [m.group().strip().lower().replace(",", "") for m in pattern.finditer(text)]
    return ["not" if v in _NEGATIONS else v for v in out]


_K_SUFFIX = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s?k\b", re.IGNORECASE)
_ON_THE_HOUR = re.compile(r"\b(\d{1,2}):00\b")
_PRONOUN_FORMS = {"i", "i'm", "i've", "i'd", "i'll"}


def _normalise_amounts(text: str) -> str:
    """"$300k" -> "$300000" and "9:00" -> "9", so the same amount written two ways is one value."""
    text = _K_SUFFIX.sub(lambda m: str(int(round(float(m.group(1)) * 1000))), text)
    return _ON_THE_HOUR.sub(lambda m: m.group(1), text)


def _number_values(text: str) -> list[str]:
    """Digits and ordinals as written, plus spelled-out numbers as digits, in the order they appear."""
    text = _normalise_amounts(text)
    found = [(m.start(), m.group().strip().lower().replace(",", "")) for m in NUMBER_PATTERN.finditer(text)]
    found += [(m.start(), _NUMBER_WORDS[m.group().lower()]) for m in _NUMBER_WORD.finditer(text)]
    return [v for _, v in sorted(found)]


def _temporal_values(text: str) -> list[str]:
    """Dates and time words; the "latest / recent / last" family collapses to one marker so synonyms do not conflict."""
    values = [v for v in _values(TEMPORAL_PATTERN, _normalise_amounts(text)) if v not in _RECENCY_IN_PATTERN]
    if _words(text) & _RECENCY:
        values.append("recency")
    return values


def _canonical(word: str) -> str:
    return _ALIASES.get(word, word)


def _words(text: str) -> set[str]:
    return {_canonical(w.lower()) for w in _tokens(text)}


def _singular(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def _proper_nouns(text: str) -> set[str]:
    """Capitalised words that are not the first word of the query (a rough, regex-only named-thing detector)."""
    tokens = [t for t in _tokens(text) if t.lower() not in _PRONOUN_FORMS]   # "I'm" is a pronoun, not a named thing
    names = {t.lower() for t in tokens[1:] if t[0].isupper() and not t.isupper()} | {t.lower() for t in tokens[1:] if len(t) > 1 and t.isupper()}
    return {_canonical(n) for n in names}


def candidate_conflict(new_query: str, cached_query: str) -> str | None:
    """Return a reason ("number_mismatch", ...) when the two queries cannot share an answer, else None."""
    if _number_values(new_query) != _number_values(cached_query):
        return "number_mismatch"
    if _temporal_values(new_query) != _temporal_values(cached_query):
        return "temporal_mismatch"
    if _values(NEGATION_PATTERN, new_query) != _values(NEGATION_PATTERN, cached_query):
        return "negation_mismatch"
    new_w, old_w = _words(new_query), _words(cached_query)
    for a, b in ANTONYMS:
        if (a in new_w and b in old_w and a not in old_w and b not in new_w) or \
           (b in new_w and a in old_w and b not in old_w and a not in new_w):
            return "antonym_mismatch"
    # A named thing in one query that the other does not mention at all ("France" vs "Germany").
    new_forms, old_forms = {_singular(w) for w in new_w}, {_singular(w) for w in old_w}
    if {n for n in _proper_nouns(cached_query) if _singular(n) not in new_forms} or \
       {n for n in _proper_nouns(new_query) if _singular(n) not in old_forms}:
        return "entity_mismatch"
    return None
