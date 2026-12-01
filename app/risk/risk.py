"""
Risk feature extraction and adaptive threshold resolution.

Extracts seven risk features from each query (FR-2.10):
  1. numbers: digits, quantities, specific values
  2. negation: "not", "n't", "never", "without", etc.
  3. entities: named entities (people, places, orgs, products)
  4. code: code fences, syntax tokens, indentation
  5. math: mathematical expressions, "solve", "calculate"
  6. temporal: dates, times, "today", "currently", "last year"
  7. comparison: order-sensitive or comparative queries

These are query properties where a near-miss is most likely to produce a
wrong cached answer. For example, "How do I reverse a list?" and "How can I
reverse a Python list?" are safe to conflate, whereas "Order 123" and
"order 124" are not.

Implementation: regex first (fast and predictable). A spaCy-enhanced path for
entity NER and dependency-parse negation can be added after the regex baseline.

Traceability: FR-2.10 (C2), Detailed Design Doc Section 4.1
Build Plan: Step 9
"""

import re
import time
from dataclasses import dataclass, field

from config.config import load_config


# Regex patterns

NUMBER_PATTERN = re.compile(
    r"\b\d+(?:\.\d+)+\b"  # version numbers: "1.2.3", "10.5.1"
    r"|\b\d[\d,.]*\b"  # "123", "3.14", "1,000"
    r"|\b\d+(?:st|nd|rd|th)\b"  # "1st", "2nd", "3rd"
    r"|\b(?:first|second|third|fourth|fifth)\b",  # ordinal words
    re.IGNORECASE,
)

NEGATION_PATTERN = re.compile(
    r"\b(?:not|no|never|neither|nor|none|nobody|nothing|nowhere|"
    r"hardly|barely|scarcely|seldom|without|cannot|can't|won't|"
    r"wouldn't|shouldn't|couldn't|isn't|aren't|wasn't|weren't|"
    r"don't|doesn't|didn't|hasn't|haven't|hadn't)\b",
    re.IGNORECASE,
)

CODE_FENCE_PATTERN = re.compile(r"```[\s\S]*?```|`[^`]+`")
CODE_TOKEN_PATTERN = re.compile(
    r"(?:def |class |import |from |return |if |elif |else:|"
    r"for |while |try:|except |raise |yield |async |await )"
    r"|[a-zA-Z_]\w*\(.*?\)"
    r"|==|!=|>=|<=|=>|->|\+=|-="
    r"|\b(?:null|None|True|False|undefined|NaN)\b"
    r"|(?:^|\n)\s{4,}\S",
    re.MULTILINE,
)

MATH_PATTERN = re.compile(
    r"\d+\s*[+\-*/^%]\s*\d+"
    r"|\b(?:solve|calculate|compute|evaluate|simplify|derive|integrate|"
    r"differentiate|sum|product|factorial|logarithm|sqrt|root|"
    r"equation|formula|theorem|proof)\b"
    r"|[=<>]{1,2}"
    r"|\b(?:x|y|z)\s*=",
    re.IGNORECASE,
)

TEMPORAL_PATTERN = re.compile(
    r"\b(?:today|tomorrow|yesterday|currently|now|recent|latest|"
    r"this\s+(?:year|month|week|morning)|"
    r"last\s+(?:year|month|week|night)|"
    r"next\s+(?:year|month|week)|"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{4}|"
    r"(?:19|20)\d{2}|"
    r"\d{1,2}/\d{1,2}/\d{2,4}|"
    r"\d{1,2}:\d{2})\b",
    re.IGNORECASE,
)

ENTITY_PATTERN = re.compile(
    r"\b(?:order|product|item|ticket|case|invoice|account|"
    r"id|ID|#)\s*(?:#?\d+|[A-Z]{2,}-\d+)"
    r"|\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b"
)

COMPARISON_PATTERN = re.compile(
    r"\bvs\.?\b|\bversus\b|"
    r"\b(?:better|worse|faster|slower|cheaper|more|less)\s+than\b|"
    r"\b(?:compare|comparison|difference|versus)\b|"
    r"\bwhich\s+(?:is|should)\b",
    re.IGNORECASE,
)


@dataclass
class RiskFeatures:
    """Risk features extracted from a single query."""

    has_number: bool = False
    has_negation: bool = False
    has_entity: bool = False
    has_code: bool = False
    has_math: bool = False
    has_temporal: bool = False
    has_comparison: bool = False
    raw_signals: dict[str, list[str]] = field(default_factory=dict)
    latency_ms: float = 0.0

    @property
    def active_flags(self) -> list[str]:
        """List the active risk feature names."""
        flags = []
        if self.has_number:
            flags.append("numbers")
        if self.has_negation:
            flags.append("negation")
        if self.has_entity:
            flags.append("entities")
        if self.has_code:
            flags.append("code")
        if self.has_math:
            flags.append("math")
        if self.has_temporal:
            flags.append("temporal")
        if self.has_comparison:
            flags.append("comparison")
        return flags

    @property
    def count(self) -> int:
        """Return the number of active risk features."""
        return len(self.active_flags)

    def to_dict(self) -> dict:
        """Return JSON-serializable feature values for logs."""
        return {
            "has_number": self.has_number,
            "has_negation": self.has_negation,
            "has_entity": self.has_entity,
            "has_code": self.has_code,
            "has_math": self.has_math,
            "has_temporal": self.has_temporal,
            "has_comparison": self.has_comparison,
            "active_flags": self.active_flags,
        }


def _find_all(pattern: re.Pattern, text: str) -> list[str]:
    """Return all matched spans as strings."""
    return [match.group() for match in pattern.finditer(text)]


def extract(query: str, active_features: list[str] | None = None) -> RiskFeatures:
    """Extract configured regex-based risk features from a query."""
    if active_features is None:
        active_features = load_config().risk.features

    start = time.time()
    raw: dict[str, list[str]] = {}
    features = RiskFeatures()

    if "numbers" in active_features:
        raw["numbers"] = _find_all(NUMBER_PATTERN, query)
        features.has_number = bool(raw["numbers"])

    if "negation" in active_features:
        raw["negation"] = _find_all(NEGATION_PATTERN, query)
        features.has_negation = bool(raw["negation"])

    if "entities" in active_features:
        raw["entities"] = _find_all(ENTITY_PATTERN, query)
        features.has_entity = bool(raw["entities"])

    if "code" in active_features:
        raw["code"] = _find_all(CODE_FENCE_PATTERN, query) + _find_all(
            CODE_TOKEN_PATTERN, query
        )
        features.has_code = bool(raw["code"])

    if "math" in active_features:
        raw["math"] = _find_all(MATH_PATTERN, query)
        features.has_math = bool(raw["math"])

    if "temporal" in active_features:
        raw["temporal"] = _find_all(TEMPORAL_PATTERN, query)
        features.has_temporal = bool(raw["temporal"])

    if "comparison" in active_features:
        raw["comparison"] = _find_all(COMPARISON_PATTERN, query)
        features.has_comparison = bool(raw["comparison"])

    features.raw_signals = raw
    features.latency_ms = (time.time() - start) * 1000
    return features


def compute_risk_score(features: RiskFeatures) -> float:
    """Aggregate active features into a score between 0 and 1."""
    return features.count / 7.0


def resolve_thresholds(
    features: RiskFeatures,
    risk_score: float,
    base_t_low: float,
    base_t_high: float,
    policy: str,
    adaptive_slope: float = 0.05,
) -> tuple[float, float]:
    """Return the fixed or risk-adapted cache thresholds for a query."""
    if policy == "fixed":
        return base_t_low, base_t_high

    offset = risk_score * adaptive_slope
    t_low = min(base_t_low + offset, 1.0)
    t_high = min(base_t_high + offset, 1.0)

    if t_high <= t_low:
        t_high = min(t_low + 0.01, 1.0)

    return t_low, t_high
