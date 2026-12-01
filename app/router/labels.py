"""Pure helpers for robust, order-invariant router label generation."""

import re


def parse_verdict(response: str) -> str | None:
    """Extract one unambiguous A/B/TIE verdict from judge output."""
    tokens = re.findall(r"\b(?:A|B|TIE)\b", response.upper())
    return tokens[0] if len(set(tokens)) == 1 else None


def resolve_label(first: str | None, second: str | None) -> int | None:
    """Map reversed-order verdicts to 0=small sufficient, 1=large needed."""
    if first is None or second is None:
        return None
    if first == "TIE" and second == "TIE":
        return 0
    if first == "A" and second == "B":
        return 0
    if first == "B" and second == "A":
        return 1
    return None
