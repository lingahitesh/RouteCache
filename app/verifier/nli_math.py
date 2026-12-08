"""Pure helpers for the NLI verifier (numpy only, so they import and test without any model package)."""
from __future__ import annotations

import math
from typing import Mapping, Sequence

DEFAULT_ENTAILMENT_INDEX = 1     # cross-encoder/nli-* models output [contradiction, entailment, neutral]


def entailment_index(id2label: Mapping | None, default: int = DEFAULT_ENTAILMENT_INDEX) -> int:
    """Position of the 'entailment' output, read from the model's own label map so a different label order cannot silently flip the meaning."""
    if id2label:
        for key, label in id2label.items():
            if "entail" in str(label).lower():
                return int(key)
    return default


def to_probabilities(row: Sequence[float]) -> list[float]:
    """Logits -> probabilities. Rows that already are probabilities (all in [0,1], summing to 1) are left alone."""
    values = [float(x) for x in row]
    if all(0.0 <= v <= 1.0 for v in values) and abs(sum(values) - 1.0) < 1e-3:
        return values
    top = max(values)
    exps = [math.exp(v - top) for v in values]
    total = sum(exps)
    return [e / total for e in exps]


def bidirectional_entailment(forward_row: Sequence[float], backward_row: Sequence[float], index: int) -> tuple[float, float]:
    """(P(new entails cached), P(cached entails new))."""
    return to_probabilities(forward_row)[index], to_probabilities(backward_row)[index]


def combined_score(forward: float, backward: float) -> float:
    """Both directions must hold, so the weaker one decides: 'what is a car' -> 'what is a vehicle' is fine one way only."""
    return min(forward, backward)
