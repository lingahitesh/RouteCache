"""Startup self-check for the router, so a broken one is announced instead of silently sending everything to the large model."""
from __future__ import annotations

import logging
import statistics

from app.router.features import extract_router_features

logger = logging.getLogger(__name__)

# Easy to hard. A working router gives clearly different scores to the two ends.
PROBE_QUERIES = (
    "hi", "What is 2+2?", "What is the capital of France?", "How do I reverse a list in Python?",
    "Explain the difference between TCP and UDP.", "Explain the transformer architecture in detail.",
    "Design a distributed caching system with consistency guarantees.", "Implement a lock-free concurrent hash table in C++.",
)
MIN_STD = 0.05   # below this the router is not telling queries apart


def router_problem(router, model_path: str = "") -> str | None:
    """Return a one-line problem description, or None if the router is loaded and discriminates between queries."""
    if router is None:
        return "no router configured"
    if not getattr(router, "_is_trained", False):
        return (f"router model not loaded ({model_path or getattr(router, 'model_path', '?')} is missing or unreadable): "
                "every cache miss goes to the large model")
    try:
        scores = [router.predict(extract_router_features(q)) for q in PROBE_QUERIES]
    except Exception as exc:  # a loaded-but-broken model
        return f"router failed its self-check: {type(exc).__name__}: {exc}"
    spread = statistics.pstdev(scores)
    if spread < MIN_STD:
        return (f"router gives nearly the same score to every query (std {spread:.3f}, range "
                f"{min(scores):.2f}-{max(scores):.2f}); it cannot choose the small model. Retrain it with balanced labels")
    return None
