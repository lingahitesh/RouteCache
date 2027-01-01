"""
Dataclasses and context-key helpers for semantic cache entries.
"""

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from typing import Literal
from app.adapters.generation import openai_generation_settings


CACHE_CONTEXT_VERSION = "v3"  # Ordered message history and generation namespace.


def generation_namespace(models) -> str:
    """Invalidate semantic reuse when either serving model's effective request changes.

    Prices, credentials, judge models and router/tuner parameters do not affect
    generated content and are intentionally excluded. Both serving tiers share
    one namespace so fallback answers are covered too.
    """
    identity = {
        tier: {
            "provider": "openai-compatible",
            "endpoint": models[tier].base_url.rstrip("/") + "/chat/completions",
            "settings": openai_generation_settings(models[tier]),
        }
        for tier in ("small", "large")
    }
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()


def system_prompt_from_messages(messages) -> str | None:
    """
    ALL system messages, in order, exactly as sent to the provider (objects with .role and .content).
    No system message -> None. Otherwise always a JSON list, even for one message, so no text a user writes
    can ever look like a different set of messages. context_hash separately versions
    the key so entries made under older normalization rules cannot be reused.
    """
    parts = [m.content for m in messages if m.role == "system"]
    if not parts:
        return None
    return json.dumps(parts, ensure_ascii=False, separators=(",", ":"))


def context_hash(context: "RequestContext") -> str:
    """Return the canonical cache-context hash used for storage and lookup."""
    system_prompt = (context.system_prompt or "").strip()     # case is meaningful ("Reply exactly ABC" != "Reply exactly abc")
    content = json.dumps({
        "version": CACHE_CONTEXT_VERSION,
        "system_prompt": system_prompt,
        "messages": context.conversation_history or [],
        "temperature": context.temperature,
        "generation": getattr(context, "generation_namespace", None),
    }, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]


@dataclass
class Provenance:
    """
    Origin of a cached answer (FR-2.11).

    Passed into DecisionPolicy.decide() — the decision engine needs
    to know WHERE an answer came from (small model? large model?)
    but should never see the answer text itself.
    """
    source_model: Literal["small", "large"]
    route_decision: Literal["small", "large", "cache"]
    from_cache: bool
    created_at: datetime
    source_verified: bool = False


@dataclass
class CacheCandidate:
    """
    A potential cache hit returned by CacheManager.lookup().

    This is what the decision engine evaluates. It includes the
    similarity score, the cached answer, and the provenance —
    everything needed to decide SERVE / VERIFY / MISS.
    """
    entry_id: int
    query: str                     # the ORIGINAL query that was cached
    answer: str                    # the cached answer
    similarity: float              # cosine similarity to the new query
    provenance: Provenance
    system_context_hash: str | None = None
    temperature: float | None = None
    generation_tokens_in: int | None = None
    generation_tokens_out: int | None = None
    source_rejected: bool = False


@dataclass
class RequestContext:
    """
    Context that affects cache key matching (FR-2.4).

    conversation_history contains every preceding message, including system
    messages in their original positions. Generation identity is supplied by
    the API so changes to either serving model invalidate semantic reuse.
    """
    system_prompt: str | None = None
    conversation_history: list[dict] | None = None
    temperature: float = 0.0
    model_override: str | None = None
    bypass_cache: bool = False
    generation_namespace: str | None = None
