"""
Request and response models for the /v1/chat/completions endpoint.

These follow the OpenAI chat format (FR-1.1) with a custom x_routecache
extension block for RouteCache-specific metadata (FR-1.4, NFR-9).
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


# Request Models

class ChatMessage(BaseModel):
    """A single message in the conversation."""
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, max_length=20_000)


class ResponseMessage(BaseModel):
    """An assistant message in a RESPONSE. No length cap: the 20,000-character limit is for what clients send us, and a
    long answer the model already produced (and we may already have cached) must never turn into a validation error."""
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class RouteCacheRequestOptions(BaseModel):
    """Supported per-request controls. Other planned controls are rejected."""

    model_config = ConfigDict(extra="forbid")
    quality_target: None = None
    bypass_cache: bool = False
    force_model: Literal["small", "large"] | None = None
    risk_level: Literal["default"] = "default"


class ChatRequest(BaseModel):
    """
    OpenAI-compatible chat completion request.

    Example:
        {
            "model": "auto",
            "messages": [{"role": "user", "content": "How do I reverse a list?"}],
            "temperature": 0.0,
            "x_routecache": {"bypass_cache": false}
        }
    """
    model_config = ConfigDict(extra="forbid")
    model: Literal["auto"] = "auto"
    messages: list[ChatMessage] = Field(min_length=1, max_length=100)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    x_routecache: RouteCacheRequestOptions = Field(default_factory=RouteCacheRequestOptions)


# Response Models

class LatencyBreakdown(BaseModel):
    """
    Per-component latency in milliseconds.
    Fields are nullable because not every component runs on every request.
    """
    embed: float | None = None
    lookup: float | None = None
    risk: float | None = None
    verify: float | None = None
    route: float | None = None
    model: float | None = None
    total: float = 0.0


class VerifierInfo(BaseModel):
    """Verifier result metadata (populated only if verification ran)."""
    type: str | None = None                    # "cross_encoder", "nli" or "integer_addition"
    verdict: str | None = None                 # "SAFE" or "UNSAFE"
    score: float | None = None


class EntryProvenance(BaseModel):
    """Origin of the cache entry that was served (if any)."""
    tier: str | None = None                    # "small" or "large"
    created_at: str | None = None              # ISO-8601


class RouteCacheResponseMeta(BaseModel):
    """
    The x_routecache block in every response (NFR-9).

    This is the single most important observability surface in the system.
    Every field here ends up in the request log (FR-6.4) and is available
    for error analysis (SRS Section 8.5).
    """
    cache: str = "disabled"                    # "hit", "verified_hit", "miss", "unavailable", "disabled"
    zone: str | None = None                    # "SERVE", "VERIFY", "MISS", None
    similarity: float | None = None
    risk_flags: list[str] = []                 # names of risk features that fired
    candidate_conflict: str | None = None      # why a close cache candidate was NOT used (e.g. "negation_mismatch")
    source_check: str | None = None
    source_check_cost_usd: float = 0.0         # included in cost_usd
    candidate_query: str | None = None         # the cached question this request was compared with (whether or not it was served)
    thresholds: dict[str, float] | None = None # {"t_low": 0.82, "t_high": 0.93}
    verifier: VerifierInfo = VerifierInfo()
    entry_provenance: EntryProvenance | None = None
    decision: str | None = None                # "serve", "serve_after_verify", "route_small", "route_large"
    route: str | None = None                   # "small-model", "large-model", None
    router_score: float | None = None
    cost_usd: float = 0.0
    baseline_cost_usd: float = 0.0             # always-large equivalent (FR-6.5)
    latency_ms: LatencyBreakdown = LatencyBreakdown()


class ChatResponseChoice(BaseModel):
    """One choice in the response (we always return exactly one)."""
    message: ResponseMessage
    index: int = 0
    finish_reason: str = "stop"


class ChatResponse(BaseModel):
    """
    Full response matching OpenAI's chat completion format,
    plus the x_routecache metadata block.
    """
    id: str                                    # request ID (uuid)
    object: str = "chat.completion"
    choices: list[ChatResponseChoice]
    x_routecache: RouteCacheResponseMeta
