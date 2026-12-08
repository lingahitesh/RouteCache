"""
API route handlers for RouteCache.

Step 4 starts with a bare pass-through to the large model.
Steps 6-11 progressively add cache lookup, verification, risk
extraction, routing, and the joint decision engine.
Step 12 adds graceful degradation: cache / verifier / router / provider
failures are caught and routed to a safe fallback instead of crashing
the request (NFR-5).
Step 13 adds aggregate metrics: every completed request is recorded via
metrics_recorder.record_request(), exposed at GET /metrics (FR-6.3).

Step 14.6: Full unified pipeline with all components wired together.

Traceability: FR-1.1, FR-1.2, NFR-5, FR-6.3
Build Plan: Step 4, Step 12, Step 13, Step 14.6
"""

import uuid
import time
import logging
from fastapi import APIRouter, HTTPException, BackgroundTasks
from datetime import datetime, timezone
from config.config import load_config
from app.adapters.adapters import GroqAdapter, RetryingAdapter
from app.cost import compute_baseline_cost
from app.api.models import (
    ChatRequest, ChatResponse, ChatResponseChoice, ChatMessage,
    RouteCacheResponseMeta, LatencyBreakdown, VerifierInfo, EntryProvenance,
)
from app.cache.models import RequestContext, Provenance
from app.cache.cache_manager import cache_zone, CacheManager
from app.risk.risk import extract, compute_risk_score, resolve_thresholds
from app.risk.parity import candidate_conflict, normalize_query
from app.router.features import extract_router_features
from app.router.health import router_problem
from app.decision import create_decision_policy
from app.decision.base import Action, DecisionTrace
from app.logging_utils import log_request
from app.errors import (
    VerifierUnavailableError, RouterUnavailableError, ProviderError,
)
from app.metrics.recorder import MetricsRecorder
from app.tuning.wiring import build_tuner

logger = logging.getLogger(__name__)

router = APIRouter()
metrics_recorder = MetricsRecorder()
config = load_config()
large_adapter = RetryingAdapter(GroqAdapter(config.models["large"]))
small_adapter = RetryingAdapter(GroqAdapter(config.models["small"]))

class _DisabledCacheManager:
    """No-op cache facade used after a cache/model initialization failure."""

    class _Index:
        size = 0

    index = _Index()

    def lookup(self, query, context):
        return None, 0.0, 0.0

    def store(self, *args, **kwargs):
        return None


class _FallbackDecisionPolicy:
    """Conservative route choice when the real policy/verifier is unavailable."""

    verifier = None

    def decide(self, candidate, risk_features, router_features, zone, risk_score, effective_t_low, effective_t_high):
        return DecisionTrace(
            action=Action.LARGE,
            zone=zone,
            similarity=candidate.similarity if candidate else None,
            risk_score=risk_score,
            risk_flags=risk_features.active_flags,
            thresholds={"t_low": effective_t_low, "t_high": effective_t_high},
        )


# Heavy ML components are intentionally deferred. A missing Hugging Face
# cache/network must degrade requests to the large provider, not prevent ASGI
# import or server startup.
cache_manager: CacheManager | None = None
decision_policy = None
tuner = None
_runtime_initialized = False
_component_errors: dict[str, str] = {}


def initialize_runtime() -> None:
    """Attempt heavyweight component setup once without making startup fatal."""
    global cache_manager, decision_policy, tuner, _runtime_initialized
    if _runtime_initialized:
        return
    _runtime_initialized = True
    try:
        cache_manager = CacheManager()
    except Exception as exc:
        _component_errors["cache"] = str(exc)
        cache_manager = _DisabledCacheManager()
        logger.exception("Semantic cache disabled during runtime initialization")
    try:
        decision_policy = create_decision_policy()
    except Exception as exc:
        _component_errors["decision"] = str(exc)
        decision_policy = _FallbackDecisionPolicy()
        logger.exception("Decision policy disabled during runtime initialization")
    warm_start = getattr(decision_policy, "warm_start_tokens", None)
    if warm_start is not None and not isinstance(cache_manager, _DisabledCacheManager):
        try:
            warm_start(cache_manager.metadata.token_usage_summary())     # real token usage from stored entries
        except Exception:
            logger.warning("Could not warm-start token estimates from the cache", exc_info=True)
    if not isinstance(decision_policy, _FallbackDecisionPolicy):
        # A router that is missing or gives every query the same score silently turns RouteCache into "always large".
        problem = router_problem(getattr(decision_policy, "router", None), config.router.model_path)
        if problem:
            _component_errors["router"] = problem
            logger.warning("Router problem: %s", problem)
    if not isinstance(cache_manager, _DisabledCacheManager) and not isinstance(decision_policy, _FallbackDecisionPolicy):
        try:
            tuner = build_tuner(config, cache_manager.embedder.embed, decision_policy.verifier)
        except Exception as exc:
            _component_errors["tuner"] = str(exc)
            logger.exception("Threshold tuner disabled during runtime initialization")


# noinspection DuplicatedCode
@router.post("/v1/chat/completions", response_model=ChatResponse)
def chat_completions(request: ChatRequest, background_tasks: BackgroundTasks):
    """
    OpenAI-compatible chat completion endpoint.

    Step 14.6 pipeline, Step 12 degradation wrapping each fallible stage:
      1. Parse + validate (Step 4)
      2. Risk extraction (Step 9) -- fast regex, not wrapped: a regex
         failure here is a code bug, not an external dependency failing,
         so NFR-5's "degrade gracefully" doesn't apply to it the way it
         does to the cache/verifier/router/provider calls below.
      3. Threshold resolution (Step 9, C2)
      4. Cache lookup (Step 7) -- WRAPPED: failure -> treat as MISS
      5. Zone determination (Step 7)
      6. Router feature extraction (Step 10)
      7. Joint decision (Step 11, C3) -- WRAPPED: verifier/router failure
         -> Action.LARGE (never serve an unverified candidate just
         because verification itself broke)
      8. Execute decision -- WRAPPED: provider failure -> try the other
         model before giving up
      9. Store on miss (Step 7) -- WRAPPED: a failed cache write must
         not lose the answer the user is about to receive
      10. Log everything (Step 5)
    """
    initialize_runtime()
    request_id = str(uuid.uuid4())
    start_time = time.time()

    # ── Step 0: Validate ──
    if not request.messages or request.messages[-1].role != "user":
        raise HTTPException(status_code=400, detail={
            "error": {
                "type": "invalid_request",
                "message": "messages must end with a user message",
            }
        })

    # ── Step 0b: Validate x_routecache.force_model, if given (FR-1.2) ──
    # Only "small"/"large" are valid: those are the only two keys with a
    # constructed adapter in this module. "judge1"/"judge2" are real
    # config.models keys (used by scripts/generate_router_labels.py) but
    # have no adapter wired here — accepting them would previously have
    # silently called large_adapter while logging the judge's name, a
    # latent mismatch this validation also closes off.
    force_model = request.x_routecache.force_model
    if force_model and force_model not in ("small", "large"):
        raise HTTPException(status_code=400, detail={
            "error": {"type": "invalid_request",
                      "message": f"Unknown model '{force_model}' for "
                                 f"x_routecache.force_model. Valid values: "
                                 f"'small', 'large'."}
        })

    # Trim/collapse whitespace once, here, so the embedding, the risk flags, the cache entry and the log all see
    # the same text ("delhi is the capital of india?\n" must equal "delhi is the capital of india?").
    query_text = normalize_query(request.messages[-1].content)  # last user message
    if not query_text:
        raise HTTPException(status_code=400, detail={
            "error": {"type": "invalid_request", "message": "The last user message is empty."}
        })

    # ── Build context for cache key matching (FR-2.4) ──
    # Fix 1.6: Include conversation history in cache key
    # Extract history (all messages except the last user message)
    conversation_history = []
    if len(request.messages) > 1:
        # Include all but the last message (which is the current query)
        conversation_history = [
            {"role": m.role, "content": m.content}
            for m in request.messages[:-1]
            if m.role in ["user", "assistant"]  # Exclude system from history
        ]
    
    context = RequestContext(
        system_prompt=next(
            (m.content for m in request.messages if m.role == "system"), None
        ),
        conversation_history=conversation_history if conversation_history else None,
        temperature=request.temperature,
        model_override=force_model,
        bypass_cache=request.x_routecache.bypass_cache,
    )

    # Latency tracking
    embed_ms = faiss_ms = 0.0

    # ── Step 9: Extract risk features ──
    risk_start = time.time()
    risk_features = extract(query_text)
    risk_score = compute_risk_score(risk_features)
    risk_ms = (time.time() - risk_start) * 1000

    # ── Step 9: Resolve thresholds (C2) ──
    base_low, base_high = (
        tuner.thresholds() if tuner is not None else (config.cache.t_low, config.cache.t_high)
    )
    effective_t_low, effective_t_high = resolve_thresholds(
        features=risk_features, risk_score=risk_score,
        base_t_low=base_low, base_t_high=base_high,
        policy=config.risk.policy, adaptive_slope=config.risk.adaptive_slope,
    )

    candidate = None
    zone = "MISS"
    decision_ms = 0.0
    guard_reason = None   # set when the cached candidate cannot be the same question (see app/risk/parity.py)

    if force_model:
        # FR-1.4 / Design Doc §6.1: force_model "skips routing entirely" —
        # no cache lookup, no verifier, no router. zone=None (not "MISS")
        # because no lookup was even attempted; "MISS" would misleadingly
        # imply one happened and found nothing.
        trace = DecisionTrace(
            action=Action.SMALL if force_model == "small" else Action.LARGE,
            zone=None, similarity=None, risk_score=risk_score,
            risk_flags=risk_features.active_flags,
        )
        zone = None

    else:
        # ── Step 7: Cache lookup — WRAPPED (NFR-5) ──
        if not context.bypass_cache and cache_manager is not None:
            try:
                candidate, embed_ms, faiss_ms = cache_manager.lookup(query_text, context)
                if candidate:
                    zone = cache_zone(candidate.similarity, effective_t_low, effective_t_high)
            except Exception as e:
                # Any cache-layer failure (embedding, FAISS, SQLite) -> proceed
                # as if this were a MISS, same as the DDD §4.8 failure path.
                metrics_recorder.record_failure("cache", fallback=True)
                candidate = None
                zone = "MISS"
                logger.warning(f"[{request_id}] Cache unavailable: {e}. Proceeding as MISS.")

        # ── Parity guard: runs in EVERY zone, before any decision ──
        # An embedding cannot tell "is X Y?" from "is X NOT Y?", and the verifier only ever sees VERIFY-zone
        # candidates. A candidate whose text differs from the new query in a number, date, negation, opposite
        # word or named thing is never served: the request is decided as if there were no candidate.
        if candidate is not None:
            guard_reason = candidate_conflict(query_text, candidate.query)
            if guard_reason:
                logger.info(f"[{request_id}] Candidate rejected by parity guard: {guard_reason} "
                            f"(similarity {candidate.similarity:.3f}, zone {zone})")

        # ── Step 10: Extract router features ──
        router_features = extract_router_features(query_text, risk_features)

        # ── Step 11: Joint decision (C3) — WRAPPED (NFR-5) ──
        decision_start = time.time()
        try:
            trace = decision_policy.decide(
                candidate=None if guard_reason else candidate,
                risk_features=risk_features,
                router_features=router_features,
                zone="MISS" if guard_reason else zone,
                risk_score=risk_score,
                effective_t_low=effective_t_low,
                effective_t_high=effective_t_high,
            )
        except VerifierUnavailableError as e:
            metrics_recorder.record_failure("verifier", fallback=True)
            logger.warning(f"[{request_id}] Verifier unavailable: {e}. Falling back to LARGE.")
            trace = DecisionTrace(
                action=Action.LARGE, zone=zone,
                similarity=candidate.similarity if candidate else None,
                risk_score=risk_score, risk_flags=risk_features.active_flags,
            )
        except RouterUnavailableError as e:
            metrics_recorder.record_failure("router", fallback=True)
            logger.warning(f"[{request_id}] Router unavailable: {e}. Falling back to LARGE.")
            trace = DecisionTrace(
                action=Action.LARGE, zone=zone,
                similarity=candidate.similarity if candidate else None,
                risk_score=risk_score, risk_flags=risk_features.active_flags,
            )
        except Exception as e:
            # Unknown decision-engine failure — same safe default. Less
            # specific than the two branches above (metrics/logs just say
            # "decision" rather than naming the component), but still
            # correct: the candidate is never served on an error.
            metrics_recorder.record_failure("decision", fallback=True)
            logger.error(f"[{request_id}] Decision engine error: {e}. Falling back to LARGE.")
            trace = DecisionTrace(
                action=Action.LARGE, zone=zone,
                similarity=candidate.similarity if candidate else None,
                risk_score=risk_score, risk_flags=risk_features.active_flags,
            )
        decision_ms = (time.time() - decision_start) * 1000
        if tuner is not None and tuner.enabled and candidate is not None and not guard_reason:
            n_flags = len(risk_features.active_flags)
            vr = trace.verifier_result
            if vr is not None:  # free label: verifier already ran
                background_tasks.add_task(tuner.record_verification, request_id,
                                          candidate.similarity, vr.verdict, vr.score, n_flags)
            else:
                p = tuner.audit_propensity(candidate.similarity, trace.action == Action.SERVE,
                                           effective_t_low, effective_t_high)
                if p:  # sampled: check it after the response
                    background_tasks.add_task(tuner.audit, request_id, query_text, candidate.query,
                                              candidate.similarity, n_flags, p)

    # ── Execute the decision ──
    answer_text = None
    cost_usd = 0.0
    model_latency_ms = 0.0
    tokens_in = 0
    tokens_out = 0
    model_used = None
    model_key = None

    if trace.action == Action.SERVE:
        if guard_reason or candidate is None:   # defence in depth: a rejected candidate must never be served
            raise RuntimeError("Refusing to serve a cache candidate that failed the parity guard.")
        # Serve from cache.
        answer_text = candidate.answer
        model_key = "cache"
        model_used = f"cache:{candidate.provenance.source_model}"

    elif trace.action in (Action.SMALL, Action.LARGE):
        # When force_model was set, trace.action already reflects it
        # (built directly above) — no separate override check needed
        # here anymore, and none would be safe: config.models also has
        # "judge1"/"judge2" keys with no adapter constructed in this
        # module, which the old override check didn't guard against.
        model_key = "small" if trace.action == Action.SMALL else "large"
        adapter = small_adapter if model_key == "small" else large_adapter
        messages_dicts = [m.model_dump() for m in request.messages]

        try:
            model_start = time.time()
            response = adapter.call(messages_dicts, temperature=request.temperature)
            model_latency_ms = (time.time() - model_start) * 1000

            answer_text = response.text
            cost_usd = response.cost_usd
            tokens_in = response.tokens_in
            tokens_out = response.tokens_out
            model_used = config.models[model_key].name

        except ProviderError as e:
            # Primary model failed after its own retries — try the other
            # model once before giving up (FR-5.3's "fallback to another
            # model"). Both Groq-backed adapters raise ProviderError on
            # terminal failure (see app/adapters/adapters.py).
            logger.warning(f"[{request_id}] {model_key} model failed: {e}. Trying fallback.")
            fallback_key = "large" if model_key == "small" else "small"
            fallback_adapter = large_adapter if fallback_key == "large" else small_adapter

            try:
                model_start = time.time()
                response = fallback_adapter.call(messages_dicts, temperature=request.temperature)
                model_latency_ms += (time.time() - model_start) * 1000  # Add fallback latency to total

                answer_text = response.text
                cost_usd = response.cost_usd
                tokens_in = response.tokens_in
                tokens_out = response.tokens_out
                # Fix 2.4: Record failure for PRIMARY model (before reassigning model_key)
                primary_model = model_key
                model_key = fallback_key
                model_used = config.models[fallback_key].name
                metrics_recorder.record_failure(f"provider_{primary_model}", fallback=True)

            except ProviderError as fallback_err:
                logger.error(
                    f"[{request_id}] Both models failed. "
                    f"Primary: {e}. Fallback: {fallback_err}."
                )
                metrics_recorder.record_failure("provider_both", fallback=False)
                raise HTTPException(status_code=502, detail={
                    "error": {"type": "model_unavailable",
                              "message": "All model providers are unreachable."}
                })

        observe_usage = getattr(decision_policy, "observe_usage", None)
        if observe_usage is not None:
            try:
                observe_usage(model_key, tokens_in, tokens_out)      # keeps the policy's cost estimates real
            except Exception:
                logger.warning("Could not record token usage", exc_info=True)

        # ── Store in cache (FR-2.3) — WRAPPED ──
        # A failed cache write must not cost the user the answer they
        # already paid for; log and move on.
        try:
            provenance = Provenance(
                source_model=model_key,
                route_decision=model_key,
                from_cache=False,
                created_at=datetime.now(timezone.utc),
            )
            cache_manager.store(
                query=query_text,
                answer=answer_text,
                context=context,
                provenance=provenance,
                has_temporal_risk=risk_features.has_temporal,
                generation_tokens_in=tokens_in,
                generation_tokens_out=tokens_out,
            )
        except Exception as store_err:
            metrics_recorder.record_failure("cache_store", fallback=True)
            logger.warning(f"[{request_id}] Cache store failed: {store_err}")

    total_latency = (time.time() - start_time) * 1000

    # Cache entries created by current code retain their source generation
    # usage. Legacy entries with unknown usage report a zero baseline rather
    # than inventing a 500/200-token estimate.
    if trace.action == Action.SERVE and candidate is not None:
        baseline_cost = (
            compute_baseline_cost(
                candidate.generation_tokens_in,
                candidate.generation_tokens_out,
                config,
            )
            if candidate.generation_tokens_in is not None
            and candidate.generation_tokens_out is not None
            else 0.0
        )
    else:
        baseline_cost = compute_baseline_cost(tokens_in, tokens_out, config)

    # ── cache status for the response: distinguish a direct SERVE-zone
    # hit from one that was verified first (SRS ?4.2, Design Doc ?6.2) ??
    # Fix 1.2: Use verifier_result to determine if verification happened, not zone
    vr = trace.verifier_result
    if trace.action == Action.SERVE:
        cache_status = "verified_hit" if (vr and vr.verdict == "SAFE") else "hit"
    else:
        cache_status = "miss"
    resp = ChatResponse(
        id=request_id,
        choices=[
            ChatResponseChoice(
                message=ChatMessage(role="assistant", content=answer_text)
            )
        ],
        x_routecache=RouteCacheResponseMeta(
            cache=cache_status,
            zone=zone,
            similarity=candidate.similarity if candidate else None,
            risk_flags=risk_features.active_flags,
            thresholds=(
                {"t_low": effective_t_low, "t_high": effective_t_high}
                if effective_t_low is not None else None
            ),
            candidate_conflict=guard_reason,
            candidate_query=candidate.query if candidate else None,
            verifier=VerifierInfo(
                type=config.verifier.type,
                verdict=trace.verifier_result.verdict if trace.verifier_result else None,
                score=trace.verifier_result.score if trace.verifier_result else None,
            ),
            entry_provenance=(
                EntryProvenance(
                    tier=candidate.provenance.source_model,
                    created_at=candidate.provenance.created_at.isoformat(),
                )
                if trace.action == Action.SERVE and candidate is not None
                else None
            ),
            decision=trace.action.value,
            route=f"{model_key}-model" if model_key != "cache" else "cache",
            router_score=trace.router_score,
            cost_usd=cost_usd,
            baseline_cost_usd=baseline_cost,
            latency_ms=LatencyBreakdown(
                embed=embed_ms,
                lookup=embed_ms + faiss_ms if embed_ms and faiss_ms else None,
                risk=risk_ms,
                verify=trace.verifier_result.latency_ms if trace.verifier_result else None,
                route=decision_ms,
                model=model_latency_ms,
                total=total_latency,
            ),
        ),
    )

    # ── Record aggregate metrics (Step 13, FR-6.3) — backs GET /metrics ──
    metrics_recorder.record_request(
        action=trace.action.value,
        zone=zone,
        cost_usd=cost_usd,
        baseline_cost_usd=baseline_cost,
        verifier_verdict=trace.verifier_result.verdict if trace.verifier_result else None,
        latency_total_ms=total_latency,
        latency_embed_ms=embed_ms,
        latency_verify_ms=trace.verifier_result.latency_ms if trace.verifier_result else None,
        latency_model_ms=model_latency_ms,
    )

    # ── Log the request (Step 5, Section 8.6) ──
    log_request(
        request_id=request_id,
        query_text=query_text,
        cache_zone=zone,
        similarity=candidate.similarity if candidate else None,
        # matched_candidate: which cached question this request was compared with, whether or not it was served. Without it the
        # log keeps only a similarity number, and scripts/mine_pairs.py cannot rebuild (new query, cached query) pairs for labelling.
        risk_features={**risk_features.to_dict(), **({"candidate_conflict": guard_reason} if guard_reason else {}),
                       **({"matched_candidate": {"entry_id": candidate.entry_id, "query": candidate.query}} if candidate else {})},
        risk_score=risk_score,
        thresholds={"t_low": effective_t_low, "t_high": effective_t_high},
        verifier_verdict=trace.verifier_result.verdict if trace.verifier_result else None,
        verifier_score=trace.verifier_result.score if trace.verifier_result else None,
        verifier_ran=bool(trace.verifier_result),
        route=f"{model_key}-model" if model_key != "cache" else "cache",
        router_score=trace.router_score,
        served_entry_id=candidate.entry_id if (trace.action == Action.SERVE and candidate) else None,
        model_used=model_used,
        cost_usd=cost_usd,
        baseline_cost_usd=baseline_cost,
        latency_embed_ms=embed_ms,
        latency_faiss_ms=faiss_ms,
        latency_risk_ms=risk_ms,
        latency_verify_ms=trace.verifier_result.latency_ms if trace.verifier_result else None,
        latency_route_ms=decision_ms,
        latency_model_ms=model_latency_ms,
        latency_total_ms=total_latency,
    )

    return resp


@router.get("/metrics")
def get_metrics():
    """
    GET /metrics — live aggregate metrics.

    Returns JSON with cost, cache stats, latency percentiles, and failure
    counts, accumulated in-memory since the server started (or since the
    last call to metrics_recorder.reset()).
    Traceability: FR-6.3
    """
    return metrics_recorder.snapshot()


@router.get("/health")
def health():
    """Lightweight health check for container orchestrators."""
    initialize_runtime()
    cache_status = "disabled" if isinstance(cache_manager, _DisabledCacheManager) else (
        "enabled" if cache_manager.index.size > 0 else "empty"
    )
    return {
        "status": "degraded" if _component_errors else "ok",
        "cache": cache_status,
        "components": {"errors": _component_errors},
        "models": list(config.models.keys()),
    }