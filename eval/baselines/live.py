"""Matched comparisons in a dedicated RouteCache process. Defaults to planning only."""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import httpx

from eval import finalization as frozen
from eval.judge.grading import summarize_answers, validate_rows


EXTRA = ("random", "exact", "unverified", "verified_fixed")
MODES = frozen.MODES + EXTRA
SYSTEM = "Answer accurately and concisely."


def plan(groups, limit=None, seed=42, repeats=False):
    """Sample whole groups round-robin by category, retaining dataset order."""
    if limit is not None:
        if not 1 <= limit <= len(groups):
            raise ValueError("Group limit must be between one and the dataset size")
        buckets = {}
        for group in groups:
            buckets.setdefault(group.get("category"), []).append(group["id"])
        rng = random.Random(seed)
        for bucket in buckets.values():
            rng.shuffle(bucket)
        chosen = set()
        while len(chosen) < limit:
            for bucket in buckets.values():
                if bucket and len(chosen) < limit:
                    chosen.add(bucket.pop())
        groups = [g for g in groups if g["id"] in chosen]
    items = []
    for group in groups:
        batch = frozen.workload([group])
        items.extend(batch)
        if repeats:
            items.append({**batch[0], "kind": "repeat", "id": group["id"] + ":repeat"})
    rng = random.Random(seed)
    return {"modes": list(MODES), "seed": seed, "repeat_seeds": repeats,
            "group_ids": [g["id"] for g in groups], "items": items,
            "random_tiers": [rng.choice(("small", "large")) for _ in items],
            "system": SYSTEM, "temperature": 0.0, "requests": len(items) * len(MODES)}


def options(mode, tier):
    if mode == "random":
        return {"bypass_cache": True, "force_model": tier}
    if mode in ("exact", "unverified", "verified_fixed"):
        return {}
    return frozen.mode_options(mode)


def fixed_thresholds(*, base_t_low, base_t_high, **_):
    return base_t_low, base_t_high


@contextmanager
def strategy(routes, mode):
    """Install evaluation-only rules for one serial pass, never on a serving app."""
    from app.cache.models import context_hash
    from app.decision.base import Action, DecisionTrace

    cache = routes.cache_manager
    decide = routes.decision_policy.decide
    exact_ids = {}

    def store(query, answer, context, provenance, has_temporal_risk=False, **usage):
        cfg = routes.config.cache
        ttl = cfg.ttl_seconds_temporal if has_temporal_risk else cfg.ttl_seconds
        entry_id = cache.metadata.put(query, answer, context, provenance, ttl, **usage)
        exact_ids[(query, context_hash(context))] = entry_id
        cache.evict_if_needed()
        return entry_id

    def lookup(query, context):
        entry_id = exact_ids.get((query, context_hash(context)))
        candidate = None
        if entry_id is not None:
            candidate = cache.metadata.get(entry_id)
            if candidate is not None:
                candidate.similarity = 1.0
        return candidate, 0.0, 0.0

    def direct(**kw):
        candidate = kw["candidate"]
        if candidate is not None and (mode == "exact" or candidate.similarity >= kw["effective_t_low"]):
            return DecisionTrace(Action.SERVE, kw["zone"], candidate.similarity, kw["risk_score"])
        return decide(**{**kw, "candidate": None, "zone": "MISS"})

    with ExitStack() as stack:
        if mode == "exact":
            stack.enter_context(patch.object(cache, "store", store))
            stack.enter_context(patch.object(cache, "lookup", lookup))
        if mode in ("exact", "unverified"):
            stack.enter_context(patch.object(routes.decision_policy, "decide", direct))
        if mode == "unverified":
            stack.enter_context(patch.object(routes, "candidate_conflict", lambda *_: None))
        if mode in ("unverified", "verified_fixed"):
            stack.enter_context(patch.object(routes, "resolve_thresholds", fixed_thresholds))
        yield


class AttemptBudget:
    """One counter for both providers, including retries and fallback requests."""
    def __init__(self, limit, *, fixture=False):
        if limit < 1 or (not fixture and limit > 200):
            raise ValueError("Choose a provider attempt limit from 1 to 200")
        self.limit = limit
        self.attempts = []
        self.lock = threading.Lock()

    def reserve(self, tier):
        with self.lock:
            if len(self.attempts) >= self.limit:
                raise RuntimeError("Provider attempt limit reached")
            event = {"tier": tier, "status": "pending"}
            self.attempts.append(event)
            return event


class CountedTransport(httpx.BaseTransport):
    def __init__(self, inner, tier, budget):
        self.inner, self.tier, self.budget = inner, tier, budget

    def handle_request(self, request):
        event = self.budget.reserve(self.tier)
        try:
            response = self.inner.handle_request(request)
            event["status"] = response.status_code
            response.read()
            if response.is_success:
                usage = response.json().get("usage", {})
                event.update(tokens_in=usage.get("prompt_tokens"), tokens_out=usage.get("completion_tokens"))
            return response
        except Exception as exc:
            event["error"] = type(exc).__name__
            raise

    def close(self):
        self.inner.close()


def fixture_response(request):
    # Echo the question so the caller can tell which cached answer was reused.
    query = json.loads(request.content)["messages"][-1]["content"]
    return httpx.Response(200, json={
        "choices": [{"message": {"content": "Fixture: " + query}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0},
    })


def collect(client, routes, comparison, budget, stream):
    from app.cache.faiss_index import FaissIndex
    from app.decision.token_estimator import TokenEstimator

    rows = []
    for mode in comparison["modes"]:
        if mode != "routecache_warm":
            # Only entries indexed during this pass can be retrieved. The warm
            # pass intentionally inherits the initial pass's index and estimates.
            routes.cache_manager.index = FaissIndex(routes.config.embedding.dimension)
            if hasattr(routes.decision_policy, "tokens"):
                routes.decision_policy.tokens = TokenEstimator()
        with strategy(routes, mode):
            for item, tier in zip(comparison["items"], comparison["random_tiers"], strict=True):
                opts = options(mode, tier)
                payload = {"messages": [{"role": "system", "content": comparison["system"]},
                                        {"role": "user", "content": item["query"]}],
                           "temperature": comparison["temperature"], "x_routecache": opts}
                row = {**item, "mode": mode, "correct": None, "forced_tier": opts.get("force_model")}
                offset = len(budget.attempts)
                start = time.perf_counter()
                try:
                    response = client.post("/v1/chat/completions", json=payload)
                    row["status"] = response.status_code
                    response.raise_for_status()
                    data = response.json()
                    row.update(answer=data["choices"][0]["message"]["content"],
                               metadata=data["x_routecache"], request_id=data["id"])
                    row["client_ms"] = (time.perf_counter() - start) * 1000
                    validate_rows([row])
                    failures = routes.metrics_recorder.snapshot()["failures"]
                    if failures:
                        row["failures"] = failures
                        raise RuntimeError(f"Component failure or provider fallback: {failures}")
                except Exception as exc:
                    row["error"] = type(exc).__name__
                    row["client_ms"] = (time.perf_counter() - start) * 1000
                    raise
                finally:
                    row["attempts"] = budget.attempts[offset:]
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
                rows.append(row)
        print(f"{mode} complete, {len(budget.attempts)} cumulative attempts", flush=True)
    return rows


def run(output, comparison, fixture, max_attempts):
    """Bind isolated logs, storage and transports before starting the ASGI app."""
    from config.config import load_config
    from app.db import connection
    from app.adapters.adapters import ResponseDiskCache
    from fastapi.testclient import TestClient

    if "app.api.routes" in sys.modules or connection._conn is not None:
        raise RuntimeError("Run comparisons in a fresh process")
    cfg = load_config()
    if comparison["requests"] > cfg.cache.max_entries:
        raise ValueError("The run could trigger cross-pass eviction")
    budget = AttemptBudget(comparison["requests"] if fixture else max_attempts, fixture=fixture)
    prefix = "fixture" if fixture else "live"
    with ExitStack() as stack:
        from eval.fixed_policy import freeze_thresholds
        freeze_thresholds(stack, cfg)
        stack.enter_context(patch.object(cfg.logging, "db_path", str(output / "isolated.db")))
        stack.enter_context(patch.object(cfg.logging, "json_log_path", str(output / "requests.jsonl")))
        from app.main import app
        from app.api import routes
        for tier, adapter in (("small", routes.small_adapter), ("large", routes.large_adapter)):
            inner = adapter.inner
            inner.client.close()
            transport = httpx.MockTransport(fixture_response) if fixture else httpx.HTTPTransport(retries=0)
            inner.client = stack.enter_context(httpx.Client(
                base_url=cfg.models[tier].base_url, transport=CountedTransport(transport, tier, budget)))
            inner.disk_cache = ResponseDiskCache(output / "recordings")
        try:
            with TestClient(app) as client:
                if client.get("/ready").status_code != 200:
                    raise RuntimeError("Local models unavailable. Check /ready and the local model files")
                with (output / f"{prefix}_rows.jsonl").open("x", encoding="utf-8") as stream:
                    rows = collect(client, routes, comparison, budget, stream)
        finally:
            if connection._conn is not None:
                connection._conn.close()
                connection._conn = None
            store = getattr(routes.tuner, "store", None)
            if hasattr(store, "close"):
                store.close()
    summary = summarize_answers(rows)
    baseline = summary["modes"]["always_large"]["reported_cost_usd"]
    for metrics in summary["modes"].values():
        metrics["hit_rate"] = metrics["cache_hits"] / metrics["completed"]
        metrics["savings_vs_always_large"] = (
            1 - metrics["reported_cost_usd"] / baseline if baseline else None)
    summary.update(scope="Local fixture responses" if fixture else "Live providers via in-process FastAPI",
                   provider_attempts=0 if fixture else len(budget.attempts),
                   fixture_attempts=len(budget.attempts) if fixture else 0)
    frozen.write_json(output / f"{prefix}_summary.json", summary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("eval/holdout_v1.json"))
    parser.add_argument("--run", type=Path)
    parser.add_argument("--groups", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeat-seeds", action="store_true")
    parser.add_argument("--max-attempts", type=int)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--execute", action="store_true", help="Send requests to the configured providers")
    action.add_argument("--fixture", action="store_true", help="Use local mock provider responses")
    args = parser.parse_args(argv)
    groups = frozen.load_groups(args.dataset)
    comparison = plan(groups, args.groups, args.seed, args.repeat_seeds)
    print(f"{len(comparison['group_ids'])} groups, {len(comparison['items'])} requests per pass, "
          f"{len(MODES)} passes, {comparison['requests']} application requests")
    if not (args.execute or args.fixture):
        print("Plan only. No provider calls.")
        return
    if not args.run:
        parser.error("Specify a new --run directory")
    if args.execute:
        if not args.max_attempts or not comparison["requests"] <= args.max_attempts <= 200:
            parser.error("Set --max-attempts between the planned request count and 200. Reduce --groups if needed.")
        from config.config import load_config
        for tier in ("small", "large"):
            key = load_config().models[tier].api_key_env
            if key and not os.environ.get(key):
                parser.error(f"Missing credential for {tier} provider")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", ROUTECACHE_REPLAY="0")
    output = args.run.resolve()
    output.mkdir(parents=True, exist_ok=False)
    # Keep the legacy five-pass dataset manifest separate from the actual
    # comparison plan, which may sample groups or add repeat requests.
    inputs = output / "inputs"
    frozen.prepare(args.dataset, inputs)
    if frozen.load_groups(inputs / "groups.json") != groups:
        raise ValueError("Dataset changed during preparation")
    comparison["inputs_sha256"] = frozen.fingerprint(inputs / "manifest.json")
    comparison.update(fixture=args.fixture, max_provider_attempts=0 if args.fixture else args.max_attempts)
    frozen.write_json(output / "comparison_plan.json", comparison)
    run(output, comparison, args.fixture, args.max_attempts)


if __name__ == "__main__":
    main()
