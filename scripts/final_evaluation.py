"""Prepare and run a frozen pilot. Only 'benchmark --execute' makes paid calls."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.finalization import (
    MODES, candidate_pairs, load_groups, mode_options, prepare, read_json,
    summarize_live, summarize_pairs, verify_frozen, workload, write_json,
)


def offline(run):
    """Use actual local policy/verifier, but supply candidates rather than searching a DB."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    verify_frozen(run)
    pairs = candidate_pairs(load_groups(run / "groups.json"))
    # Open first so an existing run cannot accidentally be re-scored/overwritten.
    stream = (run / "offline_rows.jsonl").open("x", encoding="utf-8")
    from app.cache.cache_manager import cache_zone
    from app.cache.models import CacheCandidate, Provenance
    from app.decision import create_decision_policy
    from app.embeddings.embedder import Embedder
    from app.risk.parity import candidate_conflict, normalize_query
    from app.risk.risk import extract, compute_risk_score, resolve_thresholds
    from app.router.features import extract_router_features
    from config.config import load_config

    cfg, policy, rows = load_config(), None, []
    seen_verifier = False
    try:
        start = time.perf_counter()
        embedder, policy = Embedder(), create_decision_policy()
        setup_ms = (time.perf_counter() - start) * 1000
        for i, pair in enumerate(pairs):
            row = dict(pair)
            start = time.perf_counter()
            try:
                query, cached = normalize_query(pair["query_a"]), normalize_query(pair["query_b"])
                similarity = float(embedder.embed(query) @ embedder.embed(cached))
                risk = extract(query)
                risk_score = compute_risk_score(risk)
                low, high = resolve_thresholds(risk, risk_score, cfg.cache.t_low, cfg.cache.t_high,
                                               cfg.risk.policy, cfg.risk.adaptive_slope)
                zone = cache_zone(similarity, low, high, exact_match=query == cached)
                conflict = candidate_conflict(query, cached)
                candidate = CacheCandidate(
                    i, cached, "Candidate answer is not generated in this pair-only check.", similarity,
                    Provenance("large", "large", False, datetime.now(timezone.utc)))
                trace = policy.decide(None if conflict else candidate, risk, extract_router_features(query, risk),
                                      "MISS" if conflict else zone, risk_score, low, high)
                result = trace.verifier_result
                row.update(
                    similarity=similarity, zone=zone, conflict=conflict, thresholds={"t_low": low, "t_high": high},
                    served=trace.action.value == "serve", action=trace.action.value,
                    verifier_score=result.score if result else None,
                    verifier_ms=result.latency_ms if result else None,
                    first_verifier_call=bool(result and not seen_verifier),
                )
                seen_verifier |= result is not None
            except Exception as exc:
                row.update(error=f"{type(exc).__name__}: {exc}", served=False)
            row["elapsed_ms"] = (time.perf_counter() - start) * 1000
            rows.append(row)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"Local pair {i + 1}/{len(pairs)}: {'ERROR' if row.get('error') else row['action']}", flush=True)
        summary = summarize_pairs(rows, cfg.decision.wrong_hit_ceiling)
        summary.update(setup_ms=setup_ms, risk_policy=cfg.risk.policy,
                       limits=read_json(run / "manifest.json")["limits"])
        write_json(run / "offline_summary.json", summary)
        print(json.dumps(summary, indent=2))
        return 1 if summary["errors"] else 0
    finally:
        stream.close()
        if policy is not None:
            policy.verifier.close()


def serve(run, port):
    """Dedicated server with a new DB; never uses or resets the user's application DB."""
    os.environ["ROUTECACHE_REPLAY"] = "0"
    manifest = verify_frozen(run)
    from config.config import load_config
    cfg = load_config()
    db = run / "benchmark.db"
    if db.exists():
        raise ValueError("Benchmark DB already exists. Prepare a new run; do not reuse a warm DB as cold.")
    cfg.logging.db_path = str(db)
    cfg.logging.json_log_path = str(run / "requests.jsonl")
    cfg.tuning.mode = "off"  # Freeze policy and avoid training on the final workload.
    from app.main import app
    from app.api import routes
    from app.adapters.adapters import ResponseDiskCache
    cache = ResponseDiskCache(run / "provider_outputs")
    for adapter in (routes.small_adapter, routes.large_adapter):
        adapter.inner.disk_cache = cache

    @app.get("/evaluation/status")
    def status():
        return {"groups_sha256": manifest["groups_sha256"], "created_at": manifest["created_at"],
                "tuning_mode": cfg.tuning.mode, "isolated": True}

    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


def benchmark(run, url, execute, max_requests, timeout):
    manifest = verify_frozen(run)
    items = workload(load_groups(run / "groups.json"))
    planned = len(items) * len(MODES)
    plan = {
        "modes_in_order": MODES, "queries_per_mode": len(items), "total_proxy_requests": planned,
        "max_provider_attempts_with_current_retries_and_fallback": planned * 6,
        "notes": [
            "Initial RouteCache pass starts with an empty dedicated cache; warm pass repeats the identical sequence.",
            "Always-small/large and router-only bypass cache reads. Provider fallback remains enabled and is reported.",
            "All arms use the same prompts/context. This compares proxy strategies, including their overhead.",
            "No automated judge calls. Human correctness grading remains required.",
            "Cost is based on configured rates and successful responses, not a hard billing cap or invoice.",
            "Tuning and recorded-response replay are disabled; model weights and thresholds are unchanged.",
            "No HTTP retry after ambiguous client errors; abort and preserve partial results.",
        ],
    }
    print(json.dumps(plan, indent=2))
    if not execute:
        print("DRY RUN: no API requests made.")
        return 0
    if max_requests is None or planned > max_requests:
        raise ValueError(f"Supply --max-requests at least {planned} to explicitly bound this live run.")
    import httpx
    rows = []
    with httpx.Client(base_url=url, timeout=timeout) as client:
        response = client.get("/evaluation/status")
        response.raise_for_status()
        status = response.json()
        if not (status.get("isolated") and status.get("tuning_mode") == "off"
                and status.get("groups_sha256") == manifest["groups_sha256"]
                and status.get("created_at") == manifest["created_at"]):
            raise ValueError("Not the isolated server for this frozen run.")
        health = client.get("/health")
        health.raise_for_status()
        if health.json().get("status") != "ok":
            raise ValueError("Server is degraded; do not record this as a healthy benchmark.")
        write_json(run / "benchmark_plan.json", plan)
        with (run / "live_rows.jsonl").open("x", encoding="utf-8") as stream:
            for mode in MODES:
                for item in items:
                    row = {**item, "mode": mode, "correct": None}
                    payload = {
                        "messages": [
                            {"role": "system", "content": f"Answer accurately and concisely. Evaluation run {manifest['created_at']}."},
                            {"role": "user", "content": item["query"]},
                        ],
                        "temperature": 0.0, "x_routecache": mode_options(mode),
                    }
                    start = time.perf_counter()
                    try:
                        response = client.post("/v1/chat/completions", json=payload)
                        response.raise_for_status()
                        data = response.json()
                        row.update(answer=data["choices"][0]["message"]["content"],
                                   metadata=data["x_routecache"], request_id=data["id"])
                    except Exception as exc:
                        # Do not print response bodies/headers, which can contain provider details.
                        row["error"] = type(exc).__name__
                    row["client_ms"] = (time.perf_counter() - start) * 1000
                    rows.append(row)
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
                    write_json(run / "live_summary.json", summarize_live(rows))
                    print(f"{mode}: {item['id']} {'ERROR' if row.get('error') else row['metadata']['route']}", flush=True)
                    if row.get("error"):
                        return 1
    write_json(run / "answer_review.json", rows)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("prepare", "offline", "serve", "benchmark", "summarize"))
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--dataset", type=Path, default=ROOT / "eval/final_acceptance_pilot.json")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--url", default="http://127.0.0.1:8001")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--max-requests", type=int)
    ap.add_argument("--timeout", type=float, default=420.0)
    ap.add_argument("--output", type=Path, help="New graded summary file for the summarize action")
    a = ap.parse_args()
    if a.output and a.action != "summarize":
        ap.error("--output applies only to summarize")
    a.run = a.run.resolve()
    if a.action == "prepare":
        m = prepare(a.dataset, a.run)
        print(f"Frozen {m['n_groups']} groups / {m['n_queries']} queries / {m['n_pairs']} pairs in {a.run}")
    elif a.action == "offline":
        return offline(a.run)
    elif a.action == "serve":
        serve(a.run, a.port)
    elif a.action == "benchmark":
        return benchmark(a.run, a.url, a.execute, a.max_requests, a.timeout)
    elif a.action == "summarize":
        # Editing only 'correct' in this copy permits explicit human grading.
        raw = [json.loads(line) for line in (a.run / "live_rows.jsonl").read_text(encoding="utf-8").splitlines()]
        graded = read_json(a.run / "answer_review.json")
        if not isinstance(graded, list) or len(raw) != len(graded) or any(
            not isinstance(y, dict) or "correct" not in y or
            {k: v for k, v in x.items() if k != "correct"} != {k: v for k, v in y.items() if k != "correct"}
            for x, y in zip(raw, graded)
        ):
            raise ValueError("Review may change only correctness labels, not results, references, or ordering.")
        from eval.io import write_json as write_new_json
        output = a.output or a.run / "graded_summary.json"
        write_new_json(output, summarize_live(graded))
        print(f"Saved graded summary to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
