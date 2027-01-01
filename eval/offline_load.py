"""Measure the synchronous handler with saved answers. No HTTP client or provider traffic."""

import argparse
import asyncio
import json
import os
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch


def run(source, output):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    from fastapi import BackgroundTasks
    from config.config import load_config
    from app.db import connection
    from app.adapters.adapters import ProviderResponse
    from app.api.models import ChatRequest
    from sentence_transformers import SentenceTransformer

    cfg = load_config()
    if connection._conn is not None or "app.api.routes" in sys.modules:
        raise RuntimeError("Run in a fresh process with stable thresholds")
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    answers = {(r["system"], r["query"]): r["answer"] for r in rows}
    output.mkdir(parents=True, exist_ok=False)
    lock = threading.Lock()
    counts = Counter()
    encode = SentenceTransformer.encode

    def counted(model, *args, **kwargs):
        with lock:
            counts["encodes"] += 1
        return encode(model, *args, **kwargs)

    def replay(adapter, messages, temperature, deadline):
        answer = answers[messages[0]["content"], messages[1]["content"]]
        return ProviderResponse(answer, 0, 0, 0, 0, "offline", replayed=True)

    with ExitStack() as stack:
        from eval.fixed_policy import freeze_thresholds
        freeze_thresholds(stack, cfg)
        stack.enter_context(patch.object(cfg.logging, "db_path", str(output / "isolated.db")))
        stack.enter_context(patch.object(cfg.logging, "json_log_path", str(output / "requests.jsonl")))
        from app.api import routes
        if routes._runtime_initialized:
            raise RuntimeError("Run before app initialization")
        stack.enter_context(patch.object(routes, "call_provider", replay))
        stack.enter_context(patch.object(SentenceTransformer, "encode", counted))
        routes.initialize_runtime()
        stack.callback(routes.decision_policy.verifier.close)
        if routes._component_errors:
            raise RuntimeError(routes._component_errors)
        stream = stack.enter_context((output / "rows.jsonl").open("x", encoding="utf-8"))
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=50))

        def handle(row, barrier):
            tasks = BackgroundTasks()
            request = ChatRequest(messages=[{"role": "system", "content": row["system"]},
                                            {"role": "user", "content": row["query"]}])
            barrier.wait(timeout=30)
            start = time.perf_counter()
            response = routes.chat_completions(request, tasks)
            end = time.perf_counter()
            meta = response.x_routecache
            result = dict(key=row["key"], kind=row["kind"], start=start, end=end,
                          ms=(end-start)*1000, route=meta.route, cache=meta.cache,
                          verifier=meta.verifier.verdict, score=meta.verifier.score,
                          router_score=meta.router_score, timings=meta.latency_ms.model_dump(),
                          correct=response.choices[0].message.content.strip().casefold() ==
                          row["expected"].casefold())
            return result, tasks

        summary = []
        for phase in ["cold_50", "warm_50", "warm_50", "warm_50", "mixed_15"]:
            sample = [r for r in rows if r["phase"] == phase]
            barrier = threading.Barrier(len(sample))
            counts.clear()
            jobs = [pool.submit(handle, r, barrier) for r in sample]
            results, pending = zip(*(f.result() for f in jobs))
            times = sorted(r["ms"] for r in results)
            elapsed = max(r["end"] for r in results) - min(r["start"] for r in results)
            stats = dict(phase=phase, n=len(times), encodes=counts["encodes"],
                         p50=times[(len(times)-1)//2], p95=times[(95*len(times)-1)//100],
                         rps=len(times)/elapsed, cache=Counter(r["cache"] for r in results),
                         correct=sum(r["correct"] for r in results))
            print(stats, flush=True)
            for r in results:
                print(json.dumps(dict(r, phase=phase, wave=len(summary))), file=stream)
            summary.append(stats)
            for tasks in pending:
                if tasks.tasks:
                    asyncio.run(tasks())
        with (output / "summary.json").open("x") as f:
            json.dump(dict(phases=summary, metrics=routes.metrics_recorder.snapshot()), f, indent=2)
        if connection._conn is not None:
            connection._conn.close()
            connection._conn = None
        if hasattr(routes.tuner, "store"):
            routes.tuner.store.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("eval/results/load_01/observations.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.source, args.output.resolve())
