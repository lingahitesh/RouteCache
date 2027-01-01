"""Single-worker loopback burst test. Run in a fresh process with --live and --output NEW_DIR."""

import argparse
import asyncio
import json
import math
import os
import socket
import sqlite3
import sys
import time
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import httpx
import uvicorn

from eval.baselines.live import AttemptBudget

CHAT = "/v1/chat/completions"
PROBES = 3  # readiness before and after, then metrics
TOTAL_LIMIT = 200


def workload():
    capitals = [("India", "New Delhi"), ("Japan", "Tokyo"), ("France", "Paris"),
                ("Nepal", "Kathmandu"), ("Italy", "Rome")]

    def item(i, kind):
        if i < len(capitals):
            country, expected = capitals[i]
            system = f"The country is {country}. Answer with the city name only."
            query = "What is the capital of the specified country?"
        else:
            system = "Give only the decimal integer, without punctuation."
            query = f"What is {i + 96} plus 12?"
            if kind == "paraphrase":
                query = f"What is the sum of {i + 96} and 12?"
            expected = str(i + 108)
        return dict(key=i, kind=kind, system=system, query=query, expected=expected)

    def repeats(n):
        return [item(i, "repeat") for i in range(n)]

    mixed = [item(i + offset, kind) for i in range(5)
             for offset, kind in [(0, "repeat"), (5, "paraphrase"), (50, "new")]]
    return [("cold_50", 50, [item(i, "new") for i in range(50)]),
            ("serial", 1, repeats(5)), ("warm_10", 10, repeats(10)),
            ("warm_50", 50, repeats(50)), ("mixed_15", 15, mixed)]


class Ledger(AttemptBudget):
    """Reserve before sending, even when the connection fails or times out."""

    def __init__(self, limit, stream):
        super().__init__(limit)
        self.stream = stream
        self.phase = None

    def reserve(self, tier):
        event = super().reserve(tier)
        with self.lock:
            event.update(phase=self.phase, start=time.perf_counter())
            print(json.dumps(event), file=self.stream, flush=True)
        return event


class TimedTransport(httpx.BaseTransport):
    def __init__(self, ledger, tier):
        self.ledger = ledger
        self.tier = tier
        self.inner = httpx.HTTPTransport(retries=0)

    def handle_request(self, request):
        event = self.ledger.reserve(self.tier)
        try:
            response = self.inner.handle_request(request)
            event["status"] = response.status_code
            response.read()
            return response
        except Exception as exc:
            event["error"] = type(exc).__name__
            raise
        finally:
            event["end"] = time.perf_counter()

    def close(self):
        self.inner.close()


class Observe:
    """Track overlap up to response delivery separately from background audits."""

    def __init__(self, app):
        self.app = app
        self.active = self.peak = self.running = 0

    async def __call__(self, scope, receive, send):
        if scope.get("path") != CHAT:
            return await self.app(scope, receive, send)
        self.running += 1
        self.active += 1
        self.peak = max(self.peak, self.active)
        done = False

        async def forward(message):
            nonlocal done
            await send(message)
            if message["type"] == "http.response.body" and not message.get("more_body"):
                self.active -= 1
                done = True

        try:
            await self.app(scope, receive, forward)
        finally:
            if not done:
                self.active -= 1
            self.running -= 1


async def request(client, gate, item):
    payload = {"messages": [{"role": "system", "content": item["system"]},
                            {"role": "user", "content": item["query"]}], "temperature": 0}
    await gate.wait()
    start = time.perf_counter()
    row = dict(item, status=None, correct=False)
    try:
        response = await client.post(CHAT, json=payload)
        row["status"] = response.status_code
        response.raise_for_status()
        body = response.json()
        answer = body["choices"][0]["message"]["content"]
        row.update(id=body["id"], answer=answer, meta=body["x_routecache"],
                   correct=answer.strip().casefold() == item["expected"].casefold())
    except Exception as exc:
        row["error"] = type(exc).__name__
    row["client_ms"] = (time.perf_counter() - start) * 1000
    return row


def summarize(rows, elapsed, peak, attempts):
    times = sorted(r["client_ms"] for r in rows)
    edges = sorted((a[k], delta) for a in attempts for k, delta in (("start", 1), ("end", -1))
                   if k in a)
    current = max_active = 0
    for _, delta in edges:
        current += delta
        max_active = max(current, max_active)
    ok = [r for r in rows if "error" not in r]
    return dict(requests=len(rows), success=len(ok), correct=sum(r["correct"] for r in rows),
                server_peak=peak, provider_peak=max_active, provider_attempts=len(attempts),
                status=Counter(str(r["status"]) for r in rows),
                routes=Counter(r["meta"]["route"] for r in ok),
                cache=Counter(r["meta"]["cache"] for r in ok),
                seconds=elapsed, success_per_second=len(ok) / elapsed,
                **{f"p{p}_ms": times[math.ceil(p * len(times) / 100) - 1] for p in (50, 95, 99, 100)})


async def exercise(client, observed, ledger, phases, out):
    ready = await client.get("/ready")
    ready.raise_for_status()
    report = {"ready_before": ready.json(), "phases": {}}
    all_rows = []
    with (out / "observations.jsonl").open("x", encoding="utf-8") as stream:
        for name, width, items in phases:
            observed.peak = 0
            ledger.phase = name
            rows = []
            start = time.perf_counter()
            for offset in range(0, len(items), width):
                gate = asyncio.Event()
                tasks = [asyncio.create_task(request(client, gate, item))
                         for item in items[offset:offset + width]]
                await asyncio.sleep(0)
                gate.set()
                rows.extend(await asyncio.gather(*tasks))
            elapsed = time.perf_counter() - start
            for row in rows:
                print(json.dumps({"phase": name, **row}), file=stream, flush=True)
            all_rows.extend(rows)
            async with asyncio.timeout(120):
                while observed.running or any("end" not in a for a in ledger.attempts):
                    await asyncio.sleep(0.02)
            attempts = [a for a in ledger.attempts if a["phase"] == name]
            stats = summarize(rows, elapsed, observed.peak, attempts)
            report["phases"][name] = {"scheduled": width, **stats}
            print(name, stats, flush=True)
    response = await client.get("/ready")
    report["ready_status_after"] = response.status_code
    report["ready_after"] = response.json()
    response = await client.get("/metrics")
    response.raise_for_status()
    report["metrics"] = response.json()
    report["local_requests"] = len(all_rows) + PROBES
    report["provider_attempts"] = len(ledger.attempts)
    report["provider_limit"] = ledger.limit
    ids = [r["id"] for r in all_rows if "id" in r]
    with ExitStack() as stack:
        db = sqlite3.connect((out / "isolated.db").as_uri() + "?mode=ro", uri=True)
        stack.callback(db.close)
        db_ids = [r[0] for r in db.execute("SELECT request_id FROM request_logs")]
        log_ids = [json.loads(line)["request_id"] for line in (out / "requests.jsonl").read_text().splitlines()]
        report["integrity"] = dict(sqlite=db.execute("PRAGMA quick_check").fetchone()[0],
                                   unique_ids=len(set(ids)), db_rows=len(db_ids), log_rows=len(log_ids),
                                   ids_match=Counter(ids) == Counter(db_ids) == Counter(log_ids),
                                   entries=db.execute("SELECT count(*) FROM cache_entries").fetchone()[0])
    return report


async def serve(app, ledger, phases, out):
    observed = Observe(app)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        server = uvicorn.Server(uvicorn.Config(observed, interface="asgi3", lifespan="on",
                                               access_log=False, log_level="warning", timeout_keep_alive=60))
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            while not server.started:
                if task.done():
                    await task
                    raise RuntimeError("Server startup failed")
                await asyncio.sleep(0.05)
            limits = httpx.Limits(max_connections=60, max_keepalive_connections=60, keepalive_expiry=60)
            async with httpx.AsyncClient(base_url=url, trust_env=False, timeout=120, limits=limits) as client:
                return await exercise(client, observed, ledger, phases, out)
        finally:
            server.should_exit = True
            await task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--live", action="store_true", required=True)
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", ROUTECACHE_REPLAY="0")
    from config.config import load_config
    from app.db import connection
    from app.adapters.adapters import ResponseDiskCache

    cfg = load_config()
    if "app.api.routes" in sys.modules or connection._conn is not None:
        raise RuntimeError("Run in a fresh process with stable thresholds")
    for tier in ("small", "large"):
        if not os.getenv(cfg.models[tier].api_key_env):
            raise RuntimeError(f"Missing {tier} provider credentials")
    out = args.output.resolve()
    phases = workload()
    limit = TOTAL_LIMIT - PROBES - sum(len(items) for _, _, items in phases)
    out.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        from eval.fixed_policy import freeze_thresholds
        freeze_thresholds(stack, cfg)
        ledger = Ledger(limit, stack.enter_context((out / "reserved.jsonl").open("x")))
        stack.enter_context(patch.object(cfg.logging, "db_path", str(out / "isolated.db")))
        stack.enter_context(patch.object(cfg.logging, "json_log_path", str(out / "requests.jsonl")))
        from app.main import app
        from app.api import routes
        for tier, adapter in (("small", routes.small_adapter), ("large", routes.large_adapter)):
            inner = adapter.inner
            inner.client.close()
            inner.client = stack.enter_context(httpx.Client(
                base_url=cfg.models[tier].base_url, transport=TimedTransport(ledger, tier), timeout=60))
            inner.disk_cache = ResponseDiskCache(out / "recordings")
        started = datetime.now(timezone.utc).isoformat()
        try:
            report = asyncio.run(serve(app, ledger, phases, out))
        finally:
            with (out / "attempts.json").open("x") as stream:
                json.dump(ledger.attempts, stream, indent=2)
            if connection._conn is not None:
                connection._conn.close()
                connection._conn = None
            store = getattr(routes.tuner, "store", None)
            if hasattr(store, "close"):
                store.close()
        report.update(started=started, tuning=cfg.tuning.mode, router_threshold=cfg.router.threshold,
                      models={tier: cfg.models[tier].name for tier in ("small", "large")})
        with (out / "summary.json").open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2)
        print(report["integrity"], "Provider attempts:", report["provider_attempts"])


if __name__ == "__main__":
    main()
