"""Local closed-loop HTTP test. A separate client process keeps one request per connection in flight."""

import argparse
import asyncio
import json
import math
import os
import socket
import sys
import time
from collections import Counter
from contextlib import AsyncExitStack, ExitStack
from pathlib import Path
from unittest.mock import patch

import httpx
import uvicorn

CHAT = "/v1/chat/completions"
WARMUP = 5


class Monitor:
    """Track HTTP requests between application entry and the final body, including queues."""

    def __init__(self, app):
        self.app = app
        self.events = []

    async def __call__(self, scope, receive, send):
        if scope.get("path") != CHAT:
            return await self.app(scope, receive, send)
        self.events.append((time.perf_counter(), 1))
        done = False

        async def forward(message):
            nonlocal done
            await send(message)
            if message["type"] == "http.response.body" and not message.get("more_body"):
                self.events.append((time.perf_counter(), -1))
                done = True

        try:
            await self.app(scope, receive, forward)
        finally:
            if not done:
                self.events.append((time.perf_counter(), -1))


def overlap(events, start, stop):
    """Integrate the exact step function over the measurement interval."""
    active = 0
    last = start
    durations = Counter()
    for now, delta in events:
        if now >= stop:
            break
        if now > last:
            durations[active] += now - last
            last = now
        active += delta
    durations[active] += stop - last
    return dict(minimum=min(durations), peak=max(durations),
                mean=sum(n*t for n, t in durations.items()) / (stop-start),
                seconds_at_least_50=sum(t for n, t in durations.items() if n >= 50),
                seconds_by_concurrency=durations)


def payload(number):
    return {"messages": [{"role": "user", "content": f"What is {number} plus 12?"}]}


def request_number(phase, i, j, width):
    fresh = phase == "cold" or (phase == "mixed" and (i+j) % 2 == 0)
    return (10000 + j*width+i if fresh else 101 + i % 50), fresh


async def drive(port, width, duration, phase, dedicated):
    url = f"http://127.0.0.1:{port}"
    rows = []
    limits = httpx.Limits(max_connections=width, max_keepalive_connections=width, keepalive_expiry=60)
    async with AsyncExitStack() as stack:
        clients = [await stack.enter_async_context(
            httpx.AsyncClient(base_url=url, limits=limits, timeout=90, trust_env=False)
        ) for _ in range(width if dedicated else 1)]
        start = time.perf_counter() + WARMUP
        stop = start + duration

        async def worker(i):
            client = clients[i % len(clients)]
            j = 0
            while time.perf_counter() < stop:
                n, fresh = request_number(phase, i, j, width)
                before = time.perf_counter()
                row = {"start": before, "fresh": fresh, "ok": False}
                try:
                    response = await client.post(CHAT, json=payload(n))
                    row["status"] = response.status_code
                    data = response.json()
                    row["cache"] = data["x_routecache"]["cache"]
                    row["ok"] = (response.is_success and
                                 data["choices"][0]["message"]["content"].strip() == str(n+12))
                except Exception as exc:
                    row["error"] = type(exc).__name__
                row["end"] = time.perf_counter()
                rows.append(row)
                j += 1

        await asyncio.gather(*(worker(i) for i in range(width)))
    print(json.dumps(dict(start=start, stop=stop, rows=rows)))


async def measure(port, monitor, output, name, clients, seconds, dedicated):
    monitor.events.clear()
    args = [sys.executable, "-B", str(Path(__file__).resolve()), "--client", str(port),
            "--seconds", str(seconds), "--clients", str(clients)]
    args.extend(["--phase", name])
    if dedicated:
        args.append("--dedicated")
    child = await asyncio.create_subprocess_exec(*args, stdout=asyncio.subprocess.PIPE)
    stdout, _ = await child.communicate()
    if child.returncode:
        raise RuntimeError(f"Load generator failed with code {child.returncode}")
    raw = json.loads(stdout)
    start, stop, rows = raw["start"], raw["stop"], raw["rows"]
    raw["server_events"] = monitor.events
    with (output / (name+".json")).open("x") as stream:
        json.dump(raw, stream)
    window = [r for r in rows if start <= r["end"] < stop]
    times = sorted(1000*(r["end"]-r["start"]) for r in window)
    if not times or len(monitor.events) != 2*len(rows):
        raise RuntimeError("Check raw responses and server interval coverage")
    stats = dict(clients=clients, seconds=seconds, total_including_ramp_and_drain=len(rows),
                 all_errors=sum(not r["ok"] for r in rows), completions=len(window),
                 correct=sum(r["ok"] for r in window), cache=Counter(r.get("cache") for r in window),
                 fresh=sum(r["fresh"] for r in window), rps=sum(r["ok"] for r in window)/seconds,
                 p50_ms=times[math.ceil(len(times)*.5)-1], p95_ms=times[math.ceil(len(times)*.95)-1],
                 **overlap(monitor.events, start, stop))
    print(name, {k:v for k,v in stats.items() if k != "seconds_by_concurrency"}, flush=True)
    return stats


async def run(output, seconds, provider_ms, mixed_only, cold_only, dedicated):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHON_DOTENV_DISABLED="1")
    from config.config import load_config
    from app.adapters.adapters import ProviderResponse
    from app.db import connection
    cfg = load_config()
    if cfg.tuning.mode == "off" or connection._conn is not None or "app.api.routes" in sys.modules:
        raise RuntimeError("Requires a fresh shadow process")
    output.mkdir(exist_ok=False, parents=True)

    def local_model(messages, temperature):
        value = int(messages[-1]["content"].split()[2])
        time.sleep(provider_ms / 1000)
        return ProviderResponse(str(value+12), 0, 0, 0, provider_ms, "local")

    with ExitStack() as stack:
        from eval.fixed_policy import freeze_thresholds
        freeze_thresholds(stack, cfg)
        stack.enter_context(patch.object(cfg.logging, "db_path", str(output/"isolated.db")))
        stack.enter_context(patch.object(cfg.logging, "json_log_path", str(output/"requests.jsonl")))
        from app.main import app
        from app.api import routes
        for adapter in (routes.small_adapter, routes.large_adapter):
            adapter.inner.client.close()
            stack.enter_context(patch.object(adapter.inner, "call", local_model))
        sock = stack.enter_context(socket.socket())
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        monitor = Monitor(app)
        server = uvicorn.Server(uvicorn.Config(monitor, interface="asgi3", lifespan="on",
                                               log_level="warning", access_log=False, timeout_keep_alive=60))
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            while not server.started:
                if task.done():
                    await task
                    raise RuntimeError("Startup failed")
                await asyncio.sleep(.05)
            stats = dict(mode=cfg.tuning.mode, router_threshold=cfg.router.threshold, warmup=WARMUP,
                         simulated_provider_ms=provider_ms, external_attempts=0,
                         dedicated_clients=dedicated)
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=90, trust_env=False) as client:
                (await client.get("/ready")).raise_for_status()
                if not routes.tuner.enabled or routes.tuner.mode != "shadow":
                    raise RuntimeError("Expected shadow tuner")
                for i in range(101, 151) if not cold_only else ():
                    seed = await client.post(CHAT, json=payload(i))
                    seed.raise_for_status()
                    if seed.json()["choices"][0]["message"]["content"] != str(i+12):
                        raise RuntimeError("Bad seed answer")
                phases = [("mixed", 80)] if mixed_only else [("warm", 50), ("mixed", 80)]
                if cold_only:
                    phases = [("cold", 80)]
                for name, width in phases:
                    print("Starting", name, width, flush=True)
                    stats[name] = await measure(port, monitor, output, name, width, seconds, dedicated)
                (await client.get("/ready")).raise_for_status()
        finally:
            server.should_exit = True
            await task
        stats["metrics"] = routes.metrics_recorder.snapshot()
        stats["thresholds_after"] = routes.tuner.thresholds()
        stats["applied"] = routes.tuner.store.latest_applied()
        routes.tuner.store.close()
        if connection._conn is not None:
            connection._conn.close()
            connection._conn = None
        with (output/"summary.json").open("x") as f:
            json.dump(stats, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--provider-ms", type=int, default=250)
    workload = parser.add_mutually_exclusive_group()
    workload.add_argument("--mixed-only", action="store_true")
    workload.add_argument("--cold-only", action="store_true", help="Use only new questions, without seeding")
    parser.add_argument("--dedicated", action="store_true", help="Use an independent HTTP pool per client")
    parser.add_argument("--client", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--clients", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--phase", choices=("warm", "mixed", "cold"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.seconds <= 0 or args.provider_ms <= 0:
        parser.error("Duration and provider delay must be positive")
    if args.client:
        asyncio.run(drive(args.client, args.clients, args.seconds, args.phase, args.dedicated))
    elif args.output:
        asyncio.run(run(args.output.resolve(), args.seconds, args.provider_ms, args.mixed_only,
                        args.cold_only, args.dedicated))
    else:
        parser.error("Specify a fresh --output directory")
