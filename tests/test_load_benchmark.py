import asyncio
import io
import json
from concurrent.futures import ThreadPoolExecutor

from eval.load_benchmark import CHAT, PROBES, TOTAL_LIMIT, Ledger, Observe, summarize, workload


def test_schedule_and_shared_attempt_limit():
    phases = workload()
    cold = phases[0][2]
    assert len({(r["system"], r["query"]) for r in cold}) == 50
    assert [dict(r, kind="new") for r in phases[3][2]] == cold
    assert len({r["expected"] for r in cold[:5]}) == 5
    assert len({r["query"] for r in cold[:5]}) == 1
    local = sum(len(items) for _, _, items in phases) + PROBES
    assert local == 133
    stream = io.StringIO()
    ledger = Ledger(TOTAL_LIMIT - local, stream)

    def reserve(i):
        try:
            ledger.reserve("small" if i % 2 else "large")
            return True
        except RuntimeError:
            return False

    with ThreadPoolExecutor(20) as pool:
        assert sum(pool.map(reserve, range(250))) == 67
    events = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert len(events) == len(ledger.attempts) == 67
    assert {e["tier"] for e in events} == {"small", "large"}


def test_background_audits_excluded_from_peak():
    async def send(message):
        pass

    async def app(scope, receive, forward):
        await asyncio.sleep(0)
        await forward({"type": "http.response.body"})
        await asyncio.sleep(0)
        assert observed.active == 0
        assert observed.running > 0

    observed = Observe(app)

    async def run():
        await asyncio.gather(*(observed({"path": CHAT}, None, send) for _ in range(4)))

    asyncio.run(run())
    assert observed.peak == 4
    assert observed.running == observed.active == 0


def test_throughput_counts_successes_and_latency_includes_errors():
    rows = [dict(status=200, correct=True, client_ms=i, meta={"route": "cache", "cache": "hit"})
            for i in range(1, 20)]
    rows.append(dict(status=503, correct=False, client_ms=900, error="HTTPStatusError"))
    attempts = [{"start": 1, "end": 3}, {"start": 2, "end": 4}, {"start": 3, "end": 5}]
    stats = summarize(rows, 2, 4, attempts)
    assert stats["provider_peak"] == 2
    assert stats["success_per_second"] == 9.5
    assert (stats["p50_ms"], stats["p95_ms"], stats["p99_ms"]) == (10, 19, 900)
