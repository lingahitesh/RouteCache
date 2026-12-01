"""
Proxy workload runner used by baseline-specific configurations.

This module deliberately transports a supplied workload and records every
successful response. Baseline selection belongs to an explicit run
configuration (policy, cache mode and router mode) so runs cannot silently
claim a comparison they did not execute. Any non-2xx proxy response aborts the
run instead of biasing metrics by omission.
"""

import json
import time
from pathlib import Path
from dataclasses import dataclass
import time

import httpx


@dataclass
class BaselineResult:
    """Results from a single baseline run."""
    name: str
    total_cost_usd: float
    baseline_cost_usd: float  # always-large reference
    cost_saved_percent: float
    hit_rate: float
    wrong_hit_rate_pair: float  # NFR-3 definition (a)
    wrong_hit_rate_answer: float  # NFR-3 definition (b)
    latency_p50_ms: float
    latency_p95_ms: float
    total_requests: int

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "total_cost_usd": round(self.total_cost_usd, 6),
            "cost_saved_percent": round(self.cost_saved_percent, 2),
            "hit_rate": round(self.hit_rate, 4),
            "wrong_hit_rate_pair": round(self.wrong_hit_rate_pair, 4),
            "wrong_hit_rate_answer": round(self.wrong_hit_rate_answer, 4),
            "latency_p50_ms": round(self.latency_p50_ms, 1),
            "latency_p95_ms": round(self.latency_p95_ms, 1),
            "total_requests": self.total_requests,
        }


def run_baseline_through_proxy(
        workload: list[dict],
        proxy_url: str = "http://localhost:8000",
        override: dict | None = None,
) -> list[dict]:
    """
    Send a workload through the proxy and collect results.

    Args:
        workload: List of {"query": str, ...} from the workload generator.
        proxy_url: Base URL of the running proxy.
        override: x_routecache overrides (e.g. {"bypass_cache": True}).

    Returns:
        List of response metadata dicts.
    """
    client = httpx.Client(base_url=proxy_url, timeout=120.0)
    results = []

    for i, item in enumerate(workload):
        payload = {
            "messages": [{"role": "user", "content": item["query"]}],
            "temperature": 0.0,
        }
        if override:
            payload["x_routecache"] = override

        resp = client.post("/v1/chat/completions", json=payload)
        resp.raise_for_status()
        data = resp.json()
        results.append({
            "query": item["query"],
            "query_type": item.get("type", "unknown"),
            "answer": data["choices"][0]["message"]["content"],
            "x_routecache": data["x_routecache"],
        })

        if (i + 1) % 50 == 0:
            print(f"  [{i + 1}/{len(workload)}] processed...")

        # Rate limit mitigation: 2-second pause between requests
        # For 500-query workloads, this adds ~16 minutes total time on first run.
        # Cached responses skip LLM calls entirely, so second runs are instant.
        if i < len(workload) - 1:  # Don't sleep after last query
            time.sleep(2)

    return results