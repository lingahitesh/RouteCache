# !/usr/bin/env python3
"""
Upload a JSON list of queries to a running RouteCache server.

Expected input:
    ["What is Docker?", "What is an API?", ...]

Also accepts:
    {"queries": ["What is Docker?", ...]}
or a workload list:
    [{"query": "What is Docker?"}, ...]

Each query is sent as an individual POST to:
    /v1/chat/completions

Cache remains enabled. The script does not set bypass_cache or force_model.
Successful responses and RouteCache metadata are written to JSONL so the run
can be inspected and resumed later.

Run from the RouteCache project root:
    python scripts/upload_queries.py data/queries_block_01.json

Resume an interrupted run:
    python scripts/upload_queries.py data/queries_block_01.json --resume
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx


def load_queries(path: Path) -> list[str]:
    """Load a JSON array of strings, or objects containing a 'query' string."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError as exc:
        raise ValueError(f"Input file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON in {path} at line {exc.lineno}, column {exc.colno}: {exc.msg}"
        ) from exc

    if isinstance(payload, dict):
        payload = payload.get("queries")

    if not isinstance(payload, list):
        raise ValueError(
            "The JSON file must contain an array of query strings, "
            'or an object with a "queries" array.'
        )
    if not payload:
        raise ValueError("The query array is empty.")

    queries: list[str] = []
    for index, item in enumerate(payload, start=1):
        if isinstance(item, str):
            query = item.strip()
        elif isinstance(item, dict) and isinstance(item.get("query"), str):
            query = item["query"].strip()
        else:
            raise ValueError(
                f"Item {index} must be a string or an object with a string 'query' field."
            )

        if not query:
            raise ValueError(f"Query {index} is empty.")
        if len(query) > 20_000:
            raise ValueError(f"Query {index} exceeds RouteCache's 20,000-character limit.")
        queries.append(query)

    return queries


def successful_indices(output_path: Path) -> set[int]:
    """Return zero-based input indices that already have successful results."""
    completed: set[int] = set()
    if not output_path.exists():
        return completed

    with output_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                print(
                    f"Warning: ignoring malformed result line {line_number} in {output_path}",
                    file=sys.stderr,
                )
                continue
            if row.get("ok") is True and isinstance(row.get("index"), int):
                completed.add(row["index"])
    return completed


def append_jsonl(handle, record: dict[str, Any]) -> None:
    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    handle.flush()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Send each query in a JSON file to the RouteCache chat endpoint."
    )
    parser.add_argument("input", type=Path, help="JSON file containing the query array")
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8000",
        help="RouteCache base URL (default: http://127.0.0.1:8000)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=2.0,
        help="Seconds to wait between requests (default: 2; use 0 for no delay)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Per-request timeout in seconds (default: 120)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="JSONL results path (default: data/query_upload_results/<input-name>_results.jsonl)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip input indices that already have successful results in the output JSONL",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Record a failed request and continue with the remaining queries",
    )
    args = parser.parse_args()

    if args.delay < 0:
        parser.error("--delay cannot be negative")
    if args.timeout <= 0:
        parser.error("--timeout must be greater than zero")

    try:
        queries = load_queries(args.input)
    except ValueError as exc:
        print(f"Input error: {exc}", file=sys.stderr)
        return 2

    output_path = args.output or (
        Path("data") / "query_upload_results" / f"{args.input.stem}_results.jsonl"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    completed = successful_indices(output_path) if args.resume else set()
    pending = [i for i in range(len(queries)) if i not in completed]

    print(f"Loaded {len(queries)} queries from: {args.input}")
    print(f"RouteCache URL: {args.url.rstrip('/')}")
    print(f"Results file: {output_path}")
    if args.resume:
        print(f"Already completed: {len(completed)}; remaining: {len(pending)}")
    print(f"Delay between requests: {args.delay:g}s")
    if not pending:
        print("Nothing to upload; all queries already have successful results.")
        return 0

    mode = "a" if args.resume else "w"
    hits = misses = failures = 0
    started = time.perf_counter()

    try:
        with httpx.Client(
            base_url=args.url.rstrip("/"),
            timeout=httpx.Timeout(args.timeout, connect=10.0),
            headers={"Accept": "application/json", "User-Agent": "RouteCache-Query-Uploader/1.0"},
        ) as client, output_path.open(mode, encoding="utf-8") as output:
            # Fail early with a helpful message if the configured server is not reachable.
            health = client.get("/health")
            health.raise_for_status()
            print("Server health check: OK\n")

            for position, index in enumerate(pending, start=1):
                query = queries[index]
                payload = {
                    "model": "auto",
                    "messages": [{"role": "user", "content": query}],
                    "temperature": 0.0,
                    "x_routecache": {"bypass_cache": False},
                }

                try:
                    response = client.post("/v1/chat/completions", json=payload)
                    response.raise_for_status()
                    data = response.json()
                    answer = data["choices"][0]["message"]["content"]
                    meta = data.get("x_routecache") or {}

                    record = {
                        "index": index,
                        "query": query,
                        "ok": True,
                        "answer": answer,
                        "x_routecache": meta,
                    }
                    append_jsonl(output, record)

                    cache_status = str(meta.get("cache", "unknown"))
                    if cache_status in ("hit", "verified_hit"):
                        hits += 1
                        status = "HIT"
                    else:
                        misses += 1
                        status = cache_status.upper()

                    similarity = meta.get("similarity")
                    sim_text = f" similarity={similarity:.4f}" if isinstance(similarity, (int, float)) else ""
                    cost = meta.get("cost_usd")
                    cost_text = f" cost=${cost:.6f}" if isinstance(cost, (int, float)) else ""
                    print(
                        f"[{position}/{len(pending)}] query #{index + 1}: "
                        f"{status}{sim_text}{cost_text} | {query[:85]}"
                    )

                except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
                    failures += 1
                    error_text = str(exc)
                    if isinstance(exc, httpx.HTTPStatusError):
                        error_text = (
                            f"HTTP {exc.response.status_code}: "
                            f"{exc.response.text[:500]}"
                        )
                    append_jsonl(
                        output,
                        {
                            "index": index,
                            "query": query,
                            "ok": False,
                            "error": error_text,
                        },
                    )
                    print(
                        f"[{position}/{len(pending)}] FAILED query #{index + 1}: {error_text}",
                        file=sys.stderr,
                    )
                    if not args.continue_on_error:
                        print(
                            "Stopped at the first error. Fix the problem, then rerun with --resume.",
                            file=sys.stderr,
                        )
                        break

                if position < len(pending) and args.delay:
                    time.sleep(args.delay)

    except httpx.HTTPError as exc:
        print(
            f"Could not connect to RouteCache at {args.url}: {exc}\n"
            "Start the backend and check the --url value.",
            file=sys.stderr,
        )
        return 1

    elapsed = time.perf_counter() - started
    submitted = hits + misses
    print("\nRun summary")
    print(f"  Successful: {submitted}")
    print(f"  Cache hits: {hits}")
    print(f"  Non-hit responses: {misses}")
    print(f"  Failed: {failures}")
    print(f"  Elapsed: {elapsed:.1f}s")
    print(f"  Results: {output_path}")

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
