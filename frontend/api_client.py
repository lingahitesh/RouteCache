"""
RouteCache API client — the ONLY module in the dashboard that speaks HTTP.

Everything the UI needs goes through `RouteCacheClient`:
    probe()                       never raises; connection state for the status light
    health() / metrics()          existing backend endpoints
    meta() summary() timeseries() distributions() requests() request_detail() cache() thresholds()
                                  the read-only /v1/analytics/* endpoints
    chat()                        POST /v1/chat/completions -> ChatResult (Live Playground)
    RequestFeed                   incremental live feed of new request-log rows

Errors are typed (ApiError and subclasses) and every one has .user_message(), so the UI can show
a plain-English explanation instead of a traceback.

Self-check:  python -m frontend.api_client [--url http://127.0.0.1:8000] [--chat "your query"]
Dependencies: requests (no Qt imports here, so it is usable from scripts and tests).
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Iterable

import requests

DEFAULT_URL = "http://127.0.0.1:8000"
MAX_CONTENT_CHARS = 20_000          # mirrors ChatMessage.content max_length in app/api/models.py
MAX_MESSAGES = 100


# ── errors ───────────────────────────────────────────────────────────
class ApiError(Exception):
    """The backend answered with an error, or could not be reached."""

    def __init__(self, message: str, status: int | None = None, kind: str = "error", url: str = ""):
        super().__init__(message)
        self.message, self.status, self.kind, self.url = message, status, kind, url

    def user_message(self) -> str:
        return self.message


class BackendUnreachable(ApiError):
    def user_message(self) -> str:
        return (f"Cannot reach RouteCache at {self.url or 'the configured address'}. "
                "Start the server (uvicorn app.main:app --port 8000) and check the address in Settings.")


class BackendTimeout(ApiError):
    def user_message(self) -> str:
        return "RouteCache did not answer in time. It may be busy loading models or waiting on a provider."


class AnalyticsUnavailable(ApiError):
    def user_message(self) -> str:
        return ("The server is running but has no analytics endpoints. Add the analytics router to "
                "app/main.py (see INTEGRATION.md, Stage 1) and restart the server.")


def _error_text(resp: requests.Response) -> tuple[str, str]:
    """Pull a readable (message, kind) out of the backend's error shapes."""
    try:
        body = resp.json()
    except ValueError:
        return (resp.text[:300] or resp.reason or "Unknown error"), "error"
    detail = body.get("detail", body) if isinstance(body, dict) else body
    if isinstance(detail, dict) and isinstance(detail.get("error"), dict):       # RouteCache style
        e = detail["error"]
        return e.get("message", "Unknown error"), e.get("type", "error")
    if isinstance(detail, list):                                                  # pydantic 422
        parts = []
        for d in detail[:3]:
            loc = ".".join(str(x) for x in d.get("loc", []) if x != "body")
            parts.append(f"{loc}: {d.get('msg', 'invalid')}" if loc else d.get("msg", "invalid"))
        return "Invalid request — " + "; ".join(parts), "validation_error"
    if isinstance(detail, str):
        return detail, "error"
    return str(detail)[:300], "error"


# ── result types ─────────────────────────────────────────────────────
@dataclass
class HealthStatus:
    state: str                       # "online" | "degraded" | "offline"
    detail: str
    latency_ms: float | None = None
    cache: str | None = None         # enabled | empty | disabled
    models: list[str] = field(default_factory=list)
    component_errors: Any = None
    analytics_available: bool | None = None      # None = unknown (server offline)
    checked_at: float = field(default_factory=time.time)

    @property
    def ok(self) -> bool:
        return self.state in ("online", "degraded")


@dataclass
class ChatResult:
    request_id: str
    answer: str
    finish_reason: str
    meta: dict                      # the x_routecache block, untouched
    client_latency_ms: float        # wall-clock time as the client saw it, including network

    def _m(self, *path, default=None):
        cur: Any = self.meta
        for p in path:
            cur = cur.get(p) if isinstance(cur, dict) else None
            if cur is None:
                return default
        return cur

    @property
    def cache_status(self) -> str: return self._m("cache", default="unknown")
    @property
    def zone(self) -> str | None: return self._m("zone")
    @property
    def similarity(self) -> float | None: return self._m("similarity")
    @property
    def decision(self) -> str | None: return self._m("decision")
    @property
    def route(self) -> str | None: return self._m("route")
    @property
    def router_score(self) -> float | None: return self._m("router_score")
    @property
    def risk_flags(self) -> list[str]: return self._m("risk_flags", default=[])
    @property
    def thresholds(self) -> dict | None: return self._m("thresholds")
    @property
    def verifier_verdict(self) -> str | None: return self._m("verifier", "verdict")
    @property
    def verifier_score(self) -> float | None: return self._m("verifier", "score")
    @property
    def cost_usd(self) -> float: return self._m("cost_usd", default=0.0)
    @property
    def baseline_cost_usd(self) -> float: return self._m("baseline_cost_usd", default=0.0)
    @property
    def saved_usd(self) -> float: return self.baseline_cost_usd - self.cost_usd
    @property
    def latency_ms(self) -> dict: return self._m("latency_ms", default={})
    @property
    def server_latency_ms(self) -> float | None: return self._m("latency_ms", "total")


# ── client ───────────────────────────────────────────────────────────
class RouteCacheClient:
    def __init__(self, base_url: str = DEFAULT_URL, timeout: float = 10.0,
                 chat_timeout: float = 90.0, retries: int = 1):
        self.timeout, self.chat_timeout, self.retries = timeout, chat_timeout, retries
        self._tls = threading.local()            # one Session per thread: safe to call from Qt workers
        self.set_base_url(base_url)

    # -- configuration
    def set_base_url(self, url: str) -> None:
        url = (url or DEFAULT_URL).strip().rstrip("/")
        if "://" not in url:
            url = "http://" + url
        self.base_url = url

    def _session(self) -> requests.Session:
        s = getattr(self._tls, "session", None)
        if s is None:
            s = self._tls.session = requests.Session()
            s.headers.update({"Accept": "application/json", "User-Agent": "RouteCache-Dashboard/1.0"})
        return s

    # -- transport
    def _request(self, method: str, path: str, params: dict | None = None, body: dict | None = None,
                 timeout: float | None = None, retry: bool | None = None) -> Any:
        url = self.base_url + path
        params = {k: v for k, v in (params or {}).items() if v is not None}
        attempts = 1 + (self.retries if (retry if retry is not None else method == "GET") else 0)
        last: Exception | None = None
        err: ApiError = ApiError("Request failed", kind="transport", url=url)   # local, so threads never share it
        for n in range(attempts):
            try:
                resp = self._session().request(method, url, params=params or None, json=body,
                                               timeout=timeout or self.timeout)
                break
            except requests.exceptions.Timeout as e:
                last, err = e, BackendTimeout("Request timed out", kind="timeout", url=self.base_url)
            except requests.exceptions.ConnectionError as e:
                last, err = e, BackendUnreachable("Connection refused", kind="unreachable", url=self.base_url)
            except requests.exceptions.RequestException as e:
                raise ApiError(f"Request failed: {e}", kind="transport", url=url) from e
            if n + 1 < attempts:
                time.sleep(0.3 * (n + 1))
        else:
            raise err from last

        if resp.status_code >= 400:
            msg, kind = _error_text(resp)
            if resp.status_code == 404 and path.startswith("/v1/analytics") and msg == "Not Found":
                raise AnalyticsUnavailable("Analytics endpoints not found", 404, "analytics_missing", url)
            raise ApiError(msg, resp.status_code, kind, url)
        try:
            return resp.json()
        except ValueError as e:
            raise ApiError("The server returned a non-JSON response", resp.status_code, "bad_response", url) from e

    def _get(self, path: str, /, **params) -> Any:       # positional-only: `path` is also an analytics filter name
        return self._request("GET", path, params)

    # -- connection state (never raises)
    def probe(self, timeout: float = 3.0) -> HealthStatus:
        t = time.perf_counter()
        try:
            h = self._request("GET", "/health", timeout=timeout, retry=False)
        except BackendUnreachable as e:
            return HealthStatus("offline", e.user_message())
        except BackendTimeout:
            return HealthStatus("offline", "The server did not answer the health check in time.")
        except ApiError as e:
            return HealthStatus("degraded", f"Health check failed: {e.message}", status_latency(t))
        ms = status_latency(t)
        analytics: bool | None
        try:
            self._request("GET", "/v1/analytics/meta", timeout=timeout, retry=False)
            analytics = True
        except AnalyticsUnavailable:
            analytics = False
        except ApiError:
            analytics = True                      # route exists but the database is unavailable (503, ...)
        errors = (h.get("components") or {}).get("errors")
        state = "degraded" if h.get("status") != "ok" else "online"
        detail = "All components healthy" if state == "online" else f"Degraded: {errors}"
        return HealthStatus(state, detail, ms, h.get("cache"), h.get("models", []), errors, analytics)

    # -- existing endpoints
    def health(self) -> dict: return self._get("/health")
    def metrics(self) -> dict: return self._get("/metrics")

    # -- analytics
    def meta(self) -> dict: return self._get("/v1/analytics/meta")

    def summary(self, last: int = 0, since: str | None = None, until: str | None = None) -> dict:
        return self._get("/v1/analytics/summary", last=last or None, since=since, until=until)

    def timeseries(self, bucket: str = "hour", size: int = 25, last: int = 0,
                   since: str | None = None, until: str | None = None) -> dict:
        return self._get("/v1/analytics/timeseries", bucket=bucket, size=size if bucket == "count" else None,
                         last=last or None, since=since, until=until)

    def distributions(self, bins: int = 40, last: int = 0, since: str | None = None, until: str | None = None) -> dict:
        return self._get("/v1/analytics/distributions", bins=bins, last=last or None, since=since, until=until)

    def requests(self, *, limit: int = 200, offset: int = 0, sort: str = "time", order: str = "desc",
                 after: int | None = None, route: str | None = None, zone: str | None = None,
                 path: str | None = None, verdict: str | None = None, min_similarity: float | None = None,
                 max_similarity: float | None = None, since: str | None = None, until: str | None = None,
                 q: str | None = None, include_text: bool = True, max_text: int = 200) -> dict:
        return self._get("/v1/analytics/requests", limit=limit, offset=offset, sort=sort, order=order, after=after,
                         route=route, zone=zone, path=path, verdict=verdict, min_similarity=min_similarity,
                         max_similarity=max_similarity, since=since, until=until, q=q or None,
                         include_text=str(include_text).lower(), max_text=max_text)

    def request_detail(self, request_id: str) -> dict:
        return self._get(f"/v1/analytics/requests/{requests.utils.quote(request_id, safe='')}")

    def cache(self, top: int = 10) -> dict: return self._get("/v1/analytics/cache", top=top)
    def thresholds(self, history: int = 100) -> dict: return self._get("/v1/analytics/thresholds", history=history)

    # -- chat
    def chat(self, query: str | None = None, *, messages: Iterable[dict] | None = None, system: str | None = None,
             temperature: float = 0.0, bypass_cache: bool = False, force_model: str | None = None) -> ChatResult:
        """Send one chat request. Pass `query` (single turn) or a full `messages` list (multi-turn)."""
        if messages is None:
            if not (query or "").strip():
                raise ValueError("Enter a question first.")
            messages = [{"role": "user", "content": query}]
        msgs = [{"role": m["role"], "content": m["content"]} for m in messages]
        if system and system.strip():
            msgs.insert(0, {"role": "system", "content": system})
        if not msgs or len(msgs) > MAX_MESSAGES:
            raise ValueError(f"A conversation needs between 1 and {MAX_MESSAGES} messages.")
        if msgs[-1]["role"] != "user":
            raise ValueError("The last message must be from the user.")
        for m in msgs:
            if not m["content"].strip() or len(m["content"]) > MAX_CONTENT_CHARS:
                raise ValueError(f"Each message must be 1–{MAX_CONTENT_CHARS:,} characters.")
        if not 0.0 <= temperature <= 2.0:
            raise ValueError("Temperature must be between 0 and 2.")
        if force_model not in (None, "small", "large"):
            raise ValueError("force_model must be 'small', 'large' or empty.")

        body = {"model": "auto", "messages": msgs, "temperature": temperature,
                "x_routecache": {"bypass_cache": bool(bypass_cache), "force_model": force_model}}
        t = time.perf_counter()
        data = self._request("POST", "/v1/chat/completions", body=body, timeout=self.chat_timeout, retry=False)
        ms = (time.perf_counter() - t) * 1000
        try:
            choice = data["choices"][0]
            return ChatResult(data["id"], choice["message"]["content"], choice.get("finish_reason", "stop"),
                              data.get("x_routecache") or {}, ms)
        except (KeyError, IndexError, TypeError) as e:
            raise ApiError("Unexpected response shape from /v1/chat/completions", kind="bad_response") from e


def status_latency(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 1)


# ── live feed ────────────────────────────────────────────────────────
class RequestFeed:
    """
    Incremental view of the request log for live charts.

        feed = RequestFeed(client, backfill=500)
        rows = feed.poll()      # first call: the most recent `backfill` rows, oldest first
        rows = feed.poll()      # later calls: only rows added since the previous call

    If the database is replaced by a smaller one (restore / reset), the feed notices and starts over.
    """

    def __init__(self, client: RouteCacheClient, backfill: int = 500, page: int = 500, **filters):
        self.client, self.backfill, self.page, self.filters = client, backfill, page, filters
        self.reset()

    def reset(self) -> None:
        self.cursor: int | None = None
        self._total = 0

    def poll(self) -> list[dict]:
        if self.cursor is None:
            r = self.client.requests(limit=self.backfill, sort="time", order="desc", **self.filters)
            rows = list(reversed(r["items"]))
            self.cursor = max((x["cursor"] for x in rows), default=0)
            self._total = r["total_matching"]
            return rows
        out: list[dict] = []
        while True:
            r = self.client.requests(limit=self.page, after=self.cursor, **self.filters)
            if r["total_matching"] < self._total:            # database shrank: start over
                self.reset()
                return self.poll()
            out += r["items"]
            self._total = r["total_matching"]
            self.cursor = r["cursor"] if r["items"] else self.cursor
            if len(r["items"]) < self.page:
                return out


# ── self-check ───────────────────────────────────────────────────────
_REQUIRED = {
    "meta": ["requests", "first_timestamp", "last_timestamp", "has_verifier_ran"],
    "summary": ["n", "warnings"],
    "timeseries": ["buckets", "n_buckets"],
    "distributions": ["similarity_by_zone", "router_score", "latency_total_ms"],
    "requests": ["items", "total_matching", "cursor"],
    "cache": ["entries", "by_source_model", "top_reused"],
    "thresholds": ["configured", "history_available", "effective_in_logs"],
}


def _check(name: str, fn, required: list[str] | None = None) -> tuple[str, str, float, str, Any]:
    t = time.perf_counter()
    try:
        data = fn()
        ms = (time.perf_counter() - t) * 1000
        missing = [k for k in (required or []) if not isinstance(data, dict) or k not in data]
        if missing:
            return name, "FAIL", ms, f"missing keys: {', '.join(missing)}", data
        return name, "PASS", ms, "", data
    except ApiError as e:
        return name, "FAIL", (time.perf_counter() - t) * 1000, f"{e.status or ''} {e.user_message()}".strip(), None
    except Exception as e:                                   # a self-check must report, not crash
        return name, "FAIL", (time.perf_counter() - t) * 1000, f"{type(e).__name__}: {e}", None


def self_check(client: RouteCacheClient, chat_query: str | None = None) -> int:
    rows: list[tuple] = []
    h = client.probe()
    rows.append(("probe /health", "PASS" if h.ok else "FAIL", h.latency_ms or 0.0, f"{h.state}: {h.detail}", h))
    if not h.ok:
        _print_rows(rows, client)
        return 1
    rows.append(("analytics routes", "PASS" if h.analytics_available else "FAIL", 0.0,
                 "" if h.analytics_available else AnalyticsUnavailable("").user_message(), None))
    rows.append(_check("GET /metrics", client.metrics, ["total_requests"]))
    if not h.analytics_available:
        for n in ("analytics/meta", "analytics/summary", "analytics/timeseries", "analytics/distributions",
                  "analytics/requests", "analytics/requests/{id}", "analytics/cache", "analytics/thresholds",
                  "live feed (backfill + poll)"):
            rows.append((n, "SKIP", 0.0, "analytics routes missing", None))
        rows.append(_check("POST /v1/chat/completions", lambda: _chat_dict(client.chat(chat_query)), ["answer"]) if chat_query
                    else ("POST /v1/chat/completions", "SKIP", 0.0, "not run; use --chat \"query\"", None))
        _print_rows(rows, client)
        return 1
    rows.append(_check("analytics/meta", client.meta, _REQUIRED["meta"]))
    rows.append(_check("analytics/summary", lambda: client.summary(last=200), _REQUIRED["summary"]))
    rows.append(_check("analytics/timeseries", lambda: client.timeseries("count", size=25), _REQUIRED["timeseries"]))
    rows.append(_check("analytics/distributions", client.distributions, _REQUIRED["distributions"]))
    page = _check("analytics/requests", lambda: client.requests(limit=5), _REQUIRED["requests"])
    rows.append(page)
    items = (page[4] or {}).get("items") or []
    if items:
        rows.append(_check("analytics/requests/{id}", lambda: client.request_detail(items[0]["request_id"]),
                           ["request_id", "path", "latency_ms"]))
    else:
        rows.append(("analytics/requests/{id}", "SKIP", 0.0, "no requests logged yet", None))
    rows.append(_check("analytics/cache", client.cache, _REQUIRED["cache"]))
    rows.append(_check("analytics/thresholds", client.thresholds, _REQUIRED["thresholds"]))

    def feed_test():
        f = RequestFeed(client, backfill=20)
        first = f.poll()
        again = f.poll()
        return {"backfill": len(first), "new_after_backfill": len(again)}
    rows.append(_check("live feed (backfill + poll)", feed_test, ["backfill"]))
    if chat_query:
        rows.append(_check("POST /v1/chat/completions", lambda: _chat_dict(client.chat(chat_query)), ["answer"]))
    else:
        rows.append(("POST /v1/chat/completions", "SKIP", 0.0, "not run (it can cost a model call); use --chat \"query\"", None))
    _print_rows(rows, client)
    return 1 if any(r[1] == "FAIL" for r in rows) else 0


def _chat_dict(r: ChatResult) -> dict:
    return {"answer": r.answer[:60], "cache": r.cache_status, "route": r.route, "cost_usd": r.cost_usd}


def _print_rows(rows: list[tuple], client: RouteCacheClient) -> None:
    print(f"\nRouteCache integration check — {client.base_url}\n" + "-" * 78)
    for name, status, ms, note, _ in rows:
        print(f"{status:5s} {name:32s} {ms:8.0f} ms  {note}")
    fails = sum(r[1] == "FAIL" for r in rows)
    print("-" * 78 + f"\n{len(rows) - fails}/{len(rows)} OK" + (f", {fails} FAILED" if fails else "") + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check that the RouteCache backend supports the dashboard.")
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--chat", metavar="QUERY", help="also send one real chat request (may cost a model call)")
    a = ap.parse_args(argv)
    return self_check(RouteCacheClient(a.url), a.chat)


if __name__ == "__main__":
    sys.exit(main())