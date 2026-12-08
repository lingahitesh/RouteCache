"""
Performance page: how long requests take, where the time goes, and whether the timings can be trusted.

Data (all read-only):
  GET /v1/analytics/summary      per-stage and per-path latency percentiles   } most recent `analytics_window`
  GET /v1/analytics/timeseries   p50 / p95 per group of requests              } requests (Settings)
  GET /v1/analytics/requests     one slim row per request (no query text)     } at most 5,000 of them

Latencies span three orders of magnitude (a cache hit takes tens of milliseconds, a model call seconds), so the
over-time chart uses a logarithmic axis and the distribution uses fixed human-readable buckets.

Timing check: a model call that took under 10 ms but was billed is not plausible for a real provider call. The page
counts such requests and says so next to the model-path numbers, because they pull the model median far below reality.
The logs cannot say why (a timing that was not measured correctly, or a provider-side cache), so the page does not guess.

Counting happens in fetch() on the worker thread, so the GUI thread only draws small results.
The data-preparation functions never touch a widget and are tested alone.
"""
from __future__ import annotations

import json
import logging
from bisect import bisect_right

from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from frontend import aggregations as agg
from frontend.common import optional
from frontend.formatting import NA, fmt_int, fmt_ms, fmt_pct
from frontend.pages.base import Page, PageContext
from frontend.widgets import ElidedLabel, ChartCard, KpiCard, KpiGrid, TableCard, bar_chart, donut_chart, line_chart, scroll_page

log = logging.getLogger("routecache.dashboard.performance_page")

ROW_CAP = 5000                                               # the API's largest page
SUSPECT_MS = 10.0                                            # a billed model call faster than this is not plausible
BUCKET_EDGES_MS = (10, 30, 100, 300, 1000, 3000, 10000)
BUCKET_LABELS = ("<10 ms", "10–30 ms", "30–100 ms", "0.1–0.3 s", "0.3–1 s", "1–3 s", "3–10 s", "≥10 s")
CACHE_PATHS = ("cache_direct", "cache_verified")
# pipeline order: (key in /summary latency_ms, label, theme color)
STAGES = (("embed", "Embedding", "accent"), ("faiss", "Cache search (FAISS)", "cache"), ("risk", "Risk checks", "warn"),
          ("route", "Router", "violet"), ("verify", "Verifier", "good"), ("model", "Model call", "large"))
PATHS = (("cache_direct", "Cache hit, direct"), ("cache_verified", "Cache hit, verified"), ("model", "Model call"))
KPI_TITLES = ("MEDIAN LATENCY", "P95 LATENCY", "CACHE HIT (MEDIAN)", "MODEL CALL (P95)", "SLOWEST STAGE (P95)", "SUSPECT TIMINGS")


# ── rows ─────────────────────────────────────────────────────────────
def slim_rows(items: list[dict]) -> list[dict]:
    """/requests rows reduced to what this page needs: path, end-to-end and model-call time, cost, timestamp."""
    out = []
    for it in items or []:
        lat = it.get("latency_ms") or {}
        out.append({"timestamp": it.get("timestamp"), "path": it.get("path"), "total": lat.get("total"),
                    "model": lat.get("model"), "cost": it.get("cost_usd")})
    return out


def latency_buckets(rows: list[dict]) -> dict | None:
    """Counts of end-to-end latency per human-readable bucket: cache hits vs model calls (and any other path)."""
    groups: dict[str, list[int]] = {}
    for r in rows:
        if r.get("total") is None:
            continue
        key = "cache" if r.get("path") in CACHE_PATHS else "model" if r.get("path") == "model" else "other"
        groups.setdefault(key, [0] * len(BUCKET_LABELS))[bisect_right(BUCKET_EDGES_MS, r["total"])] += 1
    spec = (("cache", "Cache hit", "cache"), ("model", "Model call", "accent"), ("other", "Other path", "faint"))
    series = [{"name": name, "color": color, "values": groups[key]} for key, name, color in spec if key in groups]
    return {"categories": list(BUCKET_LABELS), "series": series} if series else None


def timing_check(rows: list[dict]) -> dict | None:
    """
    Model-path requests whose model-call time is under SUSPECT_MS although they were billed (cost > 0).
    None when no model request has a recorded model time.
    """
    timed = [r for r in rows if r.get("path") == "model" and r.get("model") is not None]
    if not timed:
        return None
    bad = [r for r in timed if r["model"] < SUSPECT_MS and (r.get("cost") or 0) > 0]
    days: dict[str, int] = {}
    for r in bad:
        day = (r.get("timestamp") or "")[:10]
        if day:
            days[day] = days.get(day, 0) + 1
    top = max(days.items(), key=lambda kv: (kv[1], kv[0])) if days else None
    return {"model_calls": len(timed), "suspect": len(bad), "threshold_ms": SUSPECT_MS, "top_day": top}


# ── KPI cards ────────────────────────────────────────────────────────
def perf_kpis(summary: dict, check: dict | None) -> list[dict]:
    """Six cards in KPI_TITLES order: value, sub, tone (None|warn), tooltip."""
    def card(value=NA, sub="", tone=None, tip=""):
        return dict(value=value, sub=sub, tone=tone, tooltip=tip)

    if not summary.get("n"):
        return [card(sub="no requests yet") for _ in KPI_TITLES]
    lat, by_path = summary.get("latency_ms") or {}, summary.get("latency_by_path_ms") or {}
    total = lat.get("total") or {}
    direct, verified, model = (by_path.get(k) or {} for k in ("cache_direct", "cache_verified", "model"))
    hit = direct if direct.get("p50") is not None else verified
    stages = [(label, (lat.get(key) or {}).get("p95")) for key, label, _ in STAGES if (lat.get(key) or {}).get("p95") is not None]
    slow = max(stages, key=lambda s: s[1]) if stages else None

    if check is None:
        suspect = card(sub="needs the request rows", tip="Counts billed model calls that recorded under 10 ms.")
    else:
        suspect = card(fmt_int(check["suspect"]), f"of {check['model_calls']:,} model calls",
                       "warn" if check["suspect"] else None,
                       "Model-path requests that were billed (cost above zero) but recorded a model-call time under "
                       f"{check['threshold_ms']:g} ms. A real provider call rarely finishes that fast, so the timing may "
                       "not have been measured correctly, or a provider-side cache answered. The logs cannot say which. "
                       "Their effect: the model-path median is far below the mean.")
    return [
        card(fmt_ms(total.get("p50")), f"mean {fmt_ms(total.get('mean'))}",
             tip="Half of all requests finish faster than this, measured from receipt to response."),
        card(fmt_ms(total.get("p95")), f"p99 {fmt_ms(total.get('p99'))} · max {fmt_ms(total.get('max'))}",
             tip="95% of requests finish faster than this; the slowest 5% are slower."),
        card(fmt_ms(hit.get("p50")), (f"direct · verified {fmt_ms(verified.get('p50'))}" if hit is direct else "verified only") if hit else "no cache hits",
             tip="Median end-to-end time of requests answered from the cache."),
        card(fmt_ms(model.get("p95")), f"median {fmt_ms(model.get('p50'))} · mean {fmt_ms(model.get('mean'))}",
             "warn" if check and check["suspect"] else None,
             "p95 of requests that went to a model. The median sits far below the mean when many calls recorded "
             "implausibly short times; see the Suspect timings card."),
        card(fmt_ms(slow[1]) if slow else NA, slow[0] if slow else "no stage timings",
             tip="The pipeline stage with the highest 95th-percentile time."),
        suspect,
    ]


# ── tables and the time-share donut ──────────────────────────────────
def path_rows(summary: dict) -> list[list[str]]:
    """Latency per path: requests, median, p95, p99, max, mean."""
    by_path = summary.get("latency_by_path_ms") or {}
    known = [k for k, _ in PATHS]
    rows = []
    for key, label in (*PATHS, *((k, k) for k in by_path if k not in known)):
        s = by_path.get(key)
        if s:
            rows.append([label, fmt_int(s.get("n")), fmt_ms(s.get("p50")), fmt_ms(s.get("p95")), fmt_ms(s.get("p99")),
                         fmt_ms(s.get("max")), fmt_ms(s.get("mean"))])
    return rows


def stage_time(summary: dict) -> list[dict]:
    """Per stage: label, color, n, stats and its share of all time spent in stages (mean x requests, summed)."""
    lat = summary.get("latency_ms") or {}
    out = []
    for key, label, color in STAGES:
        s = lat.get(key) or {}
        if s.get("n") and s.get("mean") is not None:
            out.append({"key": key, "label": label, "color": color, "stats": s, "spent": s["mean"] * s["n"]})
    total = sum(o["spent"] for o in out)
    for o in out:
        o["share"] = o["spent"] / total if total else None
    return out


def stage_rows(summary: dict) -> list[list[str]]:
    rows = []
    for o in stage_time(summary):
        s = o["stats"]
        rows.append([o["label"], fmt_int(s.get("n")), fmt_ms(s.get("p50")), fmt_ms(s.get("p95")), fmt_ms(s.get("p99")),
                     fmt_ms(s.get("max")), fmt_ms(s.get("mean")), fmt_pct(o["share"])])
    t = (summary.get("latency_ms") or {}).get("total")
    if t and t.get("n"):
        rows.append(["Total (end to end)", fmt_int(t.get("n")), fmt_ms(t.get("p50")), fmt_ms(t.get("p95")), fmt_ms(t.get("p99")),
                     fmt_ms(t.get("max")), fmt_ms(t.get("mean")), NA])
    return rows


def time_share_parts(summary: dict) -> list[dict]:
    """Donut slices: share of all stage time by stage."""
    return [dict(label=o["label"], color_key=o["color"], value=o["spent"]) for o in stage_time(summary)]


def timing_note(check: dict | None) -> str:
    if not check or not check["suspect"]:
        return ""
    n, m = check["suspect"], check["model_calls"]
    day = f" {check['top_day'][1]:,} of them are from {check['top_day'][0]} (UTC)." if check["top_day"] else ""
    return (f"Timing check: {n:,} of {m:,} model calls ({fmt_pct(n / m)}) recorded a model time under "
            f"{check['threshold_ms']:g} ms but were billed. A real provider call rarely finishes that fast, so the "
            f"model-path median is probably understated; trust the p95 and mean more.{day}")


# ── latency over time ────────────────────────────────────────────────
def latency_timeline(ts: dict | None) -> dict:
    """
    p50 and p95 per group of requests, x = requests processed so far. A group with no timing gets 0.0, which a
    logarithmic axis cannot show: the line simply skips it, and the tooltip indexes stay aligned with the groups.
    """
    lines: dict[str, list[tuple[float, float]]] = {"p50": [], "p95": []}
    tips, done = [], 0
    for b in (ts or {}).get("buckets") or []:
        first = done + 1
        done += b.get("requests") or 0
        for k in lines:
            v = b.get(f"latency_{k}_ms")
            lines[k].append((float(done), float(v) if v is not None else 0.0))
        tips.append({"where": f"requests {first:,}–{done:,}", "p50": b.get("latency_p50_ms"), "p95": b.get("latency_p95_ms")})
    return {"lines": lines, "tips": tips, "n_points": len(tips)}


def timeline_tip(t: dict) -> str:
    return f"{t['where']}\nmedian {fmt_ms(t['p50'])} · p95 {fmt_ms(t['p95'])}"


# ── page ─────────────────────────────────────────────────────────────
class PerformancePage(Page):
    key = "performance"
    title = "Performance"

    def __init__(self, ctx: PageContext):
        super().__init__(ctx)
        self.render_count = 0                                # how many times the page was actually redrawn (for tests)
        self._sig: str | None = None

        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(0, 0, 8, 0)
        lay.setSpacing(16)
        self.scope = ElidedLabel("", max_lines=2)
        self.scope.setProperty("role", "muted")
        self.scope.setWordWrap(True)
        lay.addWidget(self.scope)

        self.cards = [KpiCard(t) for t in KPI_TITLES]
        self.kpi_grid = KpiGrid(self.cards)
        lay.addWidget(self.kpi_grid)

        self.bucket_card = ChartCard("How long requests take", "Requests per end-to-end latency bucket", min_height=300)
        self.share_card = ChartCard("Where the time goes", "Share of all time spent in each pipeline stage", min_height=300)
        self.time_card = ChartCard("Latency over time", "Median and p95 per group of requests, logarithmic axis")
        self.path_card = TableCard("Latency by path", "End-to-end time by how the request was answered",
                                   ["Path", "Requests", "Median", "p95", "p99", "Max", "Mean"], right_aligned=(1, 2, 3, 4, 5, 6),
                                   min_height=190)
        self.stage_card = TableCard("Latency by stage", "Time spent in each pipeline stage, per request that ran it",
                                    ["Stage", "Requests", "Median", "p95", "p99", "Max", "Mean", "Share of time"],
                                    right_aligned=(1, 2, 3, 4, 5, 6, 7), min_height=290)
        row = QHBoxLayout()
        row.setSpacing(16)
        row.addWidget(self.bucket_card, 2)
        row.addWidget(self.share_card, 1)
        lay.addLayout(row)
        for card in (self.time_card, self.path_card, self.stage_card):
            lay.addWidget(card)
        lay.addStretch(1)
        self.body_layout.setContentsMargins(24, 16, 16, 8)
        self.body_layout.addWidget(scroll_page(inner))

    # ── data ────────────────────────────────────────────────────────
    def fetch(self, client, settings):
        window = settings.analytics_window
        summary = client.summary(last=window)
        out = {"window": window, "summary": summary, "buckets": None, "check": None, "timeline": None,
               "rows_used": 0, "truncated": False, "rows_error": None, "ts_error": None}
        n = summary.get("n", 0)
        if n:
            page, out["rows_error"] = optional(lambda: client.requests(limit=min(window or ROW_CAP, ROW_CAP), sort="time",
                                                                      order="desc", include_text=False))
            if page is not None:
                rows = slim_rows(page.get("items"))
                out.update(rows_used=len(rows), truncated=len(rows) < n, buckets=latency_buckets(rows), check=timing_check(rows))
            ts, out["ts_error"] = optional(lambda: client.timeseries(bucket="count", size=agg.count_bucket_size(n), last=window))
            if ts is not None:
                out["timeline"] = latency_timeline(ts)
        return out

    # ── drawing ─────────────────────────────────────────────────────
    def render(self, d) -> None:
        sig = json.dumps(d, sort_keys=True, default=str)
        if sig == self._sig:
            return                                           # nothing changed: no flicker, no wasted work
        self._sig = sig
        self.render_count += 1
        s = d["summary"]
        cut = f"  ·  Distribution and suspect-timing check use the most recent {d['rows_used']:,} (the API's page limit)." if d["truncated"] else ""
        self.scope.setText(agg.window_label(s, d["window"]) + cut)
        for card, k in zip(self.cards, perf_kpis(s, d["check"])):
            card.set_data(k["value"], k["sub"], k["tone"], k["tooltip"])
        for card, draw in ((self.bucket_card, self._draw_buckets), (self.share_card, self._draw_share),
                           (self.time_card, self._draw_timeline), (self.path_card, self._draw_paths),
                           (self.stage_card, self._draw_stages)):
            try:
                draw(d)
            except Exception as e:                           # one broken section must not blank the others
                log.exception("performance page section failed")
                card.show_empty(f"This section could not be drawn ({type(e).__name__}: {e}).")

    def _draw_buckets(self, d) -> None:
        if not d["summary"].get("n"):
            self.bucket_card.show_empty("No requests in this window yet.")
        elif d["rows_error"]:
            self.bucket_card.show_empty(f"Request rows unavailable: {d['rows_error']}")
        elif not d["buckets"]:
            self.bucket_card.show_empty("No request in this window has a recorded latency.")
        else:
            self.bucket_card.set_chart(bar_chart(d["buckets"]["categories"], d["buckets"]["series"], y_title="Requests"))

    def _draw_share(self, d) -> None:
        chart, drawn = donut_chart(time_share_parts(d["summary"]), value_fmt=fmt_ms)   # total time per stage, e.g. "3.70 s"
        if drawn:
            self.share_card.set_chart(chart)
        else:
            self.share_card.show_empty("No stage timings in this window yet.")

    def _draw_timeline(self, d) -> None:
        tl = d["timeline"]
        if not d["summary"].get("n"):
            self.time_card.show_empty("No requests in this window yet.")
        elif d["ts_error"]:
            self.time_card.show_empty(f"Latency over time unavailable: {d['ts_error']}")
        elif not tl or tl["n_points"] < 2:
            self.time_card.show_empty("Not enough requests for a chart yet: it needs at least two groups of requests.")
        else:
            self.time_card.set_chart(line_chart(
                [{"name": "Median", "color": "good", "points": tl["lines"]["p50"]}, {"name": "p95", "color": "warn", "points": tl["lines"]["p95"]}],
                x_title="Requests processed", y_title="Latency (ms)", y_format="%g", y_log=True, tips=tl["tips"], tip_fn=timeline_tip))

    def _draw_paths(self, d) -> None:
        self.path_card.set_note(timing_note(d["check"]))
        rows = path_rows(d["summary"])
        if rows:
            self.path_card.set_rows(rows)
        else:
            self.path_card.show_empty("No requests in this window yet.")

    def _draw_stages(self, d) -> None:
        rows = stage_rows(d["summary"])
        if rows:
            self.stage_card.set_rows(rows)
        else:
            self.stage_card.show_empty("No stage timings in this window yet.")