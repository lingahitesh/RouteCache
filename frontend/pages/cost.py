"""
Cost page: what the system spends, what it saves against always using the large model, and where the savings come from.

Data (all read-only):
  GET /v1/analytics/summary      total actual and baseline cost                  } most recent `analytics_window`
  GET /v1/analytics/timeseries   cumulative and per-group cost and savings        } requests (Settings)
  GET /v1/analytics/requests     one slim row per request (no query text)         } at most 5,000 of them

Baseline = what the request would have cost on the large model. A cache hit is credited with what its stored answer
cost when it was first generated; hits on older entries with no stored token usage have a baseline of $0, so they add
no savings. The page counts those hits and says so, because the savings shown are then a floor, not an exact figure.

A cost that was not recorded is shown as "—", never $0.00. Counting happens in fetch() on the worker thread; the
data-preparation functions never touch a widget and are tested alone.
"""
from __future__ import annotations

import json
import logging

from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from frontend import aggregations as agg
from frontend.common import optional, ROUTES
from frontend.formatting import NA, fmt_int, fmt_local, fmt_money, fmt_pct, fmt_pct_value, money_axis_format
from frontend.pages.base import Page, PageContext
from frontend.widgets import ElidedLabel, ChartCard, KpiCard, KpiGrid, TableCard, donut_chart, line_chart, scroll_page

log = logging.getLogger("routecache.dashboard.cost_page")

ROW_CAP = 5000                                               # the API's largest page
TOP_N = 10                                                   # rows in "Costliest requests"
CACHE_PATHS = ("cache_direct", "cache_verified")
# where savings come from: (key, label, theme colour)
SOURCES = (("cache_direct", "Cache hit, direct", "cache_direct"), ("cache_verified", "Cache hit, verified", "cache_verified"),
           ("small", "Small model", "small"))
KPI_TITLES = ("ACTUAL COST", "BASELINE COST", "SAVED", "SAVED BY CACHE", "SAVED BY SMALL MODEL", "COST PER REQUEST")


# ── rows ─────────────────────────────────────────────────────────────
def slim_rows(items: list[dict]) -> list[dict]:
    """/requests rows reduced to what this page needs."""
    return [{"timestamp": it.get("timestamp"), "route": it.get("route"), "path": it.get("path"), "model": it.get("model_used"),
             "cost": it.get("cost_usd"), "baseline": it.get("baseline_cost_usd")} for it in items or []]


def saved(r: dict) -> float:
    """Dollars this request saved against the baseline. A missing value counts as 0, like the backend's own total."""
    return (r.get("baseline") or 0.0) - (r.get("cost") or 0.0)


def source_of(r: dict) -> str:
    """cache_direct, cache_verified, small (small-model route) or other (large model and anything unknown)."""
    if r.get("path") in CACHE_PATHS:
        return r["path"]
    return "small" if r.get("route") == "small-model" else "other"


# ── savings and data gaps ────────────────────────────────────────────
def savings_by_source(rows: list[dict]) -> list[dict]:
    """Per source: requests, dollars saved, and (cache only) how many hits had no baseline to credit."""
    out = []
    for key, label, color in SOURCES:
        mine = [r for r in rows if source_of(r) == key]
        unpriced = sum(1 for r in mine if key in CACHE_PATHS and not r.get("baseline"))
        out.append({"key": key, "label": label, "color": color, "requests": len(mine),
                    "saved": sum(saved(r) for r in mine), "unpriced": unpriced})
    return out


def data_gaps(rows: list[dict]) -> dict:
    """What the cost figures cannot say: cache hits without a baseline, model calls without a recorded cost."""
    hits = [r for r in rows if r.get("path") in CACHE_PATHS]
    calls = [r for r in rows if r.get("route") in ("small-model", "large-model")]
    return {"hits": len(hits), "unpriced_hits": sum(1 for r in hits if not r.get("baseline")),
            "calls": len(calls), "unpriced_calls": sum(1 for r in calls if r.get("cost") is None)}


def gap_note(g: dict | None) -> str:
    if not g:
        return ""
    parts = []
    if g["unpriced_hits"]:
        parts.append(f"{g['unpriced_hits']:,} of {g['hits']:,} cache hits have no baseline cost (they reuse entries stored before "
                     "token usage was recorded), so they add $0 of savings and the savings shown are a floor.")
    if g["unpriced_calls"]:
        parts.append(f"{g['unpriced_calls']:,} of {g['calls']:,} model calls have no recorded cost, so actual spend may be understated.")
    return " ".join(parts)


# ── KPI cards ────────────────────────────────────────────────────────
def cost_kpis(summary: dict, by_source: list[dict] | None, gaps: dict | None) -> list[dict]:
    """Six cards in KPI_TITLES order: value, sub, tone (None|warn|good), tooltip."""
    def card(value=NA, sub="", tone=None, tip=""):
        return dict(value=value, sub=sub, tone=tone, tooltip=tip)

    n = summary.get("n") or 0
    if not n:
        return [card(sub="no requests yet") for _ in KPI_TITLES]
    cost, base, sv, pct = (summary.get(k) for k in ("cost_usd", "baseline_cost_usd", "saved_usd", "cost_saved_pct"))
    src = {s["key"]: s for s in by_source} if by_source is not None else None
    cache_saved = None if src is None else src["cache_direct"]["saved"] + src["cache_verified"]["saved"]
    hits = None if src is None else src["cache_direct"]["requests"] + src["cache_verified"]["requests"]
    cache_sub = ("needs the request rows" if src is None else
                 f"{hits:,} hits" + (f" · {gaps['unpriced_hits']:,} unpriced" if gaps and gaps["unpriced_hits"] else ""))
    return [
        card(fmt_money(cost), f"{fmt_int(n)} requests", tip="What the requests in this window actually cost: model calls only, "
             "a cache hit costs nothing."),
        card(fmt_money(base), "if every request used the large model", tip="What the same requests would have cost on the "
             "large model. Cache hits are credited with what their stored answer originally cost."),
        card(fmt_money(sv), f"{fmt_pct_value(pct)} of baseline" if pct is not None else "no baseline to compare",
             "good" if (sv or 0) > 0 else None, "Baseline minus actual cost."),
        card(fmt_money(cache_saved), cache_sub, "warn" if gaps and gaps["unpriced_hits"] else None,
             "Baseline cost of cache hits (they cost nothing). Hits on older entries without stored token usage have no "
             "baseline, so they count as $0 saved."),
        card(fmt_money(None if src is None else src["small"]["saved"]),
             NA if src is None else f"{src['small']['requests']:,} requests",
             tip="What the small model saved: the large model's cost minus what the small model cost."),
        card(fmt_money(cost / n if cost is not None else None), f"baseline {fmt_money(base / n) if base is not None else NA}",
             tip="Actual cost divided by all requests, cache hits included."),
    ]


# ── tables ───────────────────────────────────────────────────────────
def _sum(values: list) -> float | None:
    got = [v for v in values if v is not None]
    return sum(got) if got else None


def route_rows(rows: list[dict]) -> list[list[str]]:
    """Cost by route: requests, actual, baseline, saved, saved % of baseline, average actual cost per request. Total last."""
    def line(label: str, mine: list[dict]) -> list[str]:
        cost, base = _sum([r.get("cost") for r in mine]), _sum([r.get("baseline") for r in mine])
        sv = sum(saved(r) for r in mine)
        recorded = sum(1 for r in mine if r.get("cost") is not None)
        return [label, fmt_int(len(mine)), fmt_money(cost), fmt_money(base), fmt_money(sv),
                fmt_pct(sv / base) if base else NA, fmt_money(cost / recorded if recorded else None)]

    out = []
    for key in (*ROUTES, None):
        mine = [r for r in rows if (r.get("route") if r.get("route") in ROUTES else None) == key]
        if mine:
            out.append(line(ROUTES[key][0] if key else "Other route", mine))
    if out:
        out.append(line("All requests", rows))
    return out


def costliest(rows: list[dict], n: int = TOP_N) -> list[dict]:
    """The n most expensive requests (recorded cost only), each with its share of total spend."""
    priced = [r for r in rows if r.get("cost") is not None]
    total = sum(r["cost"] for r in priced)
    top = sorted(priced, key=lambda r: (r["cost"], r.get("timestamp") or ""), reverse=True)[:n]
    return [dict(r, share=(r["cost"] / total if total else None)) for r in top if r["cost"] > 0]


def costliest_rows(top: list[dict]) -> list[list[str]]:
    return [[str(i), fmt_local(r.get("timestamp")), ROUTES.get(r.get("route"), (str(r.get("route") or NA), ""))[0],
             r.get("model") or NA, fmt_money(r["cost"]), fmt_money(r.get("baseline")), fmt_pct(r.get("share"))]
            for i, r in enumerate(top, 1)]


def costliest_note(top: list[dict], rows: list[dict]) -> str:
    if len(top) < 2:
        return ""
    share = sum(r["share"] or 0 for r in top)
    return f"The {len(top)} costliest requests make up {fmt_pct(share)} of the {fmt_int(len(rows))} analysed."


# ── over time ────────────────────────────────────────────────────────
def cost_series(ts: dict | None) -> dict:
    """
    /timeseries (grouped by request count) as plotted points. x is requests processed so far (end of the group).
    saved = cumulative savings; actual / baseline = cost of each group on its own, not cumulative.
    One tip per point, in step with the points.
    """
    saved_line, actual, baseline, tips = [], [], [], []
    done = 0
    for b in (ts or {}).get("buckets", []):
        done += b["requests"]
        x = float(done)
        saved_line.append((x, b["cum_saved_usd"]))
        actual.append((x, b["cost_usd"]))
        baseline.append((x, b["baseline_cost_usd"]))
        tips.append({"where": f"requests {done - b['requests'] + 1:,}–{done:,}", "cost": b["cost_usd"], "baseline": b["baseline_cost_usd"],
                     "saved": b["saved_usd"], "cum_saved": b["cum_saved_usd"], "cum_cost": b["cum_cost_usd"]})
    return {"saved": saved_line, "actual": actual, "baseline": baseline, "tips": tips, "n_points": len(saved_line)}


def saved_tip(t: dict) -> str:
    return f"{t['where']}\nSaved so far {fmt_money(t['cum_saved'])}\nSpent so far {fmt_money(t['cum_cost'])}"


def spend_tip(t: dict) -> str:
    return f"{t['where']}\nActual {fmt_money(t['cost'])}\nBaseline {fmt_money(t['baseline'])}\nSaved {fmt_money(t['saved'])}"


# ── page ─────────────────────────────────────────────────────────────
class CostPage(Page):
    key = "cost"
    title = "Cost Analysis"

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

        self.saved_card = ChartCard("Savings over time", "Cumulative dollars saved against always using the large model", min_height=300)
        self.source_card = ChartCard("Where the savings come from", "Dollars saved by cache hits and by the small model", min_height=300)
        self.spend_card = ChartCard("Spend per group of requests", "Actual cost and baseline cost of each group on its own")
        self.route_card = TableCard("Cost by route", "What each route cost, and what it saved against the baseline",
                                    ["Route", "Requests", "Actual", "Baseline", "Saved", "Saved %", "Avg per request"],
                                    right_aligned=(1, 2, 3, 4, 5, 6), min_height=200)
        self.top_card = TableCard("Costliest requests", "The requests that cost the most in this window",
                                  ["#", "Time", "Route", "Model", "Cost", "Baseline", "Share of spend"],
                                  right_aligned=(0, 4, 5, 6), min_height=330)
        row = QHBoxLayout()
        row.setSpacing(16)
        row.addWidget(self.saved_card, 2)
        row.addWidget(self.source_card, 1)
        lay.addLayout(row)
        for card in (self.spend_card, self.route_card, self.top_card):
            lay.addWidget(card)
        lay.addStretch(1)
        self.body_layout.setContentsMargins(24, 16, 16, 8)
        self.body_layout.addWidget(scroll_page(inner))

    # ── data ────────────────────────────────────────────────────────
    def fetch(self, client, settings):
        window = settings.analytics_window
        summary = client.summary(last=window)
        out = {"window": window, "summary": summary, "rows_used": 0, "truncated": False, "rows_error": None, "ts_error": None,
               "by_source": None, "gaps": None, "route_rows": [], "top": [], "top_note": "", "series": None}
        n = summary.get("n", 0)
        if n:
            page, out["rows_error"] = optional(lambda: client.requests(limit=min(window or ROW_CAP, ROW_CAP), sort="time",
                                                                      order="desc", include_text=False))
            if page is not None:
                rows = slim_rows(page.get("items"))
                top = costliest(rows)
                out.update(rows_used=len(rows), truncated=len(rows) < n, by_source=savings_by_source(rows), gaps=data_gaps(rows),
                           route_rows=route_rows(rows), top=costliest_rows(top), top_note=costliest_note(top, rows))
            ts, out["ts_error"] = optional(lambda: client.timeseries(bucket="count", size=agg.count_bucket_size(n), last=window))
            if ts is not None:
                out["series"] = cost_series(ts)
        return out

    # ── drawing ─────────────────────────────────────────────────────
    def render(self, d) -> None:
        sig = json.dumps(d, sort_keys=True, default=str)
        if sig == self._sig:
            return                                           # nothing changed: no flicker, no wasted work
        self._sig = sig
        self.render_count += 1
        s = d["summary"]
        cut = (f"  ·  Savings by source and the tables use the most recent {d['rows_used']:,} requests (the API's page limit)."
               if d["truncated"] else "")
        self.scope.setText(agg.window_label(s, d["window"]) + cut)
        for card, k in zip(self.cards, cost_kpis(s, d["by_source"], d["gaps"])):
            card.set_data(k["value"], k["sub"], k["tone"], k["tooltip"])
        for card, draw in ((self.saved_card, self._draw_saved), (self.source_card, self._draw_source),
                           (self.spend_card, self._draw_spend), (self.route_card, self._draw_routes), (self.top_card, self._draw_top)):
            try:
                draw(d)
            except Exception as e:                           # one broken section must not blank the others
                log.exception("cost page section failed")
                card.show_empty(f"This section could not be drawn ({type(e).__name__}: {e}).")

    def _series_ok(self, card, d) -> bool:
        """True when the over-time series can be drawn; otherwise the card explains why."""
        sr = d["series"]
        if not d["summary"].get("n"):
            card.show_empty("No requests in this window yet.")
        elif d["ts_error"]:
            card.show_empty(f"Cost over time unavailable: {d['ts_error']}")
        elif not sr or sr["n_points"] < 2:
            card.show_empty("Not enough requests for a chart yet: it needs at least two groups of requests.")
        else:
            return True
        return False

    def _draw_saved(self, d) -> None:
        if self._series_ok(self.saved_card, d):
            pts = d["series"]["saved"]
            ys = [y for _, y in pts]
            self.saved_card.set_chart(line_chart(
                [{"name": "Saved so far", "color": "saved", "points": pts}], x_title="Requests processed",
                y_title="Cumulative savings (USD)", y_format=money_axis_format(max(map(abs, ys)) or 1.0),
                y_min=min(0.0, *ys), tips=d["series"]["tips"], tip_fn=saved_tip))

    def _draw_spend(self, d) -> None:
        if self._series_ok(self.spend_card, d):
            sr = d["series"]
            top = max((y for _, y in sr["baseline"] + sr["actual"]), default=0.0) or 1.0
            self.spend_card.set_chart(line_chart(
                [{"name": "Always-large baseline", "color": "baseline", "points": sr["baseline"], "dashed": True},
                 {"name": "Actual cost", "color": "actual", "points": sr["actual"]}],
                x_title="Requests processed", y_title="Cost per group (USD)", y_format=money_axis_format(top),
                fill_between=("Always-large baseline", "Actual cost", "saved", "Saved"), tips=sr["tips"], tip_fn=spend_tip))

    def _draw_source(self, d) -> None:
        if not d["summary"].get("n"):
            self.source_card.show_empty("No requests in this window yet.")
        elif d["rows_error"]:
            self.source_card.show_empty(f"Request rows unavailable: {d['rows_error']}")
        else:
            parts = [dict(label=s["label"], color_key=s["color"], value=max(s["saved"], 0.0)) for s in d["by_source"]]
            chart, drawn = donut_chart(parts, value_fmt=fmt_money)
            if drawn:
                self.source_card.set_chart(chart)
            else:
                self.source_card.show_empty("Nothing saved in this window yet." + (" " + gap_note(d["gaps"]) if gap_note(d["gaps"]) else ""))

    def _draw_routes(self, d) -> None:
        self.route_card.set_note("")                         # never leave a note from the previous draw behind
        if not d["summary"].get("n"):
            self.route_card.show_empty("No requests in this window yet.")
        elif d["rows_error"]:
            self.route_card.show_empty(f"Request rows unavailable: {d['rows_error']}")
        elif not d["route_rows"]:
            self.route_card.show_empty("No request rows came back for this window.")
        else:
            self.route_card.set_note(gap_note(d["gaps"]))
            self.route_card.set_rows(d["route_rows"])

    def _draw_top(self, d) -> None:
        self.top_card.set_note("")
        if not d["summary"].get("n"):
            self.top_card.show_empty("No requests in this window yet.")
        elif d["rows_error"]:
            self.top_card.show_empty(f"Request rows unavailable: {d['rows_error']}")
        elif not d["top"]:
            self.top_card.show_empty("No request in this window has a recorded cost above zero.")
        else:
            self.top_card.set_note(d["top_note"])
            self.top_card.set_rows(d["top"])