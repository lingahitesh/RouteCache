"""
Routing page: how requests were split between the cache, the small model and the large model, how confident the
router was, and where its decisions disagree with the configured threshold.

Data (all read-only):
  GET /v1/analytics/summary      route counts and router-score statistics      } most recent `analytics_window`
  GET /v1/analytics/requests     one slim row per request (no query text)      } requests (Settings), at most 5,000
  GET /v1/analytics/thresholds   configured router threshold

The router score is the router's estimate that a query needs the large model, P(large). A request is meant to go to the
large model when the score is at or above `router.threshold` (0.40 in config.yaml). Cache hits carry a score too,
because the router runs before the cache decision; a request with no score had the router skipped (for example
`force_model`). Histograms, the timeline and the model table are computed from the rows, on the worker thread, so the
GUI thread only draws small results. If the window holds more than 5,000 requests the page says it used the latest 5,000.

The data-preparation functions never touch a widget and are tested alone.
"""
from __future__ import annotations

import json
import logging
import math

from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from frontend import aggregations as agg
from frontend.common import MODEL_ROUTES, optional, ROUTES
from frontend.formatting import NA, fmt_int, fmt_local, fmt_money, fmt_pct, plural
from frontend.pages.base import Page, PageContext
from frontend.widgets import (ElidedLabel, ChartCard, KpiCard, KpiGrid, TableCard, donut_chart, histogram_chart, line_chart,
                              scroll_page)

log = logging.getLogger("routecache.dashboard.routing_page")

ROW_CAP = 5000                                               # the API's largest page
BINS = 20                                                    # router-score histogram resolution
TIMELINE_POINTS = 30
KEEP = ("timestamp", "route", "router_score", "model_used", "cost_usd")
# route name in the logs -> (label, theme color key). Order = histogram draw order (the usual biggest first).
KPI_TITLES = ("LARGE MODEL", "SMALL MODEL", "SERVED FROM CACHE", "ROUTER SCORE (MEAN)", "ROUTER THRESHOLD", "AGAINST THE THRESHOLD")


# ── rows ─────────────────────────────────────────────────────────────
def slim_rows(items: list[dict]) -> list[dict]:
    """/requests returns newest first; keep only what this page needs and put the rows in time order."""
    return [{k: it.get(k) for k in KEEP} for it in reversed(items or [])]


def router_threshold(thr: dict | None) -> float | None:
    v = ((thr or {}).get("configured") or {}).get("router_threshold")
    return float(v) if isinstance(v, (int, float)) else None


# ── router score ─────────────────────────────────────────────────────
def score_histogram(rows: list[dict], bins: int = BINS) -> dict | None:
    """Router-score histogram with one series per route (large, cache, small, other). None if no row has a score."""
    groups: dict[str, list[int]] = {}
    for r in rows:
        s = r.get("router_score")
        if s is None:
            continue
        key = r.get("route") if r.get("route") in ROUTES else "other"
        counts = groups.setdefault(key, [0] * bins)
        counts[min(max(int(s * bins), 0), bins - 1)] += 1
    series = []
    for key in (*ROUTES, "other"):
        if key in groups:
            label, color = ROUTES.get(key, ("Other route", "faint"))
            series.append({"color": color, "label": label, "n": sum(groups[key]), "counts": groups[key]})
    if not series:
        return None
    return {"edges": [i / bins for i in range(bins + 1)], "series": series, "max_count": max(max(s["counts"]) for s in series)}


def threshold_check(rows: list[dict], threshold: float | None) -> dict | None:
    """
    Compare each model-routed request with the plain rule "score >= threshold -> large model".
    The logs do not record why a request went the other way (forced model, provider fallback, the decision engine's
    cost rule, or a different threshold at the time), so this counts disagreements and does not explain them.
    """
    if threshold is None:
        return None
    checked = small_high = large_low = unscored = 0
    for r in rows:
        if r.get("route") not in MODEL_ROUTES:
            continue
        s = r.get("router_score")
        if s is None:
            unscored += 1                                    # the router did not run, so there is nothing to compare
            continue
        checked += 1
        if r["route"] == "small-model" and s >= threshold:
            small_high += 1
        elif r["route"] == "large-model" and s < threshold:
            large_low += 1
    return {"threshold": threshold, "checked": checked, "disagree": small_high + large_low,
            "small_high": small_high, "large_low": large_low, "unscored": unscored}


def route_split(summary: dict) -> list[dict]:
    """Donut slices: cache / small / large from the summary's route counts; unrecognized routes stay visible."""
    routes = summary.get("routes") or {}
    parts = [dict(label=ROUTES[k][0], color_key=ROUTES[k][1], value=routes.get(k, 0)) for k in ("cache", "small-model", "large-model")]
    other = sum(v for k, v in routes.items() if k not in ROUTES)
    if other:
        parts.append(dict(label="Other route", color_key="faint", value=other))
    return parts


# ── KPI cards ────────────────────────────────────────────────────────
def routing_kpis(summary: dict, threshold: float | None, check: dict | None) -> list[dict]:
    """Six cards in KPI_TITLES order: value, sub, tone (None|warn), tooltip."""
    def card(value=NA, sub="", tone=None, tip=""):
        return dict(value=value, sub=sub, tone=tone, tooltip=tip)

    n = summary.get("n", 0)
    if n == 0:
        return [card(sub="no requests yet") for _ in KPI_TITLES]
    routes = summary.get("routes") or {}

    def share(route: str, tip: str) -> dict:
        k = routes.get(route, 0)
        return card(fmt_pct(k / n), f"{k:,} of {n:,} requests", tip=tip)

    rs = summary.get("router_score") or {}
    mean, std, lo, hi = rs.get("mean"), rs.get("std"), rs.get("min"), rs.get("max")
    flat = rs.get("n", 0) >= 30 and std is not None and std < 0.05            # same rule as the backend warning
    score = card(f"{mean:.3f}" if mean is not None else NA,
                 f"std {std:.3f} · range {lo:.2f}–{hi:.2f}" if None not in (mean, std, lo, hi) else "no router scores",
                 "warn" if flat else None,
                 "Average P(large needed) over requests that have a score. A standard deviation below 0.05 means the "
                 "scores barely vary, so the router cannot tell easy queries from hard ones." if flat else
                 "Average P(large needed) over requests that have a score.")
    thr = card(f"{threshold:.2f}" if threshold is not None else NA,
               "score at or above it → large model" if threshold is not None else "threshold unavailable",
               tip="router.threshold from the server's configuration, as it is now. Older requests may have run under "
                   "a different value.")
    if check is None:
        against = card(sub="needs the router threshold")
    else:
        extra = f" · {check['unscored']:,} had no score" if check["unscored"] else ""
        against = card(fmt_int(check["disagree"]), f"of {check['checked']:,} model-routed requests{extra}",
                       "warn" if check["disagree"] else None,
                       f"Requests sent to the small model although the score was at or above the threshold "
                       f"({check['small_high']:,}), or to the large model although it was below ({check['large_low']:,}). "
                       "The logs do not record why. Possible causes: a forced model (force_model skips the router, "
                       "which is also why some requests have no score), a fallback to the other model after a provider "
                       "failure, the decision engine's cost rule, or a different threshold when the request ran.")
    return [share("large-model", "Requests answered by the large model."),
            share("small-model", "Requests answered by the small model."),
            share("cache", "Requests answered from the cache, direct or verified."),
            score, thr, against]


# ── routing over time, models ────────────────────────────────────────
def timeline(rows: list[dict], points: int = TIMELINE_POINTS) -> dict:
    """Share of requests per route in consecutive equal-sized groups of requests (x = requests processed so far)."""
    size = max(1, math.ceil(len(rows) / points))
    lines = {"cache": [], "small-model": [], "large-model": []}
    tips, done = [], 0
    for i in range(0, len(rows), size):
        group = rows[i:i + size]
        counts = {k: sum(r["route"] == k for r in group) for k in lines}
        done += len(group)
        for k, c in counts.items():
            lines[k].append((float(done), 100.0 * c / len(group)))
        tips.append({"where": f"requests {i + 1:,}–{done:,}", "n": len(group), "counts": counts,
                     "from": fmt_local(group[0].get("timestamp")), "to": fmt_local(group[-1].get("timestamp"))})
    return {"lines": lines, "tips": tips, "n_points": len(tips)}


def timeline_tip(t: dict) -> str:
    c, n = t["counts"], t["n"]
    return "\n".join([t["where"], f"{t['from']} → {t['to']}",
                      f"Cache {c['cache']} ({fmt_pct(c['cache'] / n)}) · Small {c['small-model']} ({fmt_pct(c['small-model'] / n)})"
                      f" · Large {c['large-model']} ({fmt_pct(c['large-model'] / n)})"])


def model_rows(rows: list[dict]) -> list[list[str]]:
    """One table row per (route, model): requests, share, total and average cost. Most used first."""
    groups: dict[tuple, dict] = {}
    for r in rows:
        g = groups.setdefault((r.get("route"), r.get("model_used") or "(not recorded)"), {"n": 0, "cost": 0.0, "priced": 0})
        g["n"] += 1
        if r.get("cost_usd") is not None:
            g["cost"] += r["cost_usd"]
            g["priced"] += 1
    total = len(rows) or 1
    out = []
    for (route, model), g in sorted(groups.items(), key=lambda kv: (-kv[1]["n"], str(kv[0]))):
        priced = g["priced"] > 0                             # no cost recorded at all is "—", not $0
        out.append([f"{g['n']:,}", fmt_pct(g["n"] / total), fmt_money(g["cost"]) if priced else NA,
                    fmt_money(g["cost"] / g["priced"]) if priced else NA, ROUTES.get(route, (str(route), ""))[0], model])
    return out


# ── page ─────────────────────────────────────────────────────────────
class RoutingPage(Page):
    key = "routing"
    title = "Routing"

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

        self.score_card = ChartCard("Router score by route", "P(large needed) for each request, by where it was answered", min_height=300)
        self.split_card = ChartCard("Where requests went", "Share of requests by route", min_height=300)
        self.time_card = ChartCard("Routing over time", "Share of each route in consecutive groups of requests")
        self.model_card = TableCard("Models used", "Requests and cost per route and model", ["Requests", "Share", "Total cost", "Avg cost", "Route", "Model"],
                                    right_aligned=(0, 1, 2, 3), min_height=200)
        row = QHBoxLayout()
        row.setSpacing(16)
        row.addWidget(self.score_card, 2)
        row.addWidget(self.split_card, 1)
        lay.addLayout(row)
        lay.addWidget(self.time_card)
        lay.addWidget(self.model_card)
        lay.addStretch(1)
        self.body_layout.setContentsMargins(24, 16, 16, 8)
        self.body_layout.addWidget(scroll_page(inner))

    # ── data ────────────────────────────────────────────────────────
    def fetch(self, client, settings):
        window = settings.analytics_window
        summary = client.summary(last=window)
        out = {"window": window, "summary": summary, "thr": None, "thr_error": None, "check": None, "hist": None,
               "timeline": None, "models": [], "rows_used": 0, "truncated": False}
        out["thr"], out["thr_error"] = optional(lambda: client.thresholds(history=1))
        n = summary.get("n", 0)
        if n:
            page = client.requests(limit=min(window or ROW_CAP, ROW_CAP), sort="time", order="desc", include_text=False)
            rows = slim_rows(page.get("items"))
            out.update(rows_used=len(rows), truncated=len(rows) < n, hist=score_histogram(rows),
                       check=threshold_check(rows, router_threshold(out["thr"])), models=model_rows(rows),
                       timeline=timeline(rows) if rows else None)
        return out

    # ── drawing ─────────────────────────────────────────────────────
    def render(self, d) -> None:
        sig = json.dumps(d, sort_keys=True, default=str)
        if sig == self._sig:
            return                                           # nothing changed: no flicker, no wasted work
        self._sig = sig
        self.render_count += 1
        s = d["summary"]
        cut = f"  ·  Histogram, timeline and model table use the most recent {d['rows_used']:,} (the API's page limit)." if d["truncated"] else ""
        self.scope.setText(agg.window_label(s, d["window"]) + cut)
        for card, k in zip(self.cards, routing_kpis(s, router_threshold(d["thr"]), d["check"])):
            card.set_data(k["value"], k["sub"], k["tone"], k["tooltip"])
        for card, draw in ((self.score_card, self._draw_scores), (self.split_card, self._draw_split),
                           (self.time_card, self._draw_timeline), (self.model_card, self._draw_models)):
            try:
                draw(d)
            except Exception as e:                           # one broken section must not blank the others
                log.exception("routing page section failed")
                card.show_empty(f"This section could not be drawn ({type(e).__name__}: {e}).")

    def _draw_scores(self, d) -> None:
        if not d["summary"].get("n"):
            self.score_card.show_empty("No requests in this window yet.")
        elif not d["hist"]:
            self.score_card.show_empty("No request in this window has a router score.")
        else:
            thr, chk = router_threshold(d["thr"]), d["check"]
            markers = [(f"threshold {thr:.2f} (configured)", "accent", thr)] if thr is not None and 0 <= thr <= 1 else []
            sub = "P(large needed) for each request, by where it was answered."
            if chk and chk["disagree"]:
                sub += f" {plural(chk['disagree'], 'model-routed request')} went against the threshold."
            elif thr is None:
                sub += f" Threshold unavailable: {d['thr_error'] or 'not reported by the server'}."
            self.score_card.subtitle.setText(sub)
            self.score_card.set_chart(histogram_chart(d["hist"], markers, x_title="Router score  P(large needed)", tip_noun="Score"))

    def _draw_split(self, d) -> None:
        chart, drawn = donut_chart(route_split(d["summary"]))
        if drawn:
            self.split_card.set_chart(chart)
        else:
            self.split_card.show_empty("No requests in this window yet.")

    def _draw_timeline(self, d) -> None:
        tl = d["timeline"]
        if not tl or tl["n_points"] < 2:
            self.time_card.show_empty("Not enough requests for a chart yet: it needs at least two groups of requests.")
            return
        lines = [{"name": ROUTES[k][0], "color": ROUTES[k][1], "points": pts}
                 for k, pts in tl["lines"].items() if any(y for _, y in pts)] or \
                [{"name": "Large model", "color": "large", "points": tl["lines"]["large-model"]}]
        self.time_card.set_chart(line_chart(lines, x_title="Requests processed", y_title="% of requests", y_format="%.0f%%",
                                            y_min=0.0, y_max=100.0, tips=tl["tips"], tip_fn=timeline_tip))

    def _draw_models(self, d) -> None:
        if d["models"]:
            self.model_card.set_rows(d["models"])
        else:
            self.model_card.show_empty("No requests in this window yet.")