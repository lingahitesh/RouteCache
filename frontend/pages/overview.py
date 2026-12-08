"""
Overview page: the six headline numbers, cost vs baseline over time, the route mix, hit rate over time, and any
data-quality warnings found in the logs.

Data: GET /v1/analytics/summary and /timeseries for the most recent `analytics_window` requests (Settings).
The x-axis can be "Requests" (works for any traffic, including replayed evaluation runs) or "Time" (needs the
traffic to be spread over at least three time buckets; otherwise the page falls back to Requests and says so).
"""
from __future__ import annotations

import json

from PySide6.QtWidgets import QButtonGroup, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from frontend import aggregations as agg
from frontend.formatting import money_axis_format
from frontend.pages.base import Page, PageContext
from frontend.widgets import (ElidedLabel, ChartCard, KpiCard, KpiGrid, WarningList, donut_chart, line_chart, scroll_page)


class OverviewPage(Page):
    key = "overview"
    title = "Overview"

    def __init__(self, ctx: PageContext):
        super().__init__(ctx)
        self.x_mode = "count"            # "count" (requests processed) or "time"
        self.render_count = 0            # how many times the charts were actually rebuilt (for tests)
        self._sig: str | None = None

        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(0, 0, 8, 0)
        lay.setSpacing(16)

        top = QHBoxLayout()
        self.scope = ElidedLabel("", max_lines=2)
        self.scope.setProperty("role", "muted")
        top.addWidget(self.scope, 3)
        self.note = ElidedLabel("", max_lines=1)
        self.note.setProperty("role", "faint")
        top.addWidget(self.note, 2)
        cap = QLabel("X axis")
        cap.setProperty("role", "faint")
        top.addWidget(cap)
        self.btn_count, self.btn_time = QPushButton("Requests"), QPushButton("Time")
        group = QButtonGroup(self)
        group.setExclusive(True)
        for b in (self.btn_count, self.btn_time):
            b.setCheckable(True)
            b.setProperty("toggle", True)
            group.addButton(b)
            top.addWidget(b)
        self.btn_count.setChecked(True)
        self.btn_count.clicked.connect(lambda: self._set_mode("count"))
        self.btn_time.clicked.connect(lambda: self._set_mode("time"))
        lay.addLayout(top)

        self.cards = [KpiCard(t) for t in ("REQUESTS", "CACHE HIT RATE", "VERIFIED HITS", "COST SAVED",
                                           "P95 LATENCY", "VERIFIER REJECTIONS")]
        self.kpi_grid = KpiGrid(self.cards)
        lay.addWidget(self.kpi_grid)

        row2 = QHBoxLayout()
        row2.setSpacing(16)
        self.cost_card = ChartCard("Cost vs baseline", "Cumulative cost of what happened vs sending everything to the large model")
        self.mix_card = ChartCard("Where requests were answered", "Share of requests by how they were served")
        row2.addWidget(self.cost_card, 2)
        row2.addWidget(self.mix_card, 1)
        lay.addLayout(row2)

        row3 = QHBoxLayout()
        row3.setSpacing(16)
        self.hit_card = ChartCard("Hit rate over time", "Cache hits, and the share that passed the verifier")
        self.quality = WarningList()
        row3.addWidget(self.hit_card, 2)
        row3.addWidget(self.quality, 1)
        lay.addLayout(row3)
        lay.addStretch(1)
        self.body_layout.setContentsMargins(24, 16, 16, 8)
        self.body_layout.addWidget(scroll_page(inner))

    # ── data ────────────────────────────────────────────────────────
    def fetch(self, client, settings):
        window = settings.analytics_window
        summary = client.summary(last=window)
        out = {"summary": summary, "window": window, "series": None, "mode": self.x_mode, "fallback": False}
        n = summary.get("n", 0)
        if n == 0:
            return out
        mode, ts = self.x_mode, None
        if mode == "time":
            ts = client.timeseries(agg.pick_time_bucket(summary.get("first"), summary.get("last")), last=window)
            if ts["n_buckets"] < 3:                                   # too little time spread for a useful time chart
                mode, ts, out["fallback"] = "count", None, True
        if mode == "count":
            ts = client.timeseries("count", size=agg.count_bucket_size(n), last=window)
        out["mode"], out["series"] = mode, agg.series(ts, mode)
        return out

    # ── drawing ─────────────────────────────────────────────────────
    def render(self, d) -> None:
        sig = json.dumps(d, sort_keys=True, default=str)
        if sig == self._sig:
            return                                                    # nothing changed: no flicker, no wasted work
        self._sig = sig
        self.render_count += 1
        s, ser = d["summary"], d["series"]
        self.scope.setText(agg.window_label(s, d["window"]))
        self.note.setText("Not enough time spread for a time axis — showing requests." if d["fallback"] else "")
        for card, k in zip(self.cards, agg.kpis(s, d["window"])):
            card.set_data(k["value"], k["sub"], k["tone"], k["tooltip"])
        self.quality.set_warnings(agg.warnings(s))

        if s.get("n", 0) == 0:
            msg = "No requests yet. Send a query from the Live Playground or through the API and it will appear here."
            for c in (self.cost_card, self.mix_card, self.hit_card):
                c.show_empty(msg)
            return
        self._draw_mix(s)
        if not ser or ser["n_points"] < 2:
            for c in (self.cost_card, self.hit_card):
                c.show_empty("Not enough data for a chart yet — it needs at least two points.")
            return
        self._draw_cost(ser)
        self._draw_hit(ser)

    def _draw_mix(self, s) -> None:
        chart, drawn = donut_chart(agg.route_mix(s))
        if drawn:
            self.mix_card.set_chart(chart)
        else:
            self.mix_card.show_empty("No routing data in this window.")

    def _draw_cost(self, ser) -> None:
        x_kind = "time" if ser["mode"] == "time" else "value"
        top = max((y for _, y in ser["baseline"] + ser["actual"]), default=0.0) or 1.0   # no cost at all -> $0.00 ... $1.00
        self.cost_card.set_chart(line_chart(
            [{"name": "Always-large baseline", "color": "baseline", "points": ser["baseline"], "dashed": True},
             {"name": "Actual cost", "color": "actual", "points": ser["actual"]}],
            x_kind=x_kind, x_title="Time" if x_kind == "time" else "Requests processed",
            y_title="Cumulative cost (USD)", y_format=money_axis_format(top),
            fill_between=("Always-large baseline", "Actual cost", "saved", "Saved"),
            tips=ser["tips"], tip_fn=agg.cost_tip))

    def _draw_hit(self, ser) -> None:
        x_kind = "time" if ser["mode"] == "time" else "value"
        self.hit_card.set_chart(line_chart(
            [{"name": "Hit rate", "color": "cache_direct", "points": ser["hit"]},
             {"name": "Verified hit rate", "color": "cache_verified", "points": ser["verified"]}],
            x_kind=x_kind, x_title="Time" if x_kind == "time" else "Requests processed",
            y_title="% of requests", y_format="%.0f%%", y_min=0.0, y_max=100.0,
            tips=ser["tips"], tip_fn=agg.hit_tip))

    # ── interaction ─────────────────────────────────────────────────
    def _set_mode(self, mode: str) -> None:
        if mode != self.x_mode:
            self.x_mode = mode
            self.refresh(force=True)