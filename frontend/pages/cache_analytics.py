"""
Cache Analytics page: how similarity scores split into SERVE / VERIFY / MISS, what the cache holds, how well its
entries are reused, and which thresholds were in force.

Data (all read-only):
  GET /v1/analytics/summary       zone counts and similarity percentiles   } most recent `analytics_window` requests
  GET /v1/analytics/distributions similarity histogram per zone            } (Settings)
  GET /v1/analytics/cache         entries, reuse, duplicates, top reused   } whole cache, not windowed
  GET /v1/analytics/thresholds    configured values, tuner history, values seen in logs   } whole log

Each section is fetched and drawn independently: if the cache or threshold endpoint fails, the request charts still
draw and the affected cards say why they are empty. A value that is unavailable is shown as "—", never as 0.

The data-preparation functions never touch a widget: they turn API JSON into plain data and are tested alone.
The shared histogram chart and table card live in frontend/widgets.py.
"""
from __future__ import annotations

import json
import logging
import math

from PySide6.QtCharts import QChart
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from frontend import aggregations as agg
from frontend import theme
from frontend.common import optional
from frontend.formatting import NA, epoch_ms, fmt_int, fmt_local, fmt_pct, plural
from frontend.pages.base import Page, PageContext
from frontend.widgets import (ElidedLabel, ChartCard, KpiCard, KpiGrid, TableCard, donut_chart, hist_tip, histogram_chart, line_chart,
                              scroll_page)

log = logging.getLogger("routecache.dashboard.cache_page")

BINS = 40                                                    # similarity histogram resolution
ZONE_LABEL = {"SERVE": "Serve (direct hit)", "VERIFY": "Verify (borderline)", "MISS": "Miss"}
DRAW_ORDER = ("MISS", "VERIFY", "SERVE")                     # back to front, so the small VERIFY band is not hidden
KPI_TITLES = ("CACHE ENTRIES", "TOTAL REUSES", "NEVER REUSED", "DUPLICATE ROWS", "PAST TTL", "SIMILARITY (MEDIAN)")
FALLBACK_COLORS = ("accent", "violet", "warn", "faint")      # for model names / statuses that have no fixed color


# ── similarity histogram ─────────────────────────────────────────────
def zone_histogram(dist: dict | None) -> dict | None:
    """Per-zone similarity histograms from /distributions. None when no request has a similarity score."""
    by_zone = (dist or {}).get("similarity_by_zone") or {}
    series, edges, top = [], None, 0
    for zone in DRAW_ORDER:
        h = by_zone.get(zone) or {}
        counts = h.get("counts") or []
        if not counts or not sum(counts):
            continue                                         # a zone with no requests adds only a legend entry
        edges = edges or h["edges"]
        series.append({"zone": zone, "color": zone, "label": ZONE_LABEL[zone], "n": sum(counts), "counts": counts})
        top = max(top, max(counts))
    return {"edges": edges, "series": series, "max_count": top} if series else None


def bin_tip(hist: dict, x: float) -> str:
    """Tooltip for the similarity bin under x."""
    return hist_tip(hist, x, "Similarity")


def zone_mix(summary: dict) -> list[dict]:
    """Donut slices from /summary zone counts. Requests without a lookup (zone 'none') stay visible as their own slice."""
    zones = summary.get("zones") or {}
    parts = [dict(label=ZONE_LABEL[z], color_key=z, value=zones.get(z, 0)) for z in ("SERVE", "VERIFY", "MISS")]
    other = sum(v for k, v in zones.items() if k not in ZONE_LABEL)
    if other:
        parts.append(dict(label="No cache lookup", color_key="faint", value=other))
    return parts


def named_parts(counts: dict | None) -> list[dict]:
    """Donut slices for a {name: count} mapping (source model, verification status), largest first."""
    out = []
    for i, (name, n) in enumerate(sorted((counts or {}).items(), key=lambda kv: (-kv[1], str(kv[0])))):
        known = name in theme.SERIES
        out.append(dict(label=str(name), color_key=name if known else FALLBACK_COLORS[i % len(FALLBACK_COLORS)], value=n))
    return out


# ── KPI cards ────────────────────────────────────────────────────────
def _small_pct(v: float) -> str:
    return "<0.01%" if 0 < v < 0.01 else f"{v:.2f}%"


def cache_kpis(cache: dict | None, summary: dict, error: str | None = None) -> list[dict]:
    """Six cards in KPI_TITLES order: value, sub, tone (None|warn), tooltip."""
    def card(value=NA, sub="", tone=None, tip=""):
        return dict(value=value, sub=sub, tone=tone, tooltip=tip)

    sim = summary.get("similarity") or {}
    p50, p95 = sim.get("p50"), sim.get("p95")
    similarity = (card(f"{p50:.3f}", f"p95 {p95:.3f} · {plural(sim.get('n', 0), 'lookup')}",
                       tip="Median cosine similarity between a query and its closest cached entry, over the analysed "
                           "requests. Requests that never reached the lookup have no score and are left out.")
                  if p50 is not None else card(sub="no similarity scores in this window"))
    if cache is None:
        why = error or "The cache statistics endpoint returned nothing."
        gone = card(sub="cache statistics unavailable", tip=why)
        return [gone, gone, gone, gone, gone, similarity]

    entries = cache.get("entries") or 0
    util, cap = cache.get("utilization_pct"), cache.get("max_entries")
    never, dup_rows = cache.get("never_reused") or 0, cache.get("redundant_duplicate_rows") or 0
    expired, mean = cache.get("expired_pending_sweep") or 0, cache.get("mean_access_count")
    return [
        card(fmt_int(entries), f"{_small_pct(util)} of {cap:,} capacity" if util is not None and cap else "capacity not reported",
             "warn" if util is not None and util >= 90 else None,
             f"Rows in cache_entries. Oldest {fmt_local(cache.get('oldest'), True)}, newest {fmt_local(cache.get('newest'), True)}."),
        card(fmt_int(cache.get("total_reuses")), f"{mean:.2f} per entry on average" if mean is not None else "",
             tip="Sum of access_count over all entries: how many times stored answers were served again."),
        card(fmt_pct(never / entries) if entries else NA, f"{never:,} of {entries:,} entries never served a hit" if entries else "cache is empty",
             tip="Entries that no later request has been served from. Normal while the cache is young; a share that "
                 "stays high means most stored answers are never used."),
        card(fmt_int(dup_rows), f"{plural(cache.get('duplicate_query_texts') or 0, 'query text')} stored more than once",
             "warn" if dup_rows else None,
             "Extra rows repeating a query text that is already cached. They waste space and can hold different answers "
             "for the same question."),
        card(fmt_int(expired), "expired, waiting for cleanup", "warn" if expired else None,
             "Entries whose time-to-live has passed but which the sweeper has not removed yet."),
        similarity,
    ]


# ── thresholds ───────────────────────────────────────────────────────
def _num(v, digits: int = 3) -> str:
    return NA if v is None else f"{v:.{digits}f}"


def threshold_pairs(thr: dict | None) -> list[dict]:
    """t_low / t_high pairs requests were actually served under (adaptive thresholds give several), most used first."""
    rows = []
    for e in (thr or {}).get("effective_in_logs") or []:
        t = e.get("thresholds") or {}
        if t.get("t_low") is not None and t.get("t_high") is not None:
            rows.append({"t_low": t["t_low"], "t_high": t["t_high"], "requests": e.get("requests") or 0})
    total = sum(r["requests"] for r in rows)
    for r in rows:
        r["share"] = r["requests"] / total if total else None
    return rows


def configured_text(thr: dict | None) -> str:
    cfg = (thr or {}).get("configured")
    if not cfg:
        return f"Configured values unavailable ({(thr or {}).get('configured_error') or 'not reported by the server'})."
    return (f"Configured now: t_low {_num(cfg.get('t_low'))} · t_high {_num(cfg.get('t_high'))} · "
            f"verifier pass {_num(cfg.get('verifier_pass_threshold'))}")


def threshold_history(thr: dict | None) -> dict:
    """
    Applied threshold changes from the tuner, oldest first, as two line series plus tooltip data.
    Proposals that were not applied are counted but not plotted: they never governed a request.
    """
    raw = (thr or {}).get("history") or []
    pts = []
    for h in raw:
        x = epoch_ms(h.get("ts"))
        if not h.get("applied") or x is None or h.get("t_low") is None or h.get("t_high") is None:
            continue
        text = (f"{fmt_local(h['ts'], True)}\nt_low {h['t_low']:.3f} · t_high {h['t_high']:.3f}\n"
                f"mode: {h.get('mode') or NA} · reason: {h.get('reason') or NA}")
        pts.append((x, h["t_low"], h["t_high"], {"text": text}))
    pts.sort(key=lambda p: p[0])
    out = {"low": [(x, lo) for x, lo, _, _ in pts], "high": [(x, hi) for x, _, hi, _ in pts],
           "tips": [t for *_, t in pts], "n_applied": len(pts), "n_total": len(raw), "y_min": 0.0, "y_max": 1.0}
    if pts:                                                  # zoom the y-axis to the values, in steps of 0.05
        out["y_min"] = max(0.0, math.floor((min(p[1] for p in pts) - 0.03) * 20) / 20)
        out["y_max"] = min(1.0, math.ceil((max(p[2] for p in pts) + 0.03) * 20) / 20)
    return out


def tip_text(tip: dict) -> str:
    return tip["text"]


def similarity_chart(hist: dict, markers: list[tuple[str, str, float]]) -> QChart:
    """Per-zone similarity histogram with dashed lines for the configured thresholds."""
    return histogram_chart(hist, markers, x_title="Similarity score", tip_noun="Similarity")


# ── page ─────────────────────────────────────────────────────────────
class CacheAnalyticsPage(Page):
    key = "cache"
    title = "Cache Analytics"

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

        self.sim_card = ChartCard("Similarity by zone", "Where each request's best cache match scored", min_height=300)
        self.zone_card = ChartCard("Zone mix", "Share of requests by zone", min_height=300)
        self.top_card = TableCard("Most reused entries", "Cached answers served again most often (whole cache)",
                                  ["Reused", "ID", "Model", "Query"], right_aligned=(0, 1))
        self.src_card = ChartCard("What the cache holds", "Entries by the model that produced the answer (whole cache)")
        self.status_note = ElidedLabel("", max_lines=2)
        self.status_note.setProperty("role", "muted")
        self.status_note.setWordWrap(True)
        self.src_card.layout().addWidget(self.status_note)
        self.hist_card = ChartCard("Threshold history", "t_low and t_high changes applied by the tuner")
        self.use_card = TableCard("Thresholds used by requests", "Across the whole log, not only the analysis window",
                                  ["t_low", "t_high", "Requests", "Share"], right_aligned=(0, 1, 2, 3))

        for left, right, wl, wr in ((self.sim_card, self.zone_card, 2, 1), (self.top_card, self.src_card, 2, 1),
                                    (self.hist_card, self.use_card, 2, 1)):
            row = QHBoxLayout()
            row.setSpacing(16)
            row.addWidget(left, wl)
            row.addWidget(right, wr)
            lay.addLayout(row)
        lay.addStretch(1)
        self.body_layout.setContentsMargins(24, 16, 16, 8)
        self.body_layout.addWidget(scroll_page(inner))

    # ── data ────────────────────────────────────────────────────────
    def fetch(self, client, settings):
        window = settings.analytics_window
        summary = client.summary(last=window)
        out = {"window": window, "summary": summary, "dist": None}
        if summary.get("n", 0) > 0:
            out["dist"] = client.distributions(bins=BINS, last=window)
        out["cache"], out["cache_error"] = optional(lambda: client.cache(top=10))
        out["thr"], out["thr_error"] = optional(lambda: client.thresholds(history=100))
        return out

    # ── drawing ─────────────────────────────────────────────────────
    def render(self, d) -> None:
        sig = json.dumps(d, sort_keys=True, default=str)
        if sig == self._sig:
            return                                           # nothing changed: no flicker, no wasted work
        self._sig = sig
        self.render_count += 1
        s = d["summary"]
        self.scope.setText(f"{agg.window_label(s, d['window'])}  ·  Cache statistics and thresholds cover the whole database.")
        for card, k in zip(self.cards, cache_kpis(d["cache"], s, d["cache_error"])):
            card.set_data(k["value"], k["sub"], k["tone"], k["tooltip"])
        for card, draw in ((self.sim_card, self._draw_similarity), (self.zone_card, self._draw_zones),
                           (self.top_card, self._draw_top), (self.src_card, self._draw_source),
                           (self.hist_card, self._draw_history), (self.use_card, self._draw_in_use)):
            try:
                draw(d)
            except Exception as e:                           # one broken section must not blank the others
                log.exception("cache page section failed")
                card.show_empty(f"This section could not be drawn ({type(e).__name__}: {e}).")

    def _draw_similarity(self, d) -> None:
        hist = zone_histogram(d["dist"])
        if not hist:
            self.sim_card.show_empty("No similarity scores in this window yet. Requests that never reached the cache lookup have none.")
            return
        cfg = (d["thr"] or {}).get("configured") or {}
        markers = [(f"{name} {cfg[name]:g} (configured)", color, float(cfg[name]))
                   for name, color in (("t_low", "warn"), ("t_high", "good"))
                   if isinstance(cfg.get(name), (int, float)) and 0 <= cfg[name] <= 1]
        pairs = d["dist"].get("thresholds_seen") or []
        scored = sum(s["n"] for s in hist["series"])
        self.sim_card.subtitle.setText(
            (f"Thresholds varied across these requests ({len(pairs)} pairs), so zone boundaries are not one line. "
             "Dashed lines: configured values." if len(pairs) > 1 else "Dashed lines mark the configured thresholds.")
            + f" Counts the {scored:,} requests that have a similarity score.")
        self.sim_card.set_chart(similarity_chart(hist, markers))

    def _draw_zones(self, d) -> None:
        chart, drawn = donut_chart(zone_mix(d["summary"]))
        if drawn:
            self.zone_card.set_chart(chart)
        else:
            self.zone_card.show_empty("No requests in this window yet.")

    def _draw_top(self, d) -> None:
        cache = d["cache"]
        if cache is None:
            self.top_card.show_empty(f"Cache statistics unavailable: {d['cache_error'] or 'no data'}")
        elif not cache.get("entries"):
            self.top_card.show_empty("The cache is empty.")
        elif not any(r.get("access_count") for r in cache.get("top_reused") or []):
            self.top_card.show_empty("No cached entry has been reused yet.")
        else:
            self.top_card.set_rows([[f"{r.get('access_count') or 0:,}", str(r.get("id", NA)), r.get("source_model") or NA,
                                     " ".join((r.get("query") or "").split())] for r in cache["top_reused"]])

    def _draw_source(self, d) -> None:
        cache = d["cache"]
        parts = named_parts((cache or {}).get("by_source_model"))
        self.status_note.setText("Verification status: " + ", ".join(
            f"{k} {v:,}" for k, v in sorted(((cache or {}).get("by_verification_status") or {}).items(), key=lambda kv: -kv[1])) if cache else "")
        chart, drawn = donut_chart(parts)
        if cache is None:
            self.src_card.show_empty(f"Cache statistics unavailable: {d['cache_error'] or 'no data'}")
        elif drawn:
            self.src_card.set_chart(chart)
        else:
            self.src_card.show_empty("The cache is empty.")

    def _draw_history(self, d) -> None:
        thr = d["thr"]
        if thr is None:
            self.hist_card.show_empty(f"Threshold data unavailable: {d['thr_error'] or 'no data'}")
            return
        if not thr.get("history_available"):
            self.hist_card.show_empty("Threshold tuning has not run on this database (no threshold_history table).")
            return
        h = threshold_history(thr)
        if h["n_applied"] < 2:
            self.hist_card.show_empty(f"{plural(h['n_applied'], 'applied threshold change')} so far ({h['n_total']} recorded); the chart needs at least two.")
            return
        self.hist_card.set_chart(line_chart(
            [{"name": "t_low", "color": "warn", "points": h["low"]}, {"name": "t_high", "color": "good", "points": h["high"]}],
            x_kind="time", x_title="When applied", y_title="Threshold", y_format="%.2f",
            y_min=h["y_min"], y_max=h["y_max"], tips=h["tips"], tip_fn=tip_text))

    def _draw_in_use(self, d) -> None:
        thr = d["thr"]
        if thr is None:
            self.use_card.set_note("")
            self.use_card.show_empty(f"Threshold data unavailable: {d['thr_error'] or 'no data'}")
            return
        self.use_card.set_note(configured_text(thr))
        pairs = threshold_pairs(thr)
        if not pairs:
            self.use_card.show_empty("No logged request has recorded its thresholds yet.")
            return
        self.use_card.set_rows([[f"{p['t_low']:.3f}", f"{p['t_high']:.3f}", f"{p['requests']:,}", fmt_pct(p["share"])] for p in pairs])