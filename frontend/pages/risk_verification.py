"""
Risk & Verification page: which risk flags fire, how the verifier decides, and where the verifier overrules the cache.

Data (all read-only):
  GET /v1/analytics/summary      verifier totals and the backend's own data-quality warnings   } most recent
  GET /v1/analytics/requests     one slim row per request (no query text)                      } `analytics_window`
                                                                                               } requests (at most 5,000)

Everything on this page except the KPI figures taken from /summary is counted from the rows in fetch(), on the
worker thread. The data-preparation functions never touch a widget and are tested alone.

Reading the numbers: a verifier "rejection" (UNSAFE) means the verifier refused to let a cached answer be reused, so
the request went to a model instead. It is not an error, and the logs hold no labels that say whether a rejected
answer would actually have been wrong (wrong_hit_labels is empty), so the page never calls a rejection correct or wrong.
"""
from __future__ import annotations

import json
import logging
from bisect import bisect_right

from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from frontend import aggregations as agg
from frontend.common import MODEL_ROUTES, optional
from frontend.formatting import NA, fmt_int, fmt_pct
from frontend.pages.base import Page, PageContext
from frontend.widgets import (ElidedLabel, ChartCard, KpiCard, KpiGrid, TableCard, WarningList, bar_chart, donut_chart, histogram_chart,
                              scroll_page)

log = logging.getLogger("routecache.dashboard.risk_page")

ROW_CAP = 5000                                               # the API's largest page
REJECT_ALERT = 0.8                                           # same rule as the backend's verify_band_mostly_rejected warning
REJECT_ALERT_MIN = 30                                        # ... which needs at least this many verified requests
RISK_BINS, VERIFIER_BINS = 10, 20
BAND_EDGES = (0.85, 0.90, 0.95, 0.98)
BAND_LABELS = ("<0.85", "0.85–0.90", "0.90–0.95", "0.95–0.98", "≥0.98")
ZONES = (("SERVE", "Serve zone"), ("VERIFY", "Verify zone"), ("MISS", "Miss zone"))
KPI_TITLES = ("RISK-FLAGGED REQUESTS", "MEAN RISK SCORE", "VERIFIER RAN", "VERIFIER REJECTIONS", "UNVERIFIED BORDERLINE HITS",
              "REJECTED AT HIGH SIMILARITY")
RELEVANT_WARNINGS = ("unverified_borderline_serves", "verify_band_mostly_rejected", "no_wrong_hit_labels")


# ── rows ─────────────────────────────────────────────────────────────
def slim_rows(items: list[dict]) -> list[dict]:
    """/requests rows reduced to what this page needs."""
    return [{"zone": it.get("zone"), "sim": it.get("similarity"), "flags": list(it.get("risk_flags") or []),
             "risk": it.get("risk_score"), "verdict": it.get("verifier_verdict"), "ran": bool(it.get("verifier_ran")),
             "vscore": it.get("verifier_score"), "route": it.get("route")} for it in items or []]


def rejected(r: dict) -> bool:
    return r.get("ran") and str(r.get("verdict") or "").upper() == "UNSAFE"


def approved(r: dict) -> bool:
    return r.get("ran") and str(r.get("verdict") or "").upper() == "SAFE"


def band_of(sim: float) -> int:
    """Index into BAND_LABELS: <0.85, 0.85–0.90, 0.90–0.95, 0.95–0.98, >=0.98 (an edge belongs to the band above it)."""
    return bisect_right(BAND_EDGES, sim)


# ── counting ─────────────────────────────────────────────────────────
def row_stats(rows: list[dict]) -> dict:
    """The counts behind the KPI cards and the data-quality notes."""
    risks = [r["risk"] for r in rows if r.get("risk") is not None]
    return {
        "n": len(rows),
        "flagged": sum(1 for r in rows if r["flags"]),
        "mean_risk": sum(risks) / len(risks) if risks else None,
        "max_risk": max(risks) if risks else None,
        "risk_no_flags": sum(1 for r in rows if (r.get("risk") or 0) > 0 and not r["flags"]),
        "unverified_borderline": sum(1 for r in rows if r.get("route") == "cache" and r.get("zone") == "VERIFY" and not r["ran"]),
        "serve_verified": sum(1 for r in rows if r["ran"] and r.get("zone") == "SERVE"),
        "serve_rejected": sum(1 for r in rows if rejected(r) and r.get("zone") == "SERVE"),
    }


def flag_stats(rows: list[dict]) -> list[dict]:
    """Per risk flag: requests it fired on, how many of those the verifier checked, and how many it rejected."""
    by: dict[str, dict] = {}
    for r in rows:
        for f in set(r["flags"]):
            s = by.setdefault(f, {"flag": f, "fired": 0, "ran": 0, "rejected": 0})
            s["fired"] += 1
            s["ran"] += r["ran"]
            s["rejected"] += bool(rejected(r))
    return sorted(by.values(), key=lambda s: (-s["fired"], s["flag"]))


def flag_rows(stats: list[dict], n: int) -> list[list[str]]:
    return [[s["flag"].capitalize(), fmt_int(s["fired"]), fmt_pct(s["fired"] / n) if n else NA, fmt_int(s["ran"]),
             fmt_int(s["rejected"]), fmt_pct(s["rejected"] / s["ran"]) if s["ran"] else NA] for s in stats]


def flag_chart(stats: list[dict]) -> dict | None:
    if not stats:
        return None
    return {"categories": [s["flag"].capitalize() for s in stats],
            "series": [{"name": "Fired", "color": "accent", "values": [s["fired"] for s in stats]},
                       {"name": "Rejected by verifier", "color": "bad", "values": [s["rejected"] for s in stats]}]}


def zone_rows(rows: list[dict]) -> list[list[str]]:
    """What happened to the requests of each cache zone: served from cache, verifier ran, rejected, went to a model."""
    def line(label: str, mine: list[dict]) -> list[str]:
        return [label, fmt_int(len(mine)), fmt_int(sum(r.get("route") == "cache" for r in mine)), fmt_int(sum(r["ran"] for r in mine)),
                fmt_int(sum(bool(rejected(r)) for r in mine)), fmt_int(sum(r.get("route") in MODEL_ROUTES for r in mine))]

    known = [k for k, _ in ZONES]
    out = [line(label, mine) for key, label in (*ZONES, (None, "No zone recorded"))
           if (mine := [r for r in rows if (r.get("zone") if r.get("zone") in known else None) == key])]
    return out + [line("All requests", rows)] if out else []


# ── verifier by similarity, score histograms, donut ──────────────────
def band_stats(rows: list[dict]) -> dict | None:
    """Verified requests per similarity band: approved vs rejected. None when no verified request has a similarity."""
    safe, bad = [0] * len(BAND_LABELS), [0] * len(BAND_LABELS)
    for r in rows:
        if r["ran"] and r.get("sim") is not None:
            i = band_of(r["sim"])
            safe[i] += bool(approved(r))
            bad[i] += bool(rejected(r))
    if not any(safe) and not any(bad):
        return None
    table = [[lab, fmt_int(s + b), fmt_int(s), fmt_int(b), fmt_pct(b / (s + b)) if s + b else NA]
             for lab, s, b in zip(BAND_LABELS, safe, bad)]
    return {"categories": list(BAND_LABELS), "table": table,
            "series": [{"name": "Approved (safe)", "color": "good", "values": safe},
                       {"name": "Rejected (unsafe)", "color": "bad", "values": bad}]}


def score_hist(groups: list[tuple[str, str, list[float]]], bins: int) -> dict | None:
    """Histogram on 0..1 for histogram_chart: groups = [(label, colour key, values)], biggest first. None if no values."""
    series = []
    for label, color, vals in groups:
        counts = [0] * bins
        for v in vals:
            counts[min(max(int(v * bins), 0), bins - 1)] += 1
        if vals:
            series.append({"color": color, "label": label, "n": len(vals), "counts": counts})
    if not series:
        return None
    return {"edges": [i / bins for i in range(bins + 1)], "series": series, "max_count": max(max(s["counts"]) for s in series)}


def risk_hist(rows: list[dict]) -> dict | None:
    return score_hist([("Requests", "warn", [r["risk"] for r in rows if r.get("risk") is not None])], RISK_BINS)


def verifier_hist(rows: list[dict]) -> dict | None:
    rej = [r["vscore"] for r in rows if rejected(r) and r.get("vscore") is not None]
    ok = [r["vscore"] for r in rows if approved(r) and r.get("vscore") is not None]
    return score_hist(sorted([("Rejected (unsafe)", "bad", rej), ("Approved (safe)", "good", ok)], key=lambda g: -len(g[2])), VERIFIER_BINS)


def verdict_parts(summary: dict) -> list[dict]:
    v = summary.get("verifier") or {}
    return [dict(label="Approved (safe)", color_key="good", value=v.get("safe") or 0),
            dict(label="Rejected (unsafe)", color_key="bad", value=v.get("unsafe") or 0)]


# ── KPI cards and data-quality notes ─────────────────────────────────
def risk_kpis(summary: dict, st: dict | None) -> list[dict]:
    """Six cards in KPI_TITLES order: value, sub, tone (None|warn), tooltip."""
    def card(value=NA, sub="", tone=None, tip=""):
        return dict(value=value, sub=sub, tone=tone, tooltip=tip)

    n = summary.get("n") or 0
    if not n:
        return [card(sub="no requests yet") for _ in KPI_TITLES]
    ver = summary.get("verifier") or {}
    ran, unsafe, rate = ver.get("ran") or 0, ver.get("unsafe") or 0, ver.get("unsafe_rate")
    need = "needs the request rows"
    alarm = ran >= REJECT_ALERT_MIN and rate is not None and rate > REJECT_ALERT
    ub = None if st is None else st["unverified_borderline"]
    return [
        card(NA if st is None else fmt_int(st["flagged"]), need if st is None else f"{fmt_pct(st['flagged'] / st['n'])} of {fmt_int(st['n'])}",
             tip="Requests where at least one risk flag (numbers, entities, code, math, negation, temporal ...) was active."),
        card(NA if st is None or st["mean_risk"] is None else f"{st['mean_risk']:.3f}",
             need if st is None else ("no risk scores" if st["max_risk"] is None else f"max {st['max_risk']:.2f}"),
             tip="Average risk score over requests that have one; 0 means no flag fired."),
        card(fmt_int(ran), f"{fmt_pct(ran / n)} of requests", tip="Requests where a cache candidate was sent to the verifier."),
        card(fmt_pct(rate) if ran else NA, f"{fmt_int(unsafe)} of {fmt_int(ran)} rejected" if ran else "verifier never ran",
             "warn" if alarm else None, "Share of verified candidates the verifier refused (UNSAFE). A rejected request goes to a model "
             "instead. This says the cached answer was not reused, not that it was wrong."),
        card(NA if ub is None else fmt_int(ub), need if ub is None else "verify-zone hits served unchecked",
             "warn" if ub else None, "Cache hits in the borderline VERIFY zone that were served without running the verifier."),
        card(NA if st is None else fmt_int(st["serve_rejected"]),
             need if st is None else f"of {fmt_int(st['serve_verified'])} verified serve-zone hits",
             tip="Serve-zone candidates (similarity at or above the upper threshold) that the verifier still rejected. "
                 "The logs cannot say whether the verifier or the similarity was right."),
    ]


def risk_gap_note(st: dict | None) -> str:
    if not st or not st["risk_no_flags"]:
        return ""
    return (f"{st['risk_no_flags']:,} requests have a risk score above zero but no flag recorded (older log format), so the flag "
            "counts below are a floor.")


def quality_items(summary: dict, st: dict | None) -> list[dict]:
    """The backend's warnings that concern this page, plus the log-format gap found by this page."""
    items = [w for w in agg.warnings(summary) if w.get("code") in RELEVANT_WARNINGS]
    if st and st["risk_no_flags"]:
        items.append({"code": "risk_score_without_flags", "severity": "info", "count": st["risk_no_flags"],
                      "message": "Requests with a risk score but no recorded risk flag (older log format); flag counts are a floor."})
    return items


# ── page ─────────────────────────────────────────────────────────────
class RiskVerificationPage(Page):
    key = "risk"
    title = "Risk & Verification"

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
        self.quality = WarningList("Verification checks")
        lay.addWidget(self.quality)                          # right under the KPIs: it holds the findings that matter most
        self.flag_card = ChartCard("How often each risk flag fires", "Requests per flag, and how many of them the verifier rejected", min_height=300)
        self.risk_card = ChartCard("Risk score", "Requests per risk score", min_height=300)
        self.verdict_card = ChartCard("Verifier decisions", "Candidates the verifier approved or rejected", min_height=300)
        self.vscore_card = ChartCard("Verifier score", "Score the verifier gave, by decision", min_height=300)
        self.band_card = ChartCard("Verifier decisions by similarity", "Approved and rejected candidates per similarity band", min_height=300)
        self.band_table = TableCard("Rejection rate by similarity", "Share of verified candidates rejected in each band",
                                    ["Similarity", "Verified", "Approved", "Rejected", "Rejection rate"], right_aligned=(1, 2, 3, 4), min_height=250)
        self.zone_card = TableCard("What happened in each cache zone", "Where requests ended up, by the zone their similarity fell in",
                                   ["Zone", "Requests", "Served from cache", "Verifier ran", "Rejected", "Went to a model"],
                                   right_aligned=(1, 2, 3, 4, 5), min_height=220)
        self.flag_table = TableCard("Risk flags in detail", "Each flag against the verifier's decisions",
                                    ["Flag", "Fired", "% of requests", "Verifier ran", "Rejected", "Rejection rate"],
                                    right_aligned=(1, 2, 3, 4, 5), min_height=260)
        for a, b in ((self.flag_card, self.risk_card), (self.verdict_card, self.vscore_card), (self.band_card, self.band_table)):
            row = QHBoxLayout()
            row.setSpacing(16)
            row.addWidget(a, 3)
            row.addWidget(b, 2)
            lay.addLayout(row)
        for w in (self.zone_card, self.flag_table):
            lay.addWidget(w)
        lay.addStretch(1)
        self.body_layout.setContentsMargins(24, 16, 16, 8)
        self.body_layout.addWidget(scroll_page(inner))

    # ── data ────────────────────────────────────────────────────────
    def fetch(self, client, settings):
        window = settings.analytics_window
        summary = client.summary(last=window)
        out = {"window": window, "summary": summary, "rows_used": 0, "truncated": False, "rows_error": None, "stats": None,
               "flag_chart": None, "flag_rows": [], "zone_rows": [], "bands": None, "risk_hist": None, "vhist": None}
        n = summary.get("n", 0)
        if n:
            page, out["rows_error"] = optional(lambda: client.requests(limit=min(window or ROW_CAP, ROW_CAP), sort="time",
                                                                      order="desc", include_text=False))
            if page is not None:
                rows = slim_rows(page.get("items"))
                fl = flag_stats(rows)
                out.update(rows_used=len(rows), truncated=len(rows) < n, stats=row_stats(rows), flag_chart=flag_chart(fl),
                           flag_rows=flag_rows(fl, len(rows)), zone_rows=zone_rows(rows), bands=band_stats(rows),
                           risk_hist=risk_hist(rows), vhist=verifier_hist(rows))
        return out

    # ── drawing ─────────────────────────────────────────────────────
    def render(self, d) -> None:
        sig = json.dumps(d, sort_keys=True, default=str)
        if sig == self._sig:
            return                                           # nothing changed: no flicker, no wasted work
        self._sig = sig
        self.render_count += 1
        s, st = d["summary"], d["stats"]
        cut = f"  ·  Charts and tables use the most recent {d['rows_used']:,} requests (the API's page limit)." if d["truncated"] else ""
        self.scope.setText(agg.window_label(s, d["window"]) + cut)
        for card, k in zip(self.cards, risk_kpis(s, st)):
            card.set_data(k["value"], k["sub"], k["tone"], k["tooltip"])
        try:
            self.quality.set_warnings(quality_items(s, st), ok_text="No verification issues detected in this window.")
        except Exception:
            log.exception("risk page checks failed")
        for card, draw in ((self.flag_card, self._draw_flags), (self.risk_card, self._draw_risk), (self.verdict_card, self._draw_verdict),
                           (self.vscore_card, self._draw_vscore), (self.band_card, self._draw_band), (self.band_table, self._draw_band_table),
                           (self.zone_card, self._draw_zones), (self.flag_table, self._draw_flag_table)):
            try:
                draw(d)
            except Exception as e:                           # one broken section must not blank the others
                log.exception("risk page section failed")
                card.show_empty(f"This section could not be drawn ({type(e).__name__}: {e}).")

    @staticmethod
    def _blocked(card, d) -> bool:
        """True (after explaining why on the card) when this card's request rows are not available."""
        if not d["summary"].get("n"):
            card.show_empty("No requests in this window yet.")
        elif d["rows_error"]:
            card.show_empty(f"Request rows unavailable: {d['rows_error']}")
        else:
            return False
        return True

    def _draw_flags(self, d) -> None:
        if not self._blocked(self.flag_card, d):
            fc = d["flag_chart"]
            if fc:
                self.flag_card.set_chart(bar_chart(fc["categories"], fc["series"], y_title="Requests"))
            else:
                self.flag_card.show_empty("No risk flag fired in this window." + (" " + risk_gap_note(d["stats"]) if risk_gap_note(d["stats"]) else ""))

    def _draw_risk(self, d) -> None:
        if not self._blocked(self.risk_card, d):
            if d["risk_hist"]:
                self.risk_card.set_chart(histogram_chart(d["risk_hist"], x_title="Risk score", tip_noun="Risk score", x_format="%.1f"))
            else:
                self.risk_card.show_empty("No request in this window has a risk score.")

    def _draw_verdict(self, d) -> None:
        if not d["summary"].get("n"):
            self.verdict_card.show_empty("No requests in this window yet.")
            return
        chart, drawn = donut_chart(verdict_parts(d["summary"]))
        if drawn:
            self.verdict_card.set_chart(chart)
        else:
            self.verdict_card.show_empty("The verifier did not run in this window.")

    def _draw_vscore(self, d) -> None:
        if not self._blocked(self.vscore_card, d):
            if d["vhist"]:
                self.vscore_card.set_chart(histogram_chart(d["vhist"], x_title="Verifier score", tip_noun="Score", x_format="%.1f"))
            else:
                self.vscore_card.show_empty("No verifier score was recorded in this window.")

    def _draw_band(self, d) -> None:
        if not self._blocked(self.band_card, d):
            b = d["bands"]
            if b:
                self.band_card.set_chart(bar_chart(b["categories"], b["series"], y_title="Verified requests"))
            else:
                self.band_card.show_empty("No verified request in this window has a similarity.")

    def _draw_band_table(self, d) -> None:
        if not self._blocked(self.band_table, d):
            if d["bands"]:
                self.band_table.set_rows(d["bands"]["table"])
            else:
                self.band_table.show_empty("No verified request in this window has a similarity.")

    def _draw_zones(self, d) -> None:
        if not self._blocked(self.zone_card, d):
            if d["zone_rows"]:
                self.zone_card.set_rows(d["zone_rows"])
            else:
                self.zone_card.show_empty("No request rows came back for this window.")

    def _draw_flag_table(self, d) -> None:
        self.flag_table.set_note("")                         # never leave a note from the previous draw behind
        if not self._blocked(self.flag_table, d):
            if d["flag_rows"]:
                self.flag_table.set_note(risk_gap_note(d["stats"]))
                self.flag_table.set_rows(d["flag_rows"])
            else:
                self.flag_table.show_empty("No risk flag fired in this window." + (" " + risk_gap_note(d["stats"]) if risk_gap_note(d["stats"]) else ""))