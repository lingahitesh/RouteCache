"""
Request Explorer: search, filter and sort the request history, and inspect one request in full.

Data (all read-only):
  GET /v1/analytics/requests         one page of matching requests (filters, sort and paging are done by the server)
  GET /v1/analytics/requests/{id}    one request in full: complete query text, per-stage timings, risk features and the
                                     cache entry it was served from (its stored question, answer and age)

This page searches the whole history. The "Analyse" window in Settings does not apply here, because the point of the
page is finding a particular request, however old.

How it works: the filter bar changes `self.query`, a small plain dictionary that is replaced (never edited in place) on every
change. fetch() runs on a worker thread and reads that dictionary once, so a change made while a load is running is
safe: the newer load wins and the older result is dropped. Selecting a row loads the detail separately, so browsing the
list never waits for it.

The query-building and row-formatting functions never touch a widget and are tested alone.
"""
from __future__ import annotations

import html
import json
import logging
from datetime import datetime, timedelta, timezone

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDoubleSpinBox, QFileDialog, QFrame, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                               QPlainTextEdit, QPushButton, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from frontend import theme
from frontend.api_client import ApiError, BackendUnreachable
from frontend.common import facts_html, zone_line
from frontend.common import conflict_sentence
from frontend.export import export_error_text, export_requests
from frontend.formatting import NA, fmt_int, fmt_local, fmt_ms, fmt_money
from frontend.pages.base import Page, PageContext
from frontend.widgets import scroll_page

log = logging.getLogger("routecache.dashboard.explorer_page")

MAX_TEXT = 160                                               # characters of the query shown in the table
SEARCH_DELAY_MS = 350                                        # wait for typing to pause before searching
PAGE_SIZES = (25, 50, 100, 200)
ROUTE_OPTIONS = (("", "All routes"), ("cache", "Served from cache"), ("large-model", "Large model"), ("small-model", "Small model"))
ZONE_OPTIONS = (("", "All zones"), ("SERVE", "Serve zone"), ("VERIFY", "Verify zone"), ("MISS", "Miss zone"), ("NONE", "No zone"))
PATH_OPTIONS = (("", "Any path"), ("cache_direct", "Cache hit, direct"), ("cache_verified", "Cache hit, verified"), ("model", "Model call"))
VERDICT_OPTIONS = (("", "Any verdict"), ("SAFE", "Approved (safe)"), ("UNSAFE", "Rejected (unsafe)"))
TIME_OPTIONS = (("", "All time"), ("1h", "Last hour"), ("24h", "Last 24 hours"), ("7d", "Last 7 days"))
SINCE = {"1h": timedelta(hours=1), "24h": timedelta(hours=24), "7d": timedelta(days=7)}
SORT_OPTIONS = (("time", "Time"), ("similarity", "Similarity"), ("latency", "Latency"), ("cost", "Cost"),
                ("risk", "Risk score"), ("router", "Router score"))
ROUTE_LABELS = {k: v for k, v in ROUTE_OPTIONS if k}
PATH_LABELS = {k: v for k, v in PATH_OPTIONS if k}
COLUMNS = ("Time", "Query", "Answered by", "Zone", "Similarity", "Verifier", "Risk", "Model", "Cost", "Latency")
RIGHT_COLUMNS = (4, 6, 8, 9)

DEFAULT_QUERY = {"q": "", "route": "", "zone": "", "path": "", "verdict": "", "min_sim": None, "max_sim": None, "since": "",
                 "sort": "time", "order": "desc", "limit": 50, "offset": 0}


# ── the query ────────────────────────────────────────────────────────
def clean_query(q: dict | None) -> dict:
    """A safe copy: unknown values fall back to the defaults, similarity bounds are kept in 0..1 and in order."""
    q = {**DEFAULT_QUERY, **(q or {})}
    q["q"] = str(q["q"] or "").strip()
    for key, options in (("route", ROUTE_OPTIONS), ("zone", ZONE_OPTIONS), ("path", PATH_OPTIONS), ("verdict", VERDICT_OPTIONS),
                         ("since", TIME_OPTIONS), ("sort", SORT_OPTIONS)):
        if q[key] not in {k for k, _ in options}:
            q[key] = DEFAULT_QUERY[key]
    q["order"] = "asc" if q["order"] == "asc" else "desc"
    q["limit"] = q["limit"] if q["limit"] in PAGE_SIZES else DEFAULT_QUERY["limit"]
    q["offset"] = max(int(q["offset"] or 0), 0)
    lo, hi = (None if q[k] is None else min(max(float(q[k]), 0.0), 1.0) for k in ("min_sim", "max_sim"))
    if lo is not None and hi is not None and lo > hi:
        lo, hi = hi, lo
    q["min_sim"], q["max_sim"] = lo, hi
    return q


def api_params(q: dict, now: datetime | None = None) -> dict:
    """Keyword arguments for client.requests(). `now` is injectable so tests do not depend on the clock."""
    q = clean_query(q)
    since = None
    if q["since"]:
        since = ((now or datetime.now(timezone.utc)) - SINCE[q["since"]]).strftime("%Y-%m-%d %H:%M:%S")   # the database stores UTC
    return {"limit": q["limit"], "offset": q["offset"], "sort": q["sort"], "order": q["order"], "route": q["route"] or None,
            "zone": q["zone"] or None, "path": q["path"] or None, "verdict": q["verdict"] or None, "min_similarity": q["min_sim"],
            "max_similarity": q["max_sim"], "since": since, "q": q["q"] or None, "include_text": True, "max_text": MAX_TEXT}


def active_filters(q: dict) -> list[str]:
    """Plain-English names of the filters that are switched on (sort and paging are not filters)."""
    q = clean_query(q)
    names = []
    if q["q"]:
        names.append(f"text “{q['q']}”")
    for key, options in (("route", ROUTE_OPTIONS), ("zone", ZONE_OPTIONS), ("path", PATH_OPTIONS), ("verdict", VERDICT_OPTIONS), ("since", TIME_OPTIONS)):
        if q[key]:
            names.append(dict(options)[q[key]].lower())
    if q["min_sim"] is not None or q["max_sim"] is not None:
        lo, hi = q["min_sim"], q["max_sim"]
        names.append("similarity " + (f"{lo:.2f}–{hi:.2f}" if lo is not None and hi is not None else f"≥ {lo:.2f}" if lo is not None else f"≤ {hi:.2f}"))
    return names


def page_info(total: int, offset: int, returned: int, limit: int) -> dict:
    """Where the current page sits: 1-based first/last row numbers, page number and count, and whether there is a prev/next page."""
    pages = max(-(-total // limit), 1) if total else 0
    first = offset + 1 if returned else 0
    last = offset + returned
    text = (f"Showing {first:,}–{last:,} of {total:,}" if returned else
            "No requests match these filters." if total == 0 else "This page is past the last request.")
    return {"first": first, "last": last, "page": offset // limit + 1 if total else 0, "pages": pages, "text": text,
            "has_prev": offset > 0, "has_next": offset + returned < total}


# ── list rows ────────────────────────────────────────────────────────
def one_line(text: str | None, n: int = MAX_TEXT) -> str:
    """Query text for a table cell: newlines and runs of spaces collapsed, cut at n characters."""
    s = " ".join((text or "").split())
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def answered_by(item: dict) -> str:
    return PATH_LABELS.get(item.get("path")) or ROUTE_LABELS.get(item.get("route")) or str(item.get("route") or NA)


def verifier_text(item: dict) -> str:
    """'Approved' / 'Rejected' with the verifier's score, or a dash when it did not run."""
    if not item.get("verifier_ran"):
        return NA
    word = {"SAFE": "Approved", "UNSAFE": "Rejected"}.get(str(item.get("verifier_verdict") or "").upper(), "Ran")
    score = item.get("verifier_score")
    return word if score is None else f"{word} · {score:.2f}"


def table_row(item: dict) -> list[str]:
    """One list row in COLUMNS order. A value that was not recorded is a dash, never 0."""
    sim, risk = item.get("similarity"), item.get("risk_score")
    return [fmt_local(item.get("timestamp")), one_line(item.get("query")) or NA, answered_by(item), item.get("zone") or NA,
            NA if sim is None else f"{sim:.3f}", verifier_text(item), NA if risk is None else f"{risk:.2f}",
            item.get("model_used") or NA, fmt_money(item.get("cost_usd")), fmt_ms((item.get("latency_ms") or {}).get("total"))]


def verifier_tone(item: dict) -> str | None:
    """Colour key for the verifier cell: green when approved, red when rejected."""
    v = str(item.get("verifier_verdict") or "").upper() if item.get("verifier_ran") else ""
    return {"SAFE": "good", "UNSAFE": "bad"}.get(v)


def list_view(page: dict, query: dict) -> dict:
    """/requests page -> plain data for the table: rows, ids, tones, paging text and the active filters."""
    items = page.get("items") or []
    q = clean_query(query)
    return {"query": q, "total": page.get("total_matching", len(items)), "offset": page.get("offset", q["offset"]), "ids": [i.get("request_id") for i in items],
            "rows": [table_row(i) for i in items], "tones": [verifier_tone(i) for i in items], "filters": active_filters(q),
            "info": page_info(page.get("total_matching", len(items)), page.get("offset", q["offset"]), len(items), q["limit"])}


# ── one request in full ──────────────────────────────────────────────
STAGES = (("embed", "Embedding"), ("faiss", "Cache search (FAISS)"), ("risk", "Risk checks"), ("verify", "Verifier"),
          ("route", "Router"), ("model", "Model call"), ("total", "Total (end to end)"))


def risk_flags_of(item: dict) -> list[str]:
    """Flags from the API row, falling back to the older log format ({"flags": [...]}) that the backend does not read."""
    feats = item.get("risk_features") or {}
    return list(item.get("risk_flags") or feats.get("active_flags") or feats.get("flags") or [])


def outcome_text(item: dict) -> str:
    """One sentence on what happened to this request. It describes the logged facts and does not judge them."""
    zone, path, route = item.get("zone"), item.get("path"), ROUTE_LABELS.get(item.get("route"), str(item.get("route") or "a model"))
    sim = item.get("similarity")
    if path == "cache_verified":
        return "Served from the cache after the verifier approved the stored answer."
    if path == "cache_direct":
        if zone == "VERIFY":
            return "Served from the cache without running the verifier, although the similarity fell in the verify zone."
        return "Served directly from the cache: the similarity was high enough to skip the verifier."
    conflict = (item.get("risk_features") or {}).get("candidate_conflict")
    if conflict:
        return conflict_sentence(conflict, sim)
    if item.get("verifier_ran") and str(item.get("verifier_verdict") or "").upper() == "UNSAFE":
        return f"The verifier rejected the cached candidate, so the request went to a model ({route.lower()})."
    if zone == "MISS" or sim is None:
        return f"No close enough cache entry, so the request went to a model ({route.lower()})."
    return f"Answered by a model ({route.lower()})."


def zone_text(item: dict) -> str:
    return zone_line(item.get("zone"), {"t_low": item.get("t_low"), "t_high": item.get("t_high")})


def cache_entry_view(item: dict) -> dict | None:
    """The cache entry a hit was served from: its stored question and answer plus its facts. None when not served from cache."""
    if item.get("route") != "cache":
        return None
    e = item.get("served_entry")
    if not e:
        return {"missing": True, "question": "", "answer": "", "facts": []}
    return {"missing": False, "question": e.get("query") or "", "answer": e.get("answer") or "", "facts": [
        ("Entry", str(e.get("id") or NA)), ("Stored from", e.get("source_model") or NA), ("Created", fmt_local(e.get("created_at"))),
        ("Last used", fmt_local(e.get("last_accessed_at"))), ("Times used", fmt_int(int(e["access_count"])) if str(e.get("access_count") or "").isdigit() else NA),
        ("Verification status", e.get("verification_status") or NA), ("Expires", fmt_local(e.get("ttl_expires_at")))]}


def detail_view(item: dict) -> dict:
    """/requests/{id} -> plain sections for the detail pane."""
    cost, base = item.get("cost_usd"), item.get("baseline_cost_usd")
    flags = risk_flags_of(item)
    lat = item.get("latency_ms") or {}
    sim, router, risk = item.get("similarity"), item.get("router_score"), item.get("risk_score")
    return {
        "id": item.get("request_id") or NA, "outcome": outcome_text(item), "query": item.get("query") or "",
        "facts": [("Time", fmt_local(item.get("timestamp"), True)), ("Answered by", answered_by(item)), ("Model", item.get("model_used") or NA),
                  ("Cache zone", zone_text(item)), ("Similarity", NA if sim is None else f"{sim:.4f}"), ("Verifier", verifier_text(item)),
                  ("Router score", NA if router is None else f"{router:.3f}"), ("Risk score", NA if risk is None else f"{risk:.2f}"),
                  ("Risk flags", ", ".join(flags) if flags else "none"), ("Cost", fmt_money(cost)), ("Baseline cost", fmt_money(base)),
                  ("Saved", fmt_money(None if base is None and cost is None else (base or 0.0) - (cost or 0.0)))],
        "latency": [(label, fmt_ms(lat.get(key))) for key, label in STAGES],
        "entry": cache_entry_view(item),
    }


def facts_html(pairs: list[tuple[str, str]]) -> str:
    """Label/value pairs as a small two-column table for a rich-text QLabel. Every value is escaped: query text is user input."""
    muted = theme.PALETTE["muted"]
    rows = "".join(f'<tr><td style="color:{muted}; padding-right:14px; white-space:nowrap;">{html.escape(k)}</td>'
                   f'<td>{html.escape(v)}</td></tr>' for k, v in pairs)
    return f"<table cellspacing='2'>{rows}</table>"


def select_row(ids: list[str | None], selected: str | None) -> int | None:
    """Row to highlight after the list is redrawn: the one still showing the selected request, else none."""
    return ids.index(selected) if selected and selected in ids else None


# ── page ─────────────────────────────────────────────────────────────
class ExplorerPage(Page):
    key = "explorer"
    title = "Request Explorer"
    stale_after_s = 5.0

    def __init__(self, ctx: PageContext):
        super().__init__(ctx)
        self.query = dict(DEFAULT_QUERY)                     # replaced, never edited in place (fetch reads it on another thread)
        self.render_count = 0                                # how many times the list was actually redrawn (for tests)
        self._sig: str | None = None
        self._ids: list[str | None] = []
        self._selected: str | None = None                    # request id shown in the detail pane
        self._loading_detail: str | None = None
        self._building = True                                # True while widgets are filled in code, so no change handler fires

        self._search_timer = QTimer(self)
        self._search_timer.setSingleShot(True)
        self._search_timer.setInterval(SEARCH_DELAY_MS)
        self._search_timer.timeout.connect(self._apply_filters)

        self.search = QLineEdit()
        self.search.setPlaceholderText("Search the query text…")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(lambda _t: self._search_timer.start())
        self.clear_btn = QPushButton("Clear filters")
        self.clear_btn.clicked.connect(self._clear_filters)
        self.route_box, self.zone_box, self.path_box, self.verdict_box, self.time_box = (
            self._combo(o) for o in (ROUTE_OPTIONS, ZONE_OPTIONS, PATH_OPTIONS, VERDICT_OPTIONS, TIME_OPTIONS))
        self.min_sim, self.max_sim = QDoubleSpinBox(), QDoubleSpinBox()
        for box, tip in ((self.min_sim, "Lowest similarity to include (0.00 = no lower limit)"),
                         (self.max_sim, "Highest similarity to include (1.00 = no upper limit)")):
            box.setRange(0.0, 1.0)
            box.setDecimals(2)
            box.setSingleStep(0.01)
            box.setToolTip(tip)
            box.valueChanged.connect(lambda _v: self._search_timer.start())
        self.max_sim.setValue(1.0)
        self.sort_box = self._combo(SORT_OPTIONS)
        self.order_btn = QPushButton("Descending ↓")
        self.order_btn.setCheckable(True)
        self.order_btn.clicked.connect(self._toggle_order)
        self.size_box = QComboBox()
        for n in PAGE_SIZES:
            self.size_box.addItem(f"{n} per page", n)
        self.size_box.setCurrentIndex(PAGE_SIZES.index(DEFAULT_QUERY["limit"]))
        self.size_box.currentIndexChanged.connect(lambda _i: self._apply_filters())

        bar = QFrame()
        bar.setProperty("card", True)
        col = QVBoxLayout(bar)
        col.setContentsMargins(12, 10, 12, 10)
        col.setSpacing(8)
        for widgets, stretch_first in (((self.search, self.clear_btn), True),
                                       ((self.route_box, self.zone_box, self.path_box, self.verdict_box, self.time_box), False),
                                       ((QLabel("Similarity"), self.min_sim, QLabel("to"), self.max_sim, QLabel("Sort by"), self.sort_box,
                                         self.order_btn, self.size_box), False)):
            row = QHBoxLayout()
            row.setSpacing(8)
            for i, w in enumerate(widgets):
                stretch = 1 if (stretch_first and i == 0) or (not stretch_first and isinstance(w, QComboBox)) else 0
                row.addWidget(w, stretch)
            col.addLayout(row)
        self.body_layout.setContentsMargins(24, 16, 16, 8)
        self.body_layout.addWidget(bar)

        # ── result line and paging ──────────────────────────────────
        self.info = QLabel("Loading…")
        self.info.setProperty("role", "muted")
        self.filters_label = QLabel("")
        self.filters_label.setProperty("role", "faint")
        self.prev_btn, self.next_btn = QPushButton("‹ Previous"), QPushButton("Next ›")
        self.prev_btn.clicked.connect(lambda: self._page(-1))
        self.next_btn.clicked.connect(lambda: self._page(+1))
        for b in (self.prev_btn, self.next_btn):
            b.setEnabled(False)
        top = QHBoxLayout()
        top.addWidget(self.info)
        top.addWidget(self.filters_label, 1)
        top.addWidget(self.prev_btn)
        top.addWidget(self.next_btn)
        self.export_btn = QPushButton("Export CSV")
        self.export_btn.setToolTip(
            "Save every request that matches the current filters (not just this page) as a CSV file")
        self.export_btn.clicked.connect(self._export)
        self.export_note = QLabel("")
        self.export_note.setProperty("role", "faint")
        self.export_note.setWordWrap(True)
        top.addWidget(self.export_btn)

        # ── the list ────────────────────────────────────────────────
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(list(COLUMNS))
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(False)
        self.table.verticalHeader().setVisible(False)
        header = self.table.horizontalHeader()
        for c in range(len(COLUMNS)):
            header.setSectionResizeMode(c, QHeaderView.Stretch if c == 1 else QHeaderView.ResizeToContents)
        self.table.itemSelectionChanged.connect(self._on_select)
        self.empty = QLabel("")
        self.empty.setWordWrap(True)
        self.empty.setAlignment(Qt.AlignCenter)
        self.empty.setProperty("role", "muted")
        left = QWidget()
        lcol = QVBoxLayout(left)
        lcol.setContentsMargins(0, 0, 0, 0)
        lcol.setSpacing(8)
        lcol.addLayout(top)
        lcol.addWidget(self.export_note)
        lcol.addWidget(self.table, 1)
        lcol.addWidget(self.empty, 1)

        # ── the detail pane ─────────────────────────────────────────
        self.d_title = QLabel("Select a request to see it in full.")
        self.d_title.setProperty("role", "h2")
        self.d_title.setWordWrap(True)
        self.d_outcome = QLabel("")
        self.d_outcome.setWordWrap(True)
        self.d_facts, self.d_latency, self.d_entry_facts = QLabel(""), QLabel(""), QLabel("")
        for lab in (self.d_facts, self.d_latency, self.d_entry_facts):
            lab.setTextFormat(Qt.RichText)
            lab.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.d_query = self._text_box(70)
        self.d_entry_q, self.d_entry_a = self._text_box(60), self._text_box(110)
        self.d_entry_note = QLabel("")
        self.d_entry_note.setWordWrap(True)
        self.d_entry_note.setProperty("role", "muted")
        self.d_entry_parts = [self._heading("Served from this cache entry"), self.d_entry_facts, self._heading("Cached question"),
                              self.d_entry_q, self._heading("Cached answer"), self.d_entry_a, self.d_entry_note]
        inner = QWidget()
        dcol = QVBoxLayout(inner)
        dcol.setContentsMargins(14, 12, 14, 12)
        dcol.setSpacing(6)
        for w in (self.d_title, self.d_outcome, self.d_facts, self._heading("Question"), self.d_query,
                  self._heading("Time per stage"), self.d_latency, *self.d_entry_parts):
            dcol.addWidget(w)
        dcol.addStretch(1)
        right = QFrame()
        right.setProperty("card", True)
        rcol = QVBoxLayout(right)
        rcol.setContentsMargins(0, 0, 0, 0)
        rcol.addWidget(scroll_page(inner))
        self._show_detail(None)

        split = QSplitter(Qt.Horizontal)
        split.setChildrenCollapsible(False)
        split.addWidget(left)
        split.addWidget(right)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        self.body_layout.addWidget(split, 1)
        self._building = False

    # ── small widget factories ──────────────────────────────────────
    def _combo(self, options) -> QComboBox:
        box = QComboBox()
        for key, label in options:
            box.addItem(label, key)
        box.currentIndexChanged.connect(lambda _i: self._apply_filters())
        return box

    @staticmethod
    def _text_box(height: int) -> QPlainTextEdit:
        box = QPlainTextEdit()
        box.setReadOnly(True)
        box.setFixedHeight(height)
        return box

    @staticmethod
    def _heading(text: str) -> QLabel:
        lab = QLabel(text.upper())
        lab.setProperty("role", "faint")
        return lab

    # ── filters ─────────────────────────────────────────────────────
    def _read_query(self) -> dict:
        """The query described by the widgets, back on page 1."""
        lo, hi = self.min_sim.value(), self.max_sim.value()
        return clean_query({"q": self.search.text(), "route": self.route_box.currentData(), "zone": self.zone_box.currentData(),
                            "path": self.path_box.currentData(), "verdict": self.verdict_box.currentData(), "since": self.time_box.currentData(),
                            "min_sim": None if lo <= 0.0 else round(lo, 2), "max_sim": None if hi >= 1.0 else round(hi, 2), "sort": self.sort_box.currentData(),
                            "order": "asc" if self.order_btn.isChecked() else "desc", "limit": self.size_box.currentData(), "offset": 0})

    def _apply_filters(self) -> None:
        """Run when a filter changes (typing is debounced). Does nothing if the resulting query is the one already shown."""
        if self._building:
            return
        new = self._read_query()
        if {**new, "offset": 0} != {**self.query, "offset": 0}:
            self.query = new
            self.refresh(force=True)

    def _toggle_order(self) -> None:
        self.order_btn.setText("Ascending ↑" if self.order_btn.isChecked() else "Descending ↓")
        self._apply_filters()

    def _clear_filters(self) -> None:
        """Back to no filters; the sort order and page size stay as they are."""
        self._building = True
        self.search.setText("")
        for box in (self.route_box, self.zone_box, self.path_box, self.verdict_box, self.time_box):
            box.setCurrentIndex(0)
        self.min_sim.setValue(0.0)
        self.max_sim.setValue(1.0)
        self._building = False
        self._search_timer.stop()
        self._apply_filters()

    def _page(self, direction: int) -> None:
        q = clean_query(self.query)
        self.query = {**q, "offset": max(q["offset"] + direction * q["limit"], 0)}
        self.refresh(force=True)

    # ── export ──────────────────────────────────────────────────────
    def _export(self) -> None:
        """Ask where to save, then write every request matching the current filters on a worker thread."""
        default = f"routecache-requests-{datetime.now():%Y-%m-%d}.csv"
        path, _filter = QFileDialog.getSaveFileName(self, "Export requests to CSV", default, "CSV files (*.csv)")
        if not path:
            return  # cancelled
        if not path.lower().endswith(".csv"):
            path += ".csv"
        params = api_params(clean_query(self.query))  # the filters as they are now (the "last hour" cut-off included)
        client = self.ctx.client
        self.export_btn.setEnabled(False)
        self.export_note.setText("Exporting…")
        self.ctx.runner.run(lambda: export_requests(client, params, path), self._on_exported, self._on_export_error,
                            key="explorer:export")

    def _on_exported(self, res: dict) -> None:
        self.export_btn.setEnabled(True)
        self.export_note.setText(f"Exported {res['count']:,} request{'' if res['count'] == 1 else 's'} to {res['path']}"
                                 + (
                                     f". Only the first {res['count']:,} of {res['total']:,} matching requests were exported." if
                                     res["truncated"] else "."))

    def _on_export_error(self, exc: BaseException, tb: str) -> None:
        self.export_btn.setEnabled(True)
        self.export_note.setText(export_error_text(exc))

    # ── data ────────────────────────────────────────────────────────
    def fetch(self, client, settings):
        q = clean_query(self.query)                          # read once: the GUI may replace self.query while this runs
        page = client.requests(**api_params(q))
        total = page.get("total_matching", 0)
        if q["offset"] and not page.get("items") and total:  # the history shrank under us: show the last page instead
            q = {**q, "offset": (total - 1) // q["limit"] * q["limit"]}
            page = client.requests(**api_params(q))
        return list_view(page, q)

    # ── drawing ─────────────────────────────────────────────────────
    def render(self, d) -> None:
        sig = json.dumps(d, sort_keys=True, default=str)
        if sig == self._sig:
            return                                           # nothing changed: keep the selection and scroll position
        self._sig = sig
        self.render_count += 1
        self.query = {**self.query, "offset": d["offset"]}   # follow a "last page" correction made in fetch()
        info = d["info"]
        self._ids = d["ids"]
        self.info.setText(info["text"] + (f"   ·   page {info['page']} of {info['pages']}" if info["pages"] > 1 else ""))
        self.filters_label.setText("Filters: " + ", ".join(d["filters"]) if d["filters"] else "")
        self.prev_btn.setEnabled(info["has_prev"])
        self.next_btn.setEnabled(info["has_next"])
        self.table.setVisible(bool(d["rows"]))
        self.empty.setVisible(not d["rows"])
        self.empty.setText("" if d["rows"] else
                           ("No requests match these filters. Try fewer filters, or press “Clear filters”." if d["filters"]
                            else "No requests have been logged yet." if not d["total"] else "This page is past the last request."))
        if d["rows"]:
            self._fill_table(d)

    def _fill_table(self, d) -> None:
        self._building = True                                # selecting a row below must not reload the detail pane
        try:
            self.table.setRowCount(0)
            self.table.setRowCount(len(d["rows"]))
            for r, (row, tone) in enumerate(zip(d["rows"], d["tones"])):
                for c, text in enumerate(row):
                    cell = QTableWidgetItem(text)
                    if c in RIGHT_COLUMNS:
                        cell.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                    if c == 1:
                        cell.setToolTip(text)
                    if c == 5 and tone:
                        cell.setForeground(QColor(theme.PALETTE[tone]))
                    self.table.setItem(r, c, cell)
            row = select_row(d["ids"], self._selected)
            if row is None:
                self.table.clearSelection()
            else:
                self.table.selectRow(row)
        finally:
            self._building = False

    # ── the detail pane ─────────────────────────────────────────────
    def _on_select(self) -> None:
        if self._building:
            return
        row = self.table.currentRow()
        rid = self._ids[row] if 0 <= row < len(self._ids) else None
        if rid and rid != self._selected:
            self._selected = rid
            self._load_detail(rid)

    def _load_detail(self, rid: str) -> None:
        self._loading_detail = rid
        self.d_title.setText("Loading…")
        client = self.ctx.client
        self.ctx.runner.run(lambda: client.request_detail(rid), lambda item: self._on_detail(rid, item),
                            lambda exc, tb: self._on_detail_error(rid, exc), key="explorer:detail")

    def _on_detail(self, rid: str, item: dict) -> None:
        if rid != self._selected:
            return                                           # the user has moved on to another row
        self._loading_detail = None
        try:
            self._show_detail(detail_view(item))
        except Exception as e:                               # a rendering bug must not take the window down
            log.exception("explorer detail failed")
            self.d_title.setText(f"This request could not be displayed ({type(e).__name__}: {e}).")

    def _on_detail_error(self, rid: str, exc: BaseException) -> None:
        if rid == self._selected:
            self._loading_detail = None
            self._show_detail(None, detail_error_text(exc))

    def _show_detail(self, v: dict | None, message: str = "") -> None:
        """Fill the pane from detail_view() output; None shows the hint (or `message`) and hides everything else."""
        show = v is not None
        self.d_title.setText(f"Request {v['id'][:8]}…" if v else message or "Select a request to see it in full.")
        self.d_outcome.setText(v["outcome"] if v else "")
        self.d_facts.setText(facts_html(v["facts"]) if v else "")
        self.d_latency.setText(facts_html(v["latency"]) if v else "")
        self.d_query.setPlainText(v["query"] if v else "")
        entry = v["entry"] if v else None
        for w in (self.d_facts, self.d_latency, self.d_query, self.d_outcome):
            w.setVisible(show)
        for w in self.d_entry_parts:
            w.setVisible(entry is not None and not entry["missing"])
        self.d_entry_note.setVisible(entry is not None and entry["missing"])
        if entry and not entry["missing"]:
            self.d_entry_facts.setText(facts_html(entry["facts"]))
            self.d_entry_q.setPlainText(entry["question"])
            self.d_entry_a.setPlainText(entry["answer"])
        elif entry:
            self.d_entry_note.setText("The cache entry this request was served from is no longer stored, so its answer cannot be shown.")


def detail_error_text(exc: BaseException) -> str:
    if isinstance(exc, BackendUnreachable):
        return "Cannot reach the backend."
    if isinstance(exc, ApiError):
        return "This request is no longer in the database." if getattr(exc, "status", None) == 404 else exc.user_message()
    return f"Could not load this request ({type(exc).__name__}: {exc})."