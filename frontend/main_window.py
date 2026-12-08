"""
Main window: sidebar navigation, header, connection status, and the page stack.

    MainWindow(settings, client)          created by run_frontend.py (it is picked up automatically)

How it fits together
  * Pages are created lazily the first time they are opened. A page whose module does not exist yet shows a
    "planned" placeholder; a page whose module exists but fails to import shows an error card instead of
    taking the whole window down.
  * One timer drives everything: every `refresh_seconds` it probes the backend (connection pill, banner) and
    refreshes the CURRENT page only. Hidden pages do not poll.
  * All network work runs on worker threads via TaskRunner; this class only reacts to results.

Shortcuts: Ctrl+1..8 pages, F5 / Ctrl+R refresh, Ctrl+P pause or resume auto-refresh, Ctrl+, settings.
"""
from __future__ import annotations

import html
import importlib
import logging
import time
import traceback
from dataclasses import dataclass

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QButtonGroup, QDialog, QFrame, QHBoxLayout, QLabel, QMainWindow, QPushButton,
                               QStackedWidget, QVBoxLayout, QWidget)

from frontend import theme
from frontend.api_client import HealthStatus, RouteCacheClient
from frontend.pages.base import ErrorPage, Page, PageContext, PlaceholderPage
from frontend.settings import Settings
from frontend.settings_dialog import SettingsDialog
from frontend.widgets import FadeStack
from frontend.workers import TaskRunner

log = logging.getLogger("routecache.dashboard")
APP_NAME = "RouteCache Dashboard"


@dataclass(frozen=True)
class PageSpec:
    key: str
    title: str
    subtitle: str
    module: str                  # frontend/pages/<module>.py
    cls: str                     # class inside that module
    stage: int                   # build stage that delivers it (shown on placeholders)
    section: str
    bullets: tuple[str, ...]


PAGES: tuple[PageSpec, ...] = (
    PageSpec("overview", "Overview", "Key metrics at a glance", "overview", "OverviewPage", 5, "MONITOR",
             ("KPI cards: requests, hit rate, verified-hit rate, cost saved, p95 latency, verifier rejections",
              "Cost vs baseline over time, route mix, hit rate over time",
              "Data-quality warnings found in your logs")),
    PageSpec("cache", "Cache Analytics", "Similarity, zones and thresholds", "cache_analytics", "CacheAnalyticsPage", 6,
             "MONITOR", ("Similarity distribution by SERVE / VERIFY / MISS zone with t_low and t_high marked",
                         "Cache size, reuse, duplicates, top reused entries", "Threshold history")),
    PageSpec("routing", "Routing", "Small vs large model decisions", "routing", "RoutingPage", 6, "MONITOR",
             ("Cache vs small vs large model split", "Router confidence score distribution",
              "Routing decisions over time")),
    PageSpec("performance", "Performance", "Latency by stage and path", "performance", "PerformancePage", 7, "MONITOR",
             ("p50 / p95 / p99 latency", "Time spent in embedding, FAISS lookup, risk, verification, routing, model",
              "Latency of direct hits vs verified hits vs model calls")),
    PageSpec("cost", "Cost Analysis", "Actual vs baseline cost", "cost", "CostPage", 7, "MONITOR",
             ("Actual vs always-large baseline cost", "Cumulative savings over time", "Cost per route")),
    PageSpec("risk", "Risk & Verification", "Risk flags and verifier decisions", "risk_verification",
             "RiskVerificationPage", 8, "MONITOR",
             ("How often each risk flag fires", "SAFE vs UNSAFE verifier decisions and scores",
              "Verifier rejection rate by similarity")),
    PageSpec("explorer", "Request Explorer", "Search and inspect individual requests", "explorer", "ExplorerPage", 9,
             "INVESTIGATE", ("Searchable, filterable, sortable request history",
                             "Full detail for one request, including the cached answer it was served from")),
    PageSpec("playground", "Live Playground", "Send a query and inspect the routing", "playground", "PlaygroundPage",
             10, "INVESTIGATE", ("Type a query, send it through RouteCache, see the answer",
                                 "Zone, similarity, verifier verdict, route, cost and latency of that request")),
)
SPEC_BY_KEY = {p.key: p for p in PAGES}
STATE_COLORS = {"online": "good", "degraded": "warn", "offline": "bad", "checking": "faint"}


def _elide(label: QLabel, text: str, width: int) -> None:
    label.setText(label.fontMetrics().elidedText(text, Qt.ElideMiddle, width))
    label.setToolTip(text)


class MainWindow(QMainWindow):
    def __init__(self, settings: Settings, client: RouteCacheClient):
        super().__init__()
        self.settings, self.client = settings, client
        self.runner = TaskRunner(self)
        self.ctx = PageContext(client, settings, self.runner)
        self._pages: dict[str, Page] = {}
        self._status: HealthStatus | None = None
        self._probing = False
        self._current: str | None = None
        self.setWindowTitle(APP_NAME)
        self.setMinimumSize(1040, 680)

        root = QWidget()
        outer = QHBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self._build_sidebar())
        outer.addWidget(self._build_main(), 1)
        self.setCentralWidget(root)
        self.statusBar().setSizeGripEnabled(False)
        self._build_shortcuts()

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(settings.refresh_seconds * 1000)
        self._paint_status(None)
        start = settings.last_page if settings.last_page in SPEC_BY_KEY else "overview"
        self.show_page(start)
        QTimer.singleShot(0, self.probe)

    # ── construction ────────────────────────────────────────────────
    def _build_sidebar(self) -> QWidget:
        side = QFrame()
        side.setObjectName("sidebar")
        side.setFixedWidth(224)
        lay = QVBoxLayout(side)
        lay.setContentsMargins(0, 18, 0, 14)
        lay.setSpacing(0)
        brand = QLabel("RouteCache")
        brand.setObjectName("brand")
        sub = QLabel("Analytics Dashboard")
        sub.setObjectName("brandSub")
        for w in (brand, sub):
            w.setContentsMargins(20, 0, 12, 0)
            lay.addWidget(w)
        lay.addSpacing(18)

        self._nav = QButtonGroup(self)
        self._nav.setExclusive(True)
        self._nav_buttons: dict[str, QPushButton] = {}
        section = None
        for i, spec in enumerate(PAGES):
            if spec.section != section:
                section = spec.section
                lay.addSpacing(8)
                s = QLabel(section)
                s.setObjectName("sidebarSection")
                s.setContentsMargins(24, 0, 0, 4)
                lay.addWidget(s)
            b = QPushButton(spec.title.replace("&", "&&"))     # a single & would become a keyboard-shortcut marker
            b.setProperty("nav", True)
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            b.setToolTip(f"{spec.subtitle}  (Ctrl+{i + 1})")
            b.clicked.connect(lambda _=False, k=spec.key: self.show_page(k))
            self._nav.addButton(b)
            self._nav_buttons[spec.key] = b
            lay.addWidget(b)
        lay.addStretch(1)

        foot = QFrame()
        fl = QVBoxLayout(foot)
        fl.setContentsMargins(20, 0, 12, 0)
        fl.setSpacing(3)
        cap = QLabel("BACKEND")
        cap.setObjectName("sidebarSection")
        self.foot_url = QLabel()
        self.foot_url.setProperty("role", "muted")
        self.foot_state = QLabel()
        self.foot_state.setTextFormat(Qt.RichText)
        for w in (cap, self.foot_url, self.foot_state):
            fl.addWidget(w)
        lay.addWidget(foot)
        return side

    def _build_main(self) -> QWidget:
        main = QWidget()
        lay = QVBoxLayout(main)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        header = QFrame()
        header.setObjectName("header")
        header.setFixedHeight(76)
        hl = QHBoxLayout(header)
        hl.setContentsMargins(24, 0, 24, 0)
        hl.setSpacing(10)
        titles = QVBoxLayout()
        titles.setSpacing(1)
        titles.addStretch(1)
        self.title = QLabel()
        self.title.setProperty("role", "h1")
        self.subtitle = QLabel()
        self.subtitle.setProperty("role", "muted")
        titles.addWidget(self.title)
        titles.addWidget(self.subtitle)
        titles.addStretch(1)
        hl.addLayout(titles, 1)

        self.updated = QLabel("")
        self.updated.setProperty("role", "faint")
        self.updated.setMinimumWidth(118)                              # room for "Updated 12:34:56" without clipping
        self.updated.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.pill = QLabel()
        self.pill.setObjectName("pill")
        self.pill.setTextFormat(Qt.RichText)
        self.pill.setMinimumWidth(215)                                 # fits the longest status text
        self.pill.setAlignment(Qt.AlignCenter)
        self.auto_btn = QPushButton("Auto-refresh")
        self.auto_btn.setProperty("toggle", True)
        self.auto_btn.setCheckable(True)
        self.auto_btn.setChecked(True)
        self.auto_btn.setToolTip("Pause or resume automatic refresh (Ctrl+P)")
        self.auto_btn.toggled.connect(self._on_auto_toggled)
        refresh = QPushButton("Refresh")
        refresh.setToolTip("Refresh now (F5)")
        refresh.clicked.connect(self.refresh_now)
        gear = QPushButton("Settings")
        gear.setToolTip("Settings (Ctrl+,)")
        gear.clicked.connect(self.open_settings)
        for w in (self.updated, self.pill, self.auto_btn, refresh, gear):
            hl.addWidget(w, 0, Qt.AlignVCenter)
        lay.addWidget(header)

        self.banner = QLabel()
        self.banner.setObjectName("banner")
        self.banner.setWordWrap(True)
        self.banner.hide()
        lay.addWidget(self.banner)
        self.stack = FadeStack()
        lay.addWidget(self.stack, 1)
        return main

    def _build_shortcuts(self) -> None:
        for i, spec in enumerate(PAGES[:9]):
            QShortcut(QKeySequence(f"Ctrl+{i + 1}"), self, activated=lambda k=spec.key: self.show_page(k))
        for seq in ("F5", "Ctrl+R"):
            QShortcut(QKeySequence(seq), self, activated=self.refresh_now)
        QShortcut(QKeySequence("Ctrl+P"), self, activated=lambda: self.auto_btn.toggle())
        QShortcut(QKeySequence("Ctrl+,"), self, activated=self.open_settings)

    # ── pages ───────────────────────────────────────────────────────
    def page(self, key: str) -> Page:
        """The page for `key`, created on first use."""
        if key not in self._pages:
            spec = SPEC_BY_KEY[key]
            p = self._make_page(spec)
            p.refreshed.connect(lambda ts, k=key: self._on_page_refreshed(k, ts))
            p.loading.connect(lambda on, k=key: self._on_page_loading(k, on))
            self._pages[key] = p
            self.stack.addWidget(p)
        return self._pages[key]

    def current_page(self) -> Page | None:
        return self._pages.get(self._current) if self._current else None

    def _make_page(self, spec: PageSpec) -> Page:
        mod_name = f"frontend.pages.{spec.module}"
        try:
            module = importlib.import_module(mod_name)
        except ModuleNotFoundError as e:
            if e.name == mod_name:                                   # simply not built yet
                return PlaceholderPage(self.ctx, spec.key, spec.title, spec.subtitle, spec.stage, list(spec.bullets))
            return self._error_page(spec, e)                         # a dependency of the page is missing
        except Exception as e:                                       # syntax error etc. inside the page module
            return self._error_page(spec, e)
        try:
            page = getattr(module, spec.cls)(self.ctx)
        except Exception as e:
            return self._error_page(spec, e)
        page.key, page.title, page.subtitle = spec.key, spec.title, spec.subtitle
        return page

    def _error_page(self, spec: PageSpec, exc: BaseException) -> Page:
        text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        log.error("Page %s failed to load:\n%s", spec.key, text)
        return ErrorPage(self.ctx, spec.key, spec.title, spec.subtitle, text[-1800:])

    def show_page(self, key: str) -> None:
        if key not in SPEC_BY_KEY:
            return
        spec = SPEC_BY_KEY[key]
        page = self.page(key)
        self._current = key
        self.settings.last_page = key
        self.stack.fade_to(page)
        self._nav_buttons[key].setChecked(True)
        self.title.setText(spec.title)
        self.subtitle.setText(spec.subtitle)
        self.setWindowTitle(f"{APP_NAME} — {spec.title}")
        self._show_updated(page.last_ok, page.busy)
        page.on_activated()

    # ── refresh / connection ────────────────────────────────────────
    def probe(self) -> None:
        if self._probing:
            return
        self._probing = True
        self.runner.run(self.client.probe, self._on_probe, self._on_probe_error, key="probe")

    def _on_probe_error(self, exc: BaseException, tb: str) -> None:
        self._probing = False
        log.error("Probe crashed:\n%s", tb)
        self._on_probe(HealthStatus("offline", f"Connection check failed: {exc}"), from_error=True)

    def _on_probe(self, st: HealthStatus, from_error: bool = False) -> None:
        self._probing = False
        prev, self._status = self._status, st
        self._paint_status(st)
        if prev is not None and not prev.ok and st.ok:               # server just came back: reload what is on screen
            page = self.current_page()
            if page:
                page.refresh(force=True)

    def _tick(self) -> None:
        self.probe()
        if self.auto_btn.isChecked() and (self._status is None or self._status.ok):
            page = self.current_page()
            if page:
                page.refresh()

    def refresh_now(self) -> None:
        self.probe()
        page = self.current_page()
        if page:
            page.refresh(force=True)

    def _on_auto_toggled(self, on: bool) -> None:
        self.auto_btn.setText("Auto-refresh" if on else "Paused")
        self.statusBar().showMessage("Auto-refresh resumed" if on else "Auto-refresh paused", 2500)

    def _on_page_refreshed(self, key: str, ts: float) -> None:
        if key == self._current:
            self._show_updated(ts, False)

    def _on_page_loading(self, key: str, on: bool) -> None:
        if key == self._current:
            page = self._pages[key]
            self._show_updated(page.last_ok, on)

    def _show_updated(self, ts: float | None, loading: bool) -> None:
        if loading:
            self.updated.setText("Updating…")
        elif ts:
            self.updated.setText("Updated " + time.strftime("%H:%M:%S", time.localtime(ts)))
        else:
            self.updated.setText("")

    def _paint_status(self, st: HealthStatus | None) -> None:
        state = st.state if st else "checking"
        color = theme.PALETTE[STATE_COLORS[state]]
        if st is None:
            text, banner = "Checking…", None
        elif st.state == "offline":
            text, banner = "Not connected", ("bad", st.detail)
        elif st.analytics_available is False:
            text, banner = "Connected · no analytics", ("warn",
                "The server is running but has no /v1/analytics routes. Add the analytics router to app/main.py "
                "and restart the server (INTEGRATION.md, Stage 1).")
        elif st.state == "degraded":
            text, banner = f"Degraded · {st.latency_ms} ms", ("warn", f"The backend reports a problem: {st.detail}")
        else:
            text, banner = f"Connected · {st.latency_ms:.0f} ms", None
        dot = f'<span style="color:{color}">●</span>'
        self.pill.setText(f"{dot}&nbsp;&nbsp;{html.escape(text)}")
        self.foot_state.setText(f"{dot}&nbsp;&nbsp;{html.escape(text.split(' · ')[0])}")
        _elide(self.foot_url, self.client.base_url, 190)
        if banner:
            self.banner.setProperty("level", banner[0])
            self.banner.setText(banner[1])
            self.banner.show()
            theme.repolish(self.banner)
        else:
            self.banner.hide()

    # ── settings ────────────────────────────────────────────────────
    def open_settings(self) -> None:
        dlg = SettingsDialog(self.settings, self.runner, self)
        if dlg.exec() != QDialog.Accepted:
            return
        if not dlg.apply_to(self.settings):
            return
        self.client.set_base_url(self.settings.server_url)
        self._timer.setInterval(self.settings.refresh_seconds * 1000)
        try:
            self.settings.save()
        except OSError as e:
            log.warning("Could not save settings: %s", e)
        for key, page in self._pages.items():
            if key == self._current:
                page.on_settings_changed()
            else:
                page.last_ok = None                                  # reload when next opened
        self._status = None
        self._paint_status(None)
        self.probe()
        self.statusBar().showMessage("Settings saved", 2500)

    # ── lifecycle ───────────────────────────────────────────────────
    def closeEvent(self, event) -> None:
        self._timer.stop()
        self.runner.shutdown(3000)
        super().closeEvent(event)