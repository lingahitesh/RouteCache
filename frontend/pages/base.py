"""
Page base class. Every dashboard page subclasses `Page` and implements two methods:

    fetch(client, settings) -> data     runs on a WORKER thread: call the API, compute, return plain data.
                                        Never touch widgets here.
    render(data)                        runs on the GUI thread: update widgets from `data`.

Everything else is handled here: refreshing without freezing the window, ignoring overlapping refreshes,
dropping stale responses, keeping the last good data on screen when a refresh fails (with a banner saying
so), plain-English error messages, and the "updated at" timestamp.

Subclasses add their widgets to `self.body_layout`.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget

from frontend import theme
from frontend.api_client import AnalyticsUnavailable, ApiError, BackendUnreachable, RouteCacheClient
from frontend.settings import Settings
from frontend.workers import TaskRunner

log = logging.getLogger("routecache.dashboard.page")


@dataclass
class PageContext:
    client: RouteCacheClient
    settings: Settings
    runner: TaskRunner


class Page(QWidget):
    key = "page"
    title = "Page"
    subtitle = ""
    stale_after_s = 2.0                       # re-fetch on activation if data is older than this

    refreshed = Signal(float)                 # epoch seconds of the last successful refresh
    failed = Signal(object)                   # the exception to a failed refresh
    loading = Signal(bool)

    def __init__(self, ctx: PageContext):
        super().__init__()
        self.setObjectName("page")
        self.ctx = ctx
        self._busy = False
        self.last_data: Any = None
        self.last_ok: float | None = None
        self.last_error: BaseException | None = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.banner = QLabel()
        self.banner.setObjectName("banner")
        self.banner.setWordWrap(True)
        self.banner.hide()
        outer.addWidget(self.banner)
        self.body = QWidget()
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(24, 20, 24, 20)
        self.body_layout.setSpacing(16)
        outer.addWidget(self.body, 1)

    # ── to implement ────────────────────────────────────────────────
    def fetch(self, client: RouteCacheClient, settings: Settings) -> Any:
        raise NotImplementedError

    def render(self, data: Any) -> None:
        pass

    # ── provided ────────────────────────────────────────────────────
    @property
    def busy(self) -> bool:
        return self._busy

    @property
    def window_size(self) -> int:
        """How many recent requests to analyze (0 = all history), from Settings."""
        return self.ctx.settings.analytics_window

    def refresh(self, force: bool = False) -> None:
        if self._busy and not force:
            return                                           # never stack requests on a slow server
        self._busy = True
        self.loading.emit(True)
        client, settings = self.ctx.client, self.ctx.settings
        self.ctx.runner.run(lambda: self.fetch(client, settings), self._on_result, self._on_error, key=f"page:{self.key}")

    def on_activated(self) -> None:
        if self.last_ok is None or time.time() - self.last_ok > self.stale_after_s:
            self.refresh()

    def on_settings_changed(self) -> None:
        self.refresh(force=True)

    def show_banner(self, text: str, level: str = "info") -> None:
        self.banner.setProperty("level", level)
        self.banner.setText(text)
        self.banner.show()
        theme.repolish(self.banner)

    def hide_banner(self) -> None:
        self.banner.hide()

    # ── internals ───────────────────────────────────────────────────
    def _on_result(self, data: Any) -> None:
        self._busy = False
        self.loading.emit(False)
        try:
            self.render(data)
        except Exception as e:                               # a rendering bug must not take the window down
            log.exception("render() failed on page %s", self.key)
            self.show_banner(f"This page could not display the data ({type(e).__name__}: {e}). "
                             "Details are in the log file.", "bad")
            self.failed.emit(e)
            return
        self.last_data, self.last_ok, self.last_error = data, time.time(), None
        self.hide_banner()
        self.refreshed.emit(self.last_ok)

    def _on_error(self, exc: BaseException, tb: str) -> None:
        self._busy = False
        self.loading.emit(False)
        self.last_error = exc
        if isinstance(exc, BackendUnreachable):              # short: the window-level banner explains how to fix it
            msg, level = "Cannot reach the backend.", "bad"
        elif isinstance(exc, AnalyticsUnavailable):
            msg, level = "Analytics endpoints are not available on this server.", "bad"
        elif isinstance(exc, ApiError):
            msg, level = exc.user_message(), "bad"
        else:
            log.error("fetch() failed on page %s:\n%s", self.key, tb)
            msg, level = f"Unexpected error while loading data: {type(exc).__name__}: {exc}", "bad"
        if self.last_data is not None and self.last_ok:
            msg += f"   Showing data from {time.strftime('%H:%M:%S', time.localtime(self.last_ok))}."
            level = "warn"
        self.show_banner(msg, level)
        self.failed.emit(exc)


class PlaceholderPage(Page):
    """Shown for pages that are not built yet; says what is coming."""

    def __init__(self, ctx: PageContext, key: str, title: str, subtitle: str, stage: int, bullets: list[str]):
        super().__init__(ctx)
        self.key, self.title, self.subtitle = key, title, subtitle
        card = QFrame()
        card.setProperty("card", True)
        card.setFixedWidth(600)                               # a known width lets wrapped labels size their height correctly
        lay = QVBoxLayout(card)
        lay.setContentsMargins(28, 24, 28, 24)
        lay.setSpacing(8)
        chip = QLabel(f"PLANNED · STAGE {stage}")
        chip.setProperty("role", "faint")
        h = QLabel(title)
        h.setProperty("role", "h1")
        lay.addWidget(chip)
        lay.addWidget(h)
        what = QLabel("This page will show:")
        what.setProperty("role", "muted")
        lay.addWidget(what)
        for b in bullets:
            row = QLabel(f"•  {b}")
            row.setWordWrap(True)
            row.setFixedWidth(544)                            # card width minus margins; Qt will not size a wrapped,
            row.setFixedHeight(row.heightForWidth(544))       # centred label correctly on its own
            lay.addWidget(row)
        self.body_layout.addStretch(1)
        self.body_layout.addWidget(card, 0, Qt.AlignHCenter)
        self.body_layout.addStretch(2)

    def fetch(self, client, settings):
        return None                                           # nothing to load yet

    def on_activated(self) -> None:
        pass


class ErrorPage(Page):
    """Shown instead of a page whose module failed to import, so one broken page never blocks the rest."""

    def __init__(self, ctx: PageContext, key: str, title: str, subtitle: str, error_text: str):
        super().__init__(ctx)
        self.key, self.title, self.subtitle = key, title, subtitle
        card = QFrame()
        card.setProperty("card", True)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(24, 20, 24, 20)
        h = QLabel("This page failed to load")
        h.setProperty("role", "h2")
        lay.addWidget(h)
        t = QLabel(error_text)
        t.setWordWrap(True)
        t.setTextInteractionFlags(Qt.TextSelectableByMouse)
        t.setStyleSheet(f"color: {theme.PALETTE['muted']}; font-family: Consolas, monospace; font-size: 11px;")
        lay.addWidget(t)
        self.body_layout.addWidget(card)
        self.body_layout.addStretch(1)

    def fetch(self, client, settings):
        return None

    def on_activated(self) -> None:
        pass