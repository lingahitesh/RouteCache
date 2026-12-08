"""
RouteCache Dashboard — desktop entry point.

    python run_frontend.py                      start the dashboard
    python run_frontend.py --url 127.0.0.1:9000 use another backend address (remembered next time)
    python run_frontend.py --check              print an environment + connection report and exit (no window)
    python run_frontend.py --reset-settings     ignore saved settings for this run and overwrite them on exit
    python run_frontend.py --debug              verbose logging

Developer option:  --screenshot out.png   render the window once, save it, and quit (used for documentation/CI)

Until the main window arrives in Stage 4, this starts a small "setup check" window that shows live connection
status. It is replaced automatically as soon as frontend/main_window.py exists.
Log file: see frontend/settings.py (dashboard.log next to settings.json).
"""
from __future__ import annotations

import argparse
import importlib
import logging
import logging.handlers
import platform
import sys
import threading
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from frontend.api_client import RouteCacheClient                      # noqa: E402  (no Qt needed)
from frontend.settings import Settings, log_path, settings_path        # noqa: E402

APP_NAME = "RouteCache Dashboard"
log = logging.getLogger("routecache.dashboard")


# ── logging ──────────────────────────────────────────────────────────
def setup_logging(debug: bool) -> None:
    level = logging.DEBUG if debug else logging.INFO
    root = logging.getLogger()
    root.setLevel(level)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    root.addHandler(console)
    try:
        log_path().parent.mkdir(parents=True, exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(log_path(), maxBytes=512_000, backupCount=2, encoding="utf-8")
        fh.setFormatter(fmt)
        root.addHandler(fh)
    except OSError as e:                                               # logging must never block startup
        print(f"Warning: cannot write log file ({e})", file=sys.stderr)
    logging.getLogger("urllib3").setLevel(logging.WARNING)


# ── environment report (--check) ─────────────────────────────────────
def environment_report(url: str) -> int:
    ok = True
    print(f"\n{APP_NAME} — environment check\n" + "-" * 60)
    print(f"Python        {platform.python_version()} ({platform.system()} {platform.machine()})")
    print(f"Settings      {settings_path()}")
    try:
        import PySide6
        from PySide6 import QtCore
        print(f"PySide6       {PySide6.__version__} (Qt {QtCore.qVersion()})")
        try:
            from PySide6 import QtCharts  # noqa: F401
            print("QtCharts      available")
        except ImportError as e:
            ok = False
            print(f"QtCharts      MISSING ({e}) — run: pip install --force-reinstall PySide6")
    except ImportError as e:
        ok = False
        print(f"PySide6       MISSING ({e})\n              {pyside_install_hint()}")
    st = RouteCacheClient(url).probe()
    mark = "ok" if st.ok else "NOT REACHABLE"
    print(f"Backend       {url}  ->  {st.state} [{mark}]  {st.detail}")
    if st.ok:
        print(f"              latency {st.latency_ms} ms, cache {st.cache}, models {', '.join(st.models) or '-'}, "
              f"analytics routes {'present' if st.analytics_available else 'MISSING (see INTEGRATION.md, Stage 1)'}")
        ok = ok and bool(st.analytics_available)
    else:
        ok = False
    print("-" * 60 + ("\nAll good.\n" if ok else "\nProblems found (see above).\n"))
    return 0 if ok else 1


def pyside_install_hint() -> str:
    return ("Install it with:  pip install PySide6   "
            "(use a virtual environment for the dashboard; if pip finds no matching version, "
            "create the environment with Python 3.12 or 3.13).")


# ── error handling ───────────────────────────────────────────────────
_in_hook = threading.local()


def install_exception_hooks(QMessageBox, QApplication) -> None:
    """Log every unhandled error and tell the user, instead of letting Qt abort silently."""

    def show(exc_type, exc, tb):
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        log.error("Unhandled exception:\n%s", text)
        if getattr(_in_hook, "busy", False) or QApplication.instance() is None:
            return
        if threading.current_thread() is not threading.main_thread():
            return                                              # logged; widgets may only be touched from the GUI thread
        _in_hook.busy = True
        try:
            box = QMessageBox(QMessageBox.Critical, APP_NAME, "Something went wrong.\n\n"
                              f"{exc_type.__name__}: {exc}\n\nThe dashboard will keep running. "
                              f"Details were written to:\n{log_path()}")
            box.setDetailedText(text)
            box.exec()
        finally:
            _in_hook.busy = False

    sys.excepthook = show
    threading.excepthook = lambda a: show(a.exc_type, a.exc_value, a.exc_traceback)


# ── placeholder window (until Stage 4) ───────────────────────────────
def build_shell_window(settings: Settings, client: RouteCacheClient):
    from PySide6.QtCore import QObject, QRunnable, QThreadPool, QTimer, Qt, Signal
    from PySide6.QtWidgets import (QFormLayout, QFrame, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QPushButton,
                                   QVBoxLayout, QWidget)

    COLORS = {"online": "#3fb950", "degraded": "#d29922", "offline": "#f85149", "checking": "#8b949e"}

    class Signals(QObject):
        done = Signal(object)

    class ProbeTask(QRunnable):
        def __init__(self, cl: RouteCacheClient, signals: Signals):
            super().__init__()
            self.cl, self.signals = cl, signals

        def run(self):
            self.signals.done.emit(self.cl.probe())

    class ShellWindow(QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle(APP_NAME)
            self._busy = False
            self.signals = Signals()
            self.signals.done.connect(self._on_status)
            self.last_status = None

            root = QWidget()
            lay = QVBoxLayout(root)
            lay.setContentsMargins(32, 28, 32, 28)
            lay.setSpacing(16)
            title = QLabel(APP_NAME)
            title.setStyleSheet("font-size: 22px; font-weight: 600;")
            sub = QLabel("Setup check. The analytics pages arrive in the next stages; "
                         "this window confirms the dashboard can reach your backend.")
            sub.setWordWrap(True)
            sub.setStyleSheet("color: #8b949e;")
            lay.addWidget(title)
            lay.addWidget(sub)

            row = QHBoxLayout()
            self.url = QLineEdit(settings.server_url)
            self.url.setPlaceholderText("http://127.0.0.1:8000")
            self.url.returnPressed.connect(self.connect_now)
            btn = QPushButton("Connect")
            btn.clicked.connect(self.connect_now)
            row.addWidget(QLabel("Server"))
            row.addWidget(self.url, 1)
            row.addWidget(btn)
            lay.addLayout(row)

            card = QFrame()
            card.setObjectName("card")
            card.setStyleSheet("#card { border: 1px solid #30363d; border-radius: 8px; background: #161b22; }")
            cl = QVBoxLayout(card)
            cl.setContentsMargins(20, 18, 20, 18)
            head = QHBoxLayout()
            self.dot = QLabel("●")
            self.state = QLabel("Checking…")
            self.state.setStyleSheet("font-size: 16px; font-weight: 600;")
            head.addWidget(self.dot)
            head.addWidget(self.state)
            head.addStretch(1)
            cl.addLayout(head)
            self.detail = QLabel("")
            self.detail.setWordWrap(True)
            self.detail.setStyleSheet("color: #8b949e;")
            cl.addWidget(self.detail)
            form = QFormLayout()
            form.setHorizontalSpacing(24)
            self.f_latency, self.f_cache, self.f_models, self.f_analytics = (QLabel("–") for _ in range(4))
            for text, w in (("Latency", self.f_latency), ("Cache", self.f_cache),
                            ("Models", self.f_models), ("Analytics API", self.f_analytics)):
                form.addRow(text, w)
            cl.addLayout(form)
            lay.addWidget(card)
            lay.addStretch(1)
            foot = QLabel(f"Auto-refresh every {settings.refresh_seconds} s · settings: {settings_path()}")
            foot.setStyleSheet("color: #6e7681; font-size: 11px;")
            foot.setTextInteractionFlags(Qt.TextSelectableByMouse)
            lay.addWidget(foot)
            self.setCentralWidget(root)
            self._paint("checking", "Checking…", "")

            self.timer = QTimer(self)
            self.timer.timeout.connect(self.probe)
            self.timer.start(settings.refresh_seconds * 1000)
            QTimer.singleShot(0, self.probe)

        # -- behaviour
        def connect_now(self):
            client.set_base_url(self.url.text())
            settings.server_url = client.base_url
            self.url.setText(client.base_url)
            self._paint("checking", "Checking…", "")
            self.probe()

        def probe(self):
            if self._busy:
                return                                                   # never stack probes on a slow server
            self._busy = True
            QThreadPool.globalInstance().start(ProbeTask(client, self.signals))

        def _on_status(self, st):
            self._busy = False
            self.last_status = st
            title = {"online": "Connected", "degraded": "Connected — degraded", "offline": "Not connected"}[st.state]
            state, detail = st.state, st.detail
            if st.ok and st.analytics_available is False:               # up, but the dashboard's data source is missing
                state, title = "degraded", "Connected — analytics unavailable"
                detail = ("The server is running but has no /v1/analytics routes. Add the analytics router to "
                          "app/main.py and restart the server (INTEGRATION.md, Stage 1).")
            self._paint(state, title, detail)
            self.f_latency.setText(f"{st.latency_ms} ms" if st.latency_ms is not None else "–")
            self.f_cache.setText(st.cache or "–")
            self.f_models.setText(", ".join(st.models) or "–")
            a = st.analytics_available
            self.f_analytics.setText("–" if a is None else "available" if a else "MISSING — add the analytics router (Stage 1)")

        def _paint(self, state: str, title: str, detail: str):
            self.dot.setStyleSheet(f"color: {COLORS[state]}; font-size: 18px;")
            self.state.setText(title)
            self.detail.setText(detail)

        def closeEvent(self, e):
            self.timer.stop()
            QThreadPool.globalInstance().waitForDone(3000)
            super().closeEvent(e)

    return ShellWindow()


def load_main_window(settings: Settings, client: RouteCacheClient):
    """Use the real dashboard once it exists; otherwise the setup-check window."""
    try:
        module = importlib.import_module("frontend.main_window")        # created in Stage 4
    except ModuleNotFoundError as e:
        if e.name != "frontend.main_window":                           # a real import error inside it must surface
            raise
        return build_shell_window(settings, client)
    return module.MainWindow(settings, client)


# ── appearance ───────────────────────────────────────────────────────
def apply_theme(app, QPalette, QColor) -> None:
    try:
        theme = importlib.import_module("frontend.theme")                # created in Stage 4
        theme.apply(app)
        return
    except ModuleNotFoundError as e:
        if e.name != "frontend.theme":
            raise
    app.setStyle("Fusion")
    p = QPalette()
    for role, col in ((QPalette.Window, "#0d1117"), (QPalette.WindowText, "#e6edf3"), (QPalette.Base, "#161b22"),
                      (QPalette.AlternateBase, "#0d1117"), (QPalette.Text, "#e6edf3"), (QPalette.Button, "#21262d"),
                      (QPalette.ButtonText, "#e6edf3"), (QPalette.Highlight, "#1f6feb"),
                      (QPalette.HighlightedText, "#ffffff"), (QPalette.ToolTipBase, "#161b22"),
                      (QPalette.ToolTipText, "#e6edf3"), (QPalette.PlaceholderText, "#6e7681")):
        p.setColor(role, QColor(col))
    app.setPalette(p)


# ── main ─────────────────────────────────────────────────────────────
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=APP_NAME)
    ap.add_argument("--url", help="backend address, e.g. http://127.0.0.1:8000")
    ap.add_argument("--check", action="store_true", help="print an environment/connection report and exit")
    ap.add_argument("--reset-settings", action="store_true")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--screenshot", metavar="PNG", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    setup_logging(args.debug)
    settings = Settings().normalise() if args.reset_settings else Settings.load()
    if args.url:
        settings.server_url = args.url
        settings.normalise()
    if args.check:
        return environment_report(settings.server_url)

    try:
        from PySide6.QtCore import QTimer
        from PySide6.QtGui import QColor, QPalette
        from PySide6.QtWidgets import QApplication, QMessageBox
    except ImportError as e:
        print(f"\nPySide6 is not installed in this Python environment ({e}).\n{pyside_install_hint()}\n", file=sys.stderr)
        return 2

    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName(APP_NAME)
    app.setOrganizationName("RouteCache")
    apply_theme(app, QPalette, QColor)
    install_exception_hooks(QMessageBox, QApplication)

    client = RouteCacheClient(settings.server_url)
    log.info("Starting %s -> %s", APP_NAME, client.base_url)
    win = load_main_window(settings, client)
    win.resize(settings.window_width, settings.window_height)
    if settings.window_x is not None and settings.window_y is not None:
        win.move(settings.window_x, settings.window_y)
    win.show()
    if settings.window_maximized:
        win.showMaximized()

    if args.screenshot:                                                 # let one probe finish, grab, quit
        def snap():
            win.grab().save(args.screenshot)
            app.quit()
        QTimer.singleShot(1500, snap)

    code = app.exec()
    if not win.isMaximized():
        g = win.geometry()
        settings.window_width, settings.window_height = g.width(), g.height()
        settings.window_x, settings.window_y = g.x(), g.y()
    settings.window_maximized = win.isMaximized()
    try:
        if not args.screenshot:
            settings.save()
    except OSError as e:
        log.warning("Could not save settings: %s", e)
    return code


if __name__ == "__main__":
    sys.exit(main())