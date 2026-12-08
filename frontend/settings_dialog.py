"""Settings dialog: server address, refresh interval, analysis window, playground mode, with a connection test."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QHBoxLayout, QLabel,
                               QLineEdit, QPushButton, QVBoxLayout)

from frontend import theme
from frontend.api_client import RouteCacheClient
from frontend.settings import Settings
from frontend.workers import TaskRunner

REFRESH_CHOICES = [1, 2, 3, 5, 10, 15, 30, 60]
WINDOW_CHOICES = [("Last 1,000 requests", 1000), ("Last 5,000 requests", 5000),
                  ("Last 20,000 requests", 20000), ("All history (slower)", 0)]


class SettingsDialog(QDialog):
    def __init__(self, settings: Settings, runner: TaskRunner, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setModal(True)
        self.setMinimumWidth(480)
        self._runner = runner
        lay = QVBoxLayout(self)
        lay.setContentsMargins(22, 20, 22, 18)
        lay.setSpacing(14)
        form = QFormLayout()
        form.setHorizontalSpacing(18)
        form.setVerticalSpacing(12)

        self.url = QLineEdit(settings.server_url)
        self.url.setPlaceholderText("http://127.0.0.1:8000")
        self.test_btn = QPushButton("Test")
        self.test_btn.clicked.connect(self._test)
        row = QHBoxLayout()
        row.addWidget(self.url, 1)
        row.addWidget(self.test_btn)
        form.addRow("Server address", row)
        self.result = QLabel("")
        self.result.setWordWrap(True)
        form.addRow("", self.result)

        self.refresh = QComboBox()
        for sec in sorted(set(REFRESH_CHOICES + [settings.refresh_seconds])):      # keep a hand-edited value selectable
            self.refresh.addItem(f"{sec} second" + ("" if sec == 1 else "s"), sec)
        self.refresh.setCurrentIndex(self.refresh.findData(settings.refresh_seconds))
        form.addRow("Auto-refresh every", self.refresh)

        self.window = QComboBox()
        for text, val in WINDOW_CHOICES:
            self.window.addItem(text, val)
        idx = self.window.findData(settings.analytics_window)
        if idx < 0:                                          # a value set by hand in settings.json
            self.window.addItem(f"Last {settings.analytics_window:,} requests", settings.analytics_window)
            idx = self.window.count() - 1
        self.window.setCurrentIndex(idx)
        form.addRow("Analyse", self.window)

        self.single = QCheckBox("Send only the latest message (recommended)")
        self.single.setChecked(settings.playground_single_turn)
        self.single.setToolTip("The backend cache currently ignores earlier turns of a conversation, so follow-up "
                               "questions can match an unrelated cached answer.")
        form.addRow("Live Playground", self.single)
        lay.addLayout(form)

        note = QLabel("Charts analyse only the most recent requests so refreshes stay fast.")
        note.setProperty("role", "faint")
        lay.addWidget(note)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setProperty("primary", True)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

    # ── connection test (background thread) ─────────────────────────
    def _test(self) -> None:
        self.test_btn.setEnabled(False)
        self._say("Testing…", "muted")
        probe_client = RouteCacheClient(self.url.text())
        self.url.setText(probe_client.base_url)
        self._runner.run(probe_client.probe, self._tested, key="settings-test")

    def _tested(self, st) -> None:
        self.test_btn.setEnabled(True)
        if not st.ok:
            self._say(st.detail, "bad")
        elif st.analytics_available is False:
            self._say("Connected, but the server has no analytics routes (see INTEGRATION.md, Stage 1).", "warn")
        else:
            self._say(f"Connected ({st.latency_ms} ms). {st.detail}", "good")

    def _say(self, text: str, level: str) -> None:
        color = {"muted": theme.PALETTE["muted"], "bad": theme.PALETTE["bad"], "warn": theme.PALETTE["warn"],
                 "good": theme.PALETTE["good"]}[level]
        self.result.setStyleSheet(f"color: {color};")
        self.result.setText(text)

    # ── result ──────────────────────────────────────────────────────
    def apply_to(self, settings: Settings) -> bool:
        """Copy the dialog values into `settings`; returns True if anything changed."""
        before = (settings.server_url, settings.refresh_seconds, settings.analytics_window, settings.playground_single_turn)
        settings.server_url = self.url.text()
        settings.refresh_seconds = int(self.refresh.currentData())
        settings.analytics_window = int(self.window.currentData())
        settings.playground_single_turn = self.single.isChecked()
        settings.normalise()
        return before != (settings.server_url, settings.refresh_seconds, settings.analytics_window,
                          settings.playground_single_turn)