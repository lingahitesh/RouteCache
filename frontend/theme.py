"""
Visual theme: one dark palette, semantic chart colors, and the application stylesheet.

    theme.apply(app)            called once by run_frontend.py
    theme.PALETTE / SERIES      colors for widgets and charts (hex strings)
    theme.qcolor("good")        QColor by palette name, series name or hex
    theme.repolish(widget)      re-evaluate the stylesheet after changing a dynamic property

Widgets are styled through dynamic properties rather than subclasses:
    QPushButton[primary="true"]   accent button        QFrame[card="true"]    raised panel
    QLabel[role="h1|h2|muted|faint|kpi"]               #banner[level="info|warn|bad|good"]
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPainter, QPalette, QPen, QPixmap

PALETTE = {
    "bg": "#0d1117", "panel": "#161b22", "panel2": "#1c2230", "hover": "#21262d", "border": "#30363d",
    "text": "#e6edf3", "muted": "#8b949e", "faint": "#6e7681",
    "accent": "#2f81f7", "good": "#3fb950", "warn": "#d29922", "bad": "#f85149", "violet": "#a371f7",
}

# Semantic colors used by every chart so the same thing is always the same color.
SERIES = {
    "cache_direct": "#3fb950", "cache_verified": "#2f81f7", "model": "#a371f7",
    "small": "#d29922", "large": "#a371f7", "cache": "#3fb950",
    "actual": "#3fb950", "baseline": "#8b949e", "saved": "#2f81f7",
    "SERVE": "#3fb950", "VERIFY": "#d29922", "MISS": "#8b949e",
    "SAFE": "#3fb950", "UNSAFE": "#f85149",
    "p50": "#2f81f7", "p95": "#d29922", "p99": "#f85149",
}
FONT_FAMILIES = ["Segoe UI Variable Text", "Segoe UI", "Inter", "SF Pro Text", "Helvetica Neue", "Arial"]


def qcolor(name: str) -> QColor:
    return QColor(PALETTE.get(name) or SERIES.get(name) or name)


def repolish(widget) -> None:
    widget.style().unpolish(widget)
    widget.style().polish(widget)
    widget.update()


def _check_icon() -> str:
    """White tick used inside checked checkboxes (QSS can only reference image files)."""
    path = Path(tempfile.gettempdir()) / "routecache_dashboard_check.png"
    if not path.exists():
        pm = QPixmap(16, 16)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor("white"), 2.2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.drawPolyline([QPointF(3.8, 8.4), QPointF(6.8, 11.4), QPointF(12.2, 4.8)])
        p.end()
        pm.save(str(path))
    return path.as_posix()


def _stylesheet() -> str:
    c = PALETTE
    tick = _check_icon()
    return f"""
QWidget {{ color: {c['text']}; }}
QMainWindow, QDialog, QStackedWidget, #page {{ background: {c['bg']}; }}
QToolTip {{ background: {c['panel2']}; color: {c['text']}; border: 1px solid {c['border']}; padding: 4px 6px; }}

/* ---- sidebar ---- */
#sidebar {{ background: {c['panel']}; border-right: 1px solid {c['border']}; }}
#brand {{ font-size: 15px; font-weight: 600; letter-spacing: 0.3px; }}
#brandSub {{ color: {c['muted']}; font-size: 11px; }}
#sidebarSection {{ color: {c['faint']}; font-size: 10px; font-weight: 600; letter-spacing: 1.2px; }}
QPushButton[nav="true"] {{
    text-align: left; padding: 9px 14px; margin: 1px 10px; border: none; border-radius: 6px;
    background: transparent; color: {c['muted']}; font-size: 13px;
}}
QPushButton[nav="true"]:hover {{ background: {c['hover']}; color: {c['text']}; }}
QPushButton[nav="true"]:checked {{ background: {c['panel2']}; color: {c['text']}; font-weight: 600;
    border-left: 3px solid {c['accent']}; }}

/* ---- header / banner ---- */
#header {{ background: {c['bg']}; border-bottom: 1px solid {c['border']}; }}
QLabel[role="h1"] {{ font-size: 19px; font-weight: 600; }}
QLabel[role="h2"] {{ font-size: 14px; font-weight: 600; }}
QLabel[role="muted"] {{ color: {c['muted']}; }}
QLabel[role="faint"] {{ color: {c['faint']}; font-size: 11px; }}
QLabel[role="kpi"] {{ font-size: 26px; font-weight: 600; }}
QLabel[tone="good"] {{ color: {c['good']}; }}
QLabel[tone="warn"] {{ color: {c['warn']}; }}
QLabel[tone="bad"] {{ color: {c['bad']}; }}
QLabel[tone="na"] {{ color: {c['faint']}; }}
#banner {{ padding: 9px 24px; font-size: 12px; border-bottom: 1px solid {c['border']}; }}
#banner[level="info"] {{ background: #12263f; color: #9ecbff; }}
#banner[level="warn"] {{ background: #3a2f0b; color: #f2cc60; }}
#banner[level="bad"]  {{ background: #3d1418; color: #ffa198; }}
#banner[level="good"] {{ background: #0f2d1a; color: #7ee787; }}
#pill {{ border: 1px solid {c['border']}; border-radius: 11px; padding: 3px 12px; background: {c['panel']}; color: {c['muted']}; }}

/* ---- cards ---- */
QFrame[card="true"] {{ background: {c['panel']}; border: 1px solid {c['border']}; border-radius: 8px; }}
QFrame[card="true"] QLabel {{ background: transparent; }}

/* ---- inputs ---- */
QPushButton {{ background: {c['hover']}; border: 1px solid {c['border']}; border-radius: 6px; padding: 6px 14px; }}
QPushButton:hover {{ border-color: {c['muted']}; }}
QPushButton:pressed {{ background: {c['panel2']}; }}
QPushButton:disabled {{ color: {c['faint']}; }}
QPushButton[toggle="true"]:checked {{ background: {c['panel2']}; border-color: {c['accent']}; }}
QPushButton[primary="true"] {{ background: {c['accent']}; border-color: {c['accent']}; color: white; font-weight: 600; }}
QPushButton[primary="true"]:hover {{ background: #4493f8; }}
QLineEdit, QSpinBox, QComboBox, QPlainTextEdit, QTextEdit {{
    background: {c['panel']}; border: 1px solid {c['border']}; border-radius: 6px; padding: 6px 8px;
    selection-background-color: {c['accent']}; }}
QLineEdit:focus, QSpinBox:focus, QComboBox:focus, QPlainTextEdit:focus, QTextEdit:focus {{ border-color: {c['accent']}; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{ background: {c['panel']}; border: 1px solid {c['border']}; selection-background-color: {c['accent']}; }}
QCheckBox {{ spacing: 8px; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border: 1px solid {c['border']}; border-radius: 4px; background: {c['panel']}; }}
QCheckBox::indicator:checked {{ background: {c['accent']}; border-color: {c['accent']}; image: url({tick}); }}

/* ---- tables / tabs ---- */
QTableView, QTreeView, QListView {{ background: {c['panel']}; alternate-background-color: #12171f; border: 1px solid {c['border']};
    gridline-color: {c['border']}; selection-background-color: #1f3a5f; selection-color: {c['text']}; border-radius: 6px; }}
QHeaderView::section {{ background: {c['panel2']}; color: {c['muted']}; padding: 6px 8px; border: none;
    border-bottom: 1px solid {c['border']}; font-weight: 600; }}
QTabWidget::pane {{ border: 1px solid {c['border']}; border-radius: 6px; }}
QTabBar::tab {{ padding: 7px 16px; color: {c['muted']}; border-bottom: 2px solid transparent; }}
QTabBar::tab:selected {{ color: {c['text']}; border-bottom-color: {c['accent']}; }}

/* ---- scrollbars ---- */
QScrollBar:vertical {{ background: transparent; width: 11px; margin: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 11px; margin: 0; }}
QScrollBar::handle {{ background: {c['border']}; border-radius: 5px; min-height: 28px; min-width: 28px; }}
QScrollBar::handle:hover {{ background: {c['faint']}; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{ background: none; border: none; height: 0; width: 0; }}
QScrollArea {{ border: none; background: transparent; }}
QStatusBar {{ background: {c['panel']}; color: {c['muted']}; border-top: 1px solid {c['border']}; }}
"""


def apply(app) -> None:
    app.setStyle("Fusion")                       # consistent base on every OS; the stylesheet does the rest
    pal = QPalette()
    for role, name in ((QPalette.Window, "bg"), (QPalette.WindowText, "text"), (QPalette.Base, "panel"),
                       (QPalette.AlternateBase, "bg"), (QPalette.Text, "text"), (QPalette.Button, "hover"),
                       (QPalette.ButtonText, "text"), (QPalette.Highlight, "accent"), (QPalette.ToolTipBase, "panel2"),
                       (QPalette.ToolTipText, "text"), (QPalette.PlaceholderText, "faint"), (QPalette.Link, "accent")):
        pal.setColor(role, qcolor(name))
    pal.setColor(QPalette.HighlightedText, QColor("#ffffff"))
    for role in (QPalette.Text, QPalette.WindowText, QPalette.ButtonText):
        pal.setColor(QPalette.Disabled, role, qcolor("faint"))
    app.setPalette(pal)
    font = app.font()
    font.setFamilies(FONT_FAMILIES)
    font.setPointSizeF(10.0)
    app.setFont(font)
    app.setStyleSheet(_stylesheet())