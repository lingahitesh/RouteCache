"""
Reusable widgets for the dashboard pages.

    ElidedLabel        single-line label that shortens long text with "…" instead of widening the layout
    KpiCard / KpiGrid  headline number cards; the grid re-flows 6 -> 3 -> 2 -> 1 columns as the window narrows
    ChartCard          titled card holding one chart, or a friendly empty-state message
    WarningList        data-quality notices with severity colours
    line_chart(...)    themed line chart (value or date-time x axis), optional shaded band between two lines;
                       its tooltip appears near the closest data point and stays while the mouse stays there
    donut_chart(...)   themed donut with hover highlight and tooltips
    bar_chart(...)     grouped columns per category (latency buckets, counts), tooltip per group
    histogram_chart()  filled step histogram per series on a 0..1 axis, with dashed threshold lines
    TableCard          titled card holding a read-only table or an empty-state message
    scroll_page(...)   puts a page's content in a scroll area so small windows never clip it

Charts always use the semantic colours in theme.SERIES, so "direct hit", "verified hit", "SAFE" ... look the same
on every page.
"""
from __future__ import annotations

import math
import os
import re
from functools import partial
from typing import Callable, Sequence

from PySide6.QtCharts import (QAreaSeries, QBarCategoryAxis, QBarSeries, QBarSet, QChart, QChartView, QDateTimeAxis,
                              QLineSeries, QLogValueAxis, QPieSeries, QValueAxis)
from PySide6.QtCore import QDateTime, QMargins, QPointF, QRect, QRectF, Qt, QEasingCurve, QPropertyAnimation
from PySide6.QtGui import QCursor, QBrush, QFont, QPainter, QPen, QColor
from PySide6.QtWidgets import (QAbstractItemView, QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QScrollArea,
                               QGraphicsOpacityEffect, QSizePolicy, QStackedLayout, QStackedWidget, QTableWidget, QTableWidgetItem, QToolTip, QVBoxLayout,
                               QWidget)

from frontend import theme


# text
class ElidedLabel(QLabel):
    """
    Text that never forces its container wider.

    max_lines=1: one line, cut with "…".   max_lines=N: wraps onto up to N lines, then ends with "…".
    When (and only when) the text is cut, hovering shows the full text; an explicit tooltip is used otherwise.
    Assigning with setText() behaves like setFull(), so it is a drop-in replacement for QLabel.
    An empty label hides itself and reappears when it gets text, so it takes no space.
    """

    def __init__(self, text: str = "", mode=Qt.ElideRight, parent=None, max_lines: int = 1):
        super().__init__(parent)
        self._full, self._mode, self._lines, self._tip = "", mode, max(1, int(max_lines)), None
        self._truncated, self._key, self._auto_hidden = False, None, False
        self.setWordWrap(self._lines > 1)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.setFull(text)

    def setFull(self, text: str, tooltip: str | None = None) -> None:
        self._full, self._tip, self._key = text or "", tooltip, None
        if not self._full:
            self._auto_hidden = True
            self.hide()
        elif self._auto_hidden and self.parent() is not None:      # never show() a parentless widget: it would open its own window
            self._auto_hidden = False
            self.show()
        self._elide()

    def setText(self, text: str) -> None:                          # QLabel-compatible
        self.setFull(text)

    def full(self) -> str:
        return self._full

    def isTruncated(self) -> bool:
        return self._truncated

    def _wrap_truncate(self, fm, w: int) -> tuple[str, int]:
        line = fm.lineSpacing()
        limit = line * self._lines + 1
        height = lambda t: fm.boundingRect(0, 0, w, 100_000, int(Qt.TextWordWrap), t).height()
        h = height(self._full)
        if h <= limit:
            return self._full, max(1, round(h / line))
        lo, hi = 0, len(self._full)
        while lo < hi:                                              # longest prefix that still fits in N lines with "…"
            mid = (lo + hi + 1) // 2
            if height(self._full[:mid].rstrip() + "…") <= limit:
                lo = mid
            else:
                hi = mid - 1
        return self._full[:lo].rstrip() + "…", self._lines

    def _elide(self) -> None:
        w = max(self.width() - 2, 10)
        key = (w, self._full, self.font().toString())
        if key == self._key:
            return
        self._key = key
        fm = self.fontMetrics()
        if self._lines == 1:
            shown, used = fm.elidedText(self._full, self._mode, w), 1
        else:
            shown, used = self._wrap_truncate(fm, w)
        QLabel.setText(self, shown)
        self._truncated = shown != self._full
        self.setToolTip(self._full if self._truncated else (self._tip or ""))
        if self._lines > 1:
            self.setFixedHeight(used * fm.lineSpacing() + 2)

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        self._elide()

    def minimumSizeHint(self):
        s = super().minimumSizeHint()
        s.setWidth(10)
        return s


def _role(label: QLabel, role: str) -> QLabel:
    label.setProperty("role", role)
    return label


# KPI cards
class KpiCard(QFrame):
    def __init__(self, title: str):
        super().__init__()
        self.setProperty("card", True)
        self.setMinimumHeight(104)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 13, 16, 13)
        lay.setSpacing(3)
        self.title = _role(ElidedLabel(title), "faint")
        self.value = _role(QLabel("—"), "kpi")
        self.sub = _role(ElidedLabel(""), "muted")
        self.sub.setStyleSheet("font-size: 11px;")
        for w in (self.title, self.value, self.sub):
            lay.addWidget(w)
        lay.addStretch(1)

    def set_data(self, value: str, sub: str = "", tone: str | None = None, tooltip: str = "", title: str | None = None):
        if title is not None:
            self.title.setFull(title)
        self.value.setText(value)
        self.value.setProperty("tone", tone or ("na" if value == "—" else ""))
        theme.repolish(self.value)
        self.sub.setFull(sub)
        self.setToolTip(tooltip)


class KpiGrid(QWidget):
    """Lays KPI cards out in as many equal columns as fit (6, 3, 2 or 1)."""

    def __init__(self, cards: Sequence[QWidget], min_card_width: int = 185):
        super().__init__()
        self.cards, self.min_card_width, self._cols = list(cards), min_card_width, 0
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(12)
        self._reflow(2000)

    @property
    def columns(self) -> int:
        return self._cols

    def _choose(self, width: int) -> int:
        n = len(self.cards)
        for cols in sorted({n, 6, 3, 2, 1}, reverse=True):
            if cols <= n and n % cols == 0 and width // cols >= self.min_card_width:
                return cols
        return 1

    def _reflow(self, width: int) -> None:
        cols = self._choose(width)
        if cols == self._cols:
            return
        self._cols = cols
        while self.grid.count():
            self.grid.takeAt(0)
        for c in range(self.grid.columnCount()):   # a stretched but empty column would still be given width
            self.grid.setColumnStretch(c, 0)
        for i, c in enumerate(self.cards):
            self.grid.addWidget(c, i // cols, i % cols)
        for c in range(cols):
            self.grid.setColumnStretch(c, 1)

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        self._reflow(e.size().width())


# chart card
class EmptyState(QLabel):
    def __init__(self, text: str = "", parent=None):
        super().__init__(text, parent)
        self.setAlignment(Qt.AlignCenter)
        self.setWordWrap(True)
        self.setProperty("role", "muted")
        self.setMargin(20)


def _marker_item(m) -> tuple[QColor, str, str]:
    """(colour, label, kind) of a QtCharts legend marker; kind is 'line', 'dashed' or 'fill'."""
    brush, pen = m.brush(), m.pen()
    c = QColor(brush.color()) if brush.style() != Qt.NoBrush and brush.color().alpha() > 0 else QColor(pen.color())
    c.setAlpha(255)
    is_line = m.type() == m.LegendMarkerType.LegendMarkerTypeXY
    dashed = pen.style() in (Qt.DashLine, Qt.DotLine, Qt.DashDotLine)
    return c, m.label(), ("dashed" if is_line and dashed else "line" if is_line else "fill")


class LegendBox(QWidget):
    """Center each line of keys independently, keeping the marker next to its label."""

    GAP = 18
    LINE_GAP = 6

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self._entries = []
        self.hide()

    def set_items(self, markers) -> None:
        for entry, *_ in self._entries:
            entry.hide()
            entry.deleteLater()
        self._entries.clear()
        # Keep two short slice keys side by side in the dashboard's narrow column.
        self.setMinimumWidth(284 if any(isinstance(m.series(), QPieSeries) for m in markers) else 0)
        for marker in markers:
            color, label, kind = _marker_item(marker)
            entry = QWidget(self)
            entry.setToolTip(label)
            layout = QVBoxLayout(entry)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(1)
            key = QHBoxLayout()
            key.setSpacing(6)
            swatch = QLabel(entry)
            if kind == "fill":
                swatch.setFixedSize(10, 10)
                swatch.setStyleSheet(f"background: {color.name()}; border-radius: 2px;")
            else:
                swatch.setFixedSize(16, 3)
                swatch.setStyleSheet(f"border-top: 2px dashed {color.name()};" if kind == "dashed"
                                     else f"background: {color.name()}; border-radius: 1px;")
            text = _role(ElidedLabel(label, parent=entry), "muted")
            key.addWidget(swatch, 0, Qt.AlignVCenter)
            key.addWidget(text, 1)
            layout.addLayout(key)
            # Use a second line for slice totals only when the full keys cannot fit.
            name, value = label, ""
            if isinstance(marker.series(), QPieSeries):
                name = marker.slice().property("legendName") or label
                value = marker.slice().property("legendValue") or ""
            detail = _role(ElidedLabel(value, parent=entry), "faint")
            detail.setAlignment(Qt.AlignCenter)
            layout.addWidget(detail)
            entry.ensurePolished()
            self._entries.append((entry, text, detail, name, label, swatch.width() + key.spacing()))
            entry.show()
        self._reflow(self.width())
        self.setVisible(bool(self._entries))

    def _reflow(self, width: int) -> None:
        if not self._entries or width < 1:
            return
        widths = [pad + text.fontMetrics().horizontalAdvance(label) + 4
                  for _, text, _, _, label, pad in self._entries]
        compact = sum(widths) + self.GAP * (len(widths) - 1) > width
        for i, (entry, text, detail, name, label, pad) in enumerate(self._entries):
            split = compact and bool(detail.full())
            detail.setVisible(split)
            text.setFull(name if split else label, label)
            if split:
                widths[i] = max(pad + text.fontMetrics().horizontalAdvance(name),
                                detail.fontMetrics().horizontalAdvance(detail.full())) + 4
            widths[i] = min(widths[i], width)

        # Try balanced rows first so five entries wrap as 3 + 2 rather than 4 + 1.
        keys = [(entry[0], w) for entry, w in zip(self._entries, widths)]
        for rows in range(1, len(widths) + 1):
            columns = math.ceil(len(widths) / rows)
            lines = [keys[i:i + columns] for i in range(0, len(keys), columns)]
            lengths = [sum(w for _, w in line) + self.GAP * (len(line) - 1) for line in lines]
            if max(lengths) <= width:
                break

        y = 0
        for line, length in zip(lines, lengths):
            x = (width - length) // 2
            height = max(widget.sizeHint().height() for widget, _ in line)
            for widget, w in line:
                widget.setGeometry(x, y, w, height)
                x += w + self.GAP
            y += height + self.LINE_GAP
        self.setFixedHeight(y - self.LINE_GAP)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._reflow(event.size().width())


class ChartCard(QFrame):
    def __init__(self, title: str, subtitle: str = "", min_height: int = 270):
        super().__init__()
        self.setProperty("card", True)
        self.setMinimumHeight(min_height)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 10)
        lay.setSpacing(6)
        head = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(0)
        self.title = _role(ElidedLabel(title, max_lines=1), "h2")
        self.subtitle = _role(ElidedLabel(subtitle, max_lines=2), "faint")
        titles.addWidget(self.title)
        titles.addWidget(self.subtitle)
        head.addLayout(titles, 1)
        self.header_right = QHBoxLayout()
        head.addLayout(self.header_right)
        lay.addLayout(head)

        # The stacked layout must be attached to the card BEFORE widgets are added to it. Otherwise Qt shows its first
        # widget while it still has no parent, and on Windows that opens as a tiny stray window.
        self.stack = QStackedLayout()
        lay.addLayout(self.stack, 1)
        self.view = HoverChartView()
        self.view.setRenderHint(QPainter.Antialiasing)
        self.view.setFrameShape(QFrame.NoFrame)
        self.view.setStyleSheet("background: transparent;")
        self.view.setBackgroundBrush(QBrush(Qt.transparent))
        self.empty = EmptyState("Loading…", self)
        self.stack.addWidget(self.empty)
        self.stack.addWidget(self.view)
        self.legend_bottom = LegendBox(self)
        lay.addWidget(self.legend_bottom)
        self.stack.setCurrentWidget(self.empty)

    @property
    def showing(self) -> str:
        return "chart" if self.stack.currentWidget() is self.view else "empty"

    def set_chart(self, chart: QChart) -> None:
        old = self.view.chart()
        self._chart = chart                       # keep the Python object (and its `locator`) alive with the card
        self.view.set_locator(getattr(chart, "locator", None))
        self._take_legend(chart)
        self.view.setChart(chart)
        if old is not None and old is not chart:
            try:
                old.deleteLater()                 # frees it if the view released ownership ...
            except RuntimeError:
                pass                              # ... and Qt may already have deleted it: either way is fine
        self.stack.setCurrentWidget(self.view)

    def _take_legend(self, chart: QChart) -> None:
        """Copy visible series keys before hiding the built-in legend."""
        lg = chart.legend()
        items = []
        if lg.isVisible():
            # (QLegendMarker.isVisible() is False for every marker until the chart is on screen, so it cannot be used here;
            #  a series with no name is a helper and is left out instead)
            items = [m for m in lg.markers() if m.label().strip()]
            lg.setVisible(False)
        self.legend_bottom.set_items(items)

    def show_empty(self, message: str) -> None:
        self.view.set_locator(None)
        QToolTip.hideText()
        self.legend_bottom.set_items([])
        self.empty.setText(message)
        self.stack.setCurrentWidget(self.empty)


class FadeStack(QStackedWidget):
    """Page container that fades the new page in (about 150 ms) instead of swapping it instantly."""

    DURATION_MS = 150
    enabled = os.environ.get("ROUTECACHE_NO_ANIM") != "1"

    def __init__(self, parent=None):
        super().__init__(parent)
        self._anim = None
        self._anim_widget = None

    def fade_to(self, widget: QWidget) -> None:
        if widget is self.currentWidget():
            return
        self._finish()
        first = self.currentWidget() is None
        self.setCurrentWidget(widget)
        if not (self.enabled and self.isVisible()) or first:
            return
        effect = QGraphicsOpacityEffect(widget)
        effect.setOpacity(0.0)
        widget.setGraphicsEffect(effect)
        anim = QPropertyAnimation(effect, b"opacity", self)
        anim.setDuration(self.DURATION_MS)
        anim.setStartValue(0.0)
        anim.setEndValue(1.0)
        anim.setEasingCurve(QEasingCurve.OutCubic)
        anim.finished.connect(self._finish)
        self._anim, self._anim_widget = anim, widget
        anim.start()

    def _finish(self) -> None:
        anim, widget = self._anim, self._anim_widget
        self._anim = self._anim_widget = None
        if anim is not None:
            anim.stop()
            anim.deleteLater()
        if widget is not None:
            try:
                widget.setGraphicsEffect(None)     # the effect is only needed while fading; leaving it slows charts
            except RuntimeError:
                pass


# data-quality list
class WarningList(QFrame):
    COLORS = {"high": "bad", "warn": "warn", "info": "accent"}
    MAX_BODY_HEIGHT = 200

    def __init__(self, title: str = "Data quality"):
        super().__init__()
        self.setProperty("card", True)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.outer = QVBoxLayout(self)
        self.outer.setContentsMargins(16, 14, 16, 12)
        self.outer.setSpacing(8)
        self.outer.addWidget(_role(QLabel(title), "h2"))
        self.hint = _role(QLabel("Problems the dashboard found in your own logs"), "faint")
        self.hint.setWordWrap(True)
        self.outer.addWidget(self.hint)
        body = QWidget()
        self.rows = QVBoxLayout(body)
        self.rows.setContentsMargins(0, 0, 0, 0)
        self.rows.setSpacing(10)
        self.scroll = QScrollArea()
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setWidget(body)
        self.scroll.viewport().setAutoFillBackground(False)
        body.setAutoFillBackground(False)
        self.outer.addWidget(self.scroll)
        self.scroll.setFixedHeight(0)
        self.count = 0

    def set_warnings(self, items: list[dict], ok_text: str = "No data-quality issues detected in this window.") -> None:
        while self.rows.count():
            w = self.rows.takeAt(0).widget()
            if w:
                w.hide()
                w.deleteLater()
        self.count = len(items)
        if not items:
            self._row(ok_text, "good", "✓")
        for it in items:
            sev = it.get("severity", "info")
            self._row(it.get("message", ""), self.COLORS.get(sev, "accent"), "●", count=it.get("count"), sev=sev)
        self._fit_rows()

    def _fit_rows(self) -> None:
        width = self.scroll.width()
        height = self.rows.heightForWidth(width)
        if height > self.MAX_BODY_HEIGHT:
            width = max(1, width - self.scroll.verticalScrollBar().sizeHint().width())
            height = self.rows.heightForWidth(width)
        self.scroll.widget().resize(width, max(0, height))
        self.scroll.setFixedHeight(max(0, min(height, self.MAX_BODY_HEIGHT)))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._fit_rows()

    def _row(self, text: str, color_key: str, glyph: str, count=None, sev: str | None = None) -> None:
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(8)
        dot = QLabel(glyph)
        dot.setStyleSheet(f"color: {theme.PALETTE[color_key]}; font-size: 12px;")
        dot.setAlignment(Qt.AlignTop)
        dot.setFixedWidth(14)
        msg = QLabel(text if count in (None, 0) else f"{text}  ({count:,})")
        msg.setTextFormat(Qt.PlainText)
        msg.setWordWrap(True)
        msg.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        msg.setTextInteractionFlags(Qt.TextSelectableByMouse)
        if sev:
            msg.setToolTip({"high": "High severity", "info": "For information"}.get(sev, sev))
        h.addWidget(dot)
        h.addWidget(msg, 1)
        self.rows.addWidget(row)
        # Include freshly inserted rows in heightForWidth during this refresh.
        row.show()


# charts
# chart tooltips that stay put
# A tooltip tied to a series' `hovered` signal vanishes as soon as the cursor drifts a pixel off the 2 px line, and Qt
# also times tooltips out after a few seconds. Instead the chart view finds the data point nearest the cursor itself,
# shows the tooltip there, and asks Qt to keep it until the mouse leaves a small area around that point.
HOVER_RADIUS = 22                  # pixels: how close the cursor must be to a data point
TIP_MS = 600_000                   # effectively "until the mouse leaves"


def nearest_point(lines: list[list[tuple[float, float]]], x_rng: tuple[float, float], y_rng: tuple[float, float],
                  plot: tuple[float, float, float, float], cursor: tuple[float, float], radius: float = HOVER_RADIUS):
    """
    The data point closest to the cursor, if within `radius` pixels. plot = (left, top, width, height) in pixels,
    cursor = (x, y) in the same pixels. Returns (line index, point index, pixel x, pixel y) or None.
    """
    left, top, width, height = plot
    (x_lo, x_hi), (y_lo, y_hi) = x_rng, y_rng
    if width <= 0 or height <= 0:
        return None
    x_span, y_span = (x_hi - x_lo) or 1.0, (y_hi - y_lo) or 1.0
    best = None
    for li, pts in enumerate(lines):
        for i, (x, y) in enumerate(pts):
            px = left + (x - x_lo) / x_span * width
            py = top + height - (y - y_lo) / y_span * height
            d = math.hypot(px - cursor[0], py - cursor[1])
            if d <= radius and (best is None or d < best[0]):
                best = (d, li, i, px, py)
    return None if best is None else best[1:]


def bin_index(bins: int, plot: tuple[float, float, float, float], cursor: tuple[float, float]) -> int | None:
    """Histogram column under the cursor (None outside the plot area)."""
    left, top, width, height = plot
    if width <= 0 or height <= 0 or not (left <= cursor[0] <= left + width and top <= cursor[1] <= top + height):
        return None
    return min(int((cursor[0] - left) / width * bins), bins - 1)


class HoverChart(QChart):
    """A QChart that carries `locator(chart, point) -> (key, text, area, anchor) | None` for its view to call."""

    def __init__(self):
        super().__init__()
        self.locator = None


class HoverChartView(QChartView):
    """QChartView that shows the tooltip its chart's locator finds under the mouse and keeps it while the mouse stays."""

    def __init__(self):
        super().__init__()
        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)
        self._locator = None
        self._key = None

    def sizeHint(self):
        # The scene follows the viewport. Letting it dictate the next layout
        # height keeps cards inflated after resizing or refreshing the page.
        size = super().sizeHint()
        size.setHeight(250)
        return size

    def set_locator(self, fn) -> None:
        self._locator, self._key = fn, None

    def mouseMoveEvent(self, e) -> None:
        super().mouseMoveEvent(e)
        chart = self.chart()
        if self._locator is None or chart is None:
            return
        hit = self._locator(chart, chart.mapFromScene(self.mapToScene(e.position().toPoint())))
        if hit is None:
            if self._key is not None:
                QToolTip.hideText()
                self._key = None
            return
        key, text, area, anchor = hit                       # area and anchor are in chart coordinates
        if key == self._key and QToolTip.isVisible():
            return                                           # already showing this one: do not flicker
        self._key = key
        to_view = lambda p: self.mapFromScene(chart.mapToScene(p))
        rect = QRect(to_view(area.topLeft()), to_view(area.bottomRight()))
        QToolTip.showText(self.viewport().mapToGlobal(to_view(anchor)), text, self.viewport(), rect, TIP_MS)

    def leaveEvent(self, e) -> None:
        self._key = None
        QToolTip.hideText()
        super().leaveEvent(e)


def _font(size: float = 9.0) -> QFont:
    f = QFont()
    f.setPointSizeF(size)
    return f


def new_chart(legend: bool = True, legend_at=Qt.AlignBottom) -> QChart:
    ch = HoverChart()
    ch.setBackgroundVisible(False)
    ch.setPlotAreaBackgroundVisible(False)
    ch.setMargins(QMargins(2, 2, 2, 2))
    ch.layout().setContentsMargins(0, 0, 0, 0)
    ch.setAnimationOptions(QChart.NoAnimation)
    ch.setTitle("")
    lg = ch.legend()
    lg.setVisible(legend)
    lg.setAlignment(legend_at)
    lg.setLabelColor(theme.qcolor("muted"))
    lg.setFont(_font(9))
    return ch


def style_axis(ax, title: str = "") -> None:
    ax.setLabelsColor(theme.qcolor("muted"))
    ax.setLabelsFont(_font(8.5))
    ax.setGridLineColor(theme.qcolor("border"))
    ax.setLinePenColor(theme.qcolor("border"))
    ax.setMinorGridLineVisible(False)
    if title:
        ax.setTitleText(title)
        ax.setTitleBrush(QBrush(theme.qcolor("faint")))
        ax.setTitleFont(_font(8.5))


def line_chart(lines: list[dict], *, x_kind: str = "value", x_title: str = "", y_title: str = "",
               y_format: str = "%.0f", y_min: float | None = 0.0, y_max: float | None = None,
               fill_between: tuple[str, str, str, str] | None = None, tips: list | None = None,
               tip_fn: Callable | None = None, y_log: bool = False) -> QChart:
    """
    lines: [{"name", "color": theme key or hex, "points": [(x, y), ...], "dashed": bool}]
    x_kind: "value" (plain numbers) or "time" (x in epoch milliseconds).
    fill_between: (upper line name, lower line name, colour key, legend text) shades the gap, e.g. savings.
    y_log: logarithmic y axis in whole decades (for latencies spanning ms to s); y_min/y_max are ignored and values
           <= 0, which a log axis cannot show, are left out of the drawing.
    """
    chart = new_chart()
    all_pts = [p for ln in lines for p in ln["points"]]
    by_name: dict[str, QLineSeries] = {}
    for ln in lines:
        s = QLineSeries()
        s.setName(ln["name"])
        pen = QPen(theme.qcolor(ln["color"]), 2.2)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        if ln.get("dashed"):
            pen.setStyle(Qt.DashLine)
        s.setPen(pen)
        for x, y in ln["points"]:
            if not (y_log and y <= 0):
                s.append(float(x), float(y))
        s.setPointsVisible(len(ln["points"]) <= 40)
        by_name[ln["name"]] = s

    xs = [p[0] for p in all_pts] or [0.0, 1.0]
    x_lo, x_hi = min(xs), max(xs)
    if x_lo == x_hi:
        pad = 1800_000 if x_kind == "time" else 1.0
        x_lo, x_hi = x_lo - pad, x_hi + pad
    if x_kind == "time":
        ax = QDateTimeAxis()
        ax.setFormat("HH:mm" if (x_hi - x_lo) < 86_400_000 else "MMM d HH:mm" if (x_hi - x_lo) < 14 * 86_400_000 else "MMM d")
        ax.setRange(QDateTime.fromMSecsSinceEpoch(int(x_lo)), QDateTime.fromMSecsSinceEpoch(int(x_hi)))
    else:
        ax = QValueAxis()
        ax.setLabelFormat("%d")
        ax.setRange(x_lo, x_hi)
    ax.setTickCount(6)
    style_axis(ax, x_title)

    ays = [p[1] for p in all_pts] or [0.0]
    if y_log:
        pos = [y for y in ays if y > 0] or [1.0]
        y_lo, top = 10.0 ** math.floor(math.log10(min(pos))), 10.0 ** math.ceil(math.log10(max(pos)))
        if top <= y_lo:
            top = y_lo * 10
        ay = QLogValueAxis()
        ay.setBase(10.0)
        ay.setRange(y_lo, top)
        ay.setMinorTickCount(8)
    else:
        top = y_max if y_max is not None else (max(ays) * 1.12 if max(ays) > 0 else 1.0)   # all-zero data: a sane 0..1 axis
        y_lo = y_min if y_min is not None else min(ays)
        ay = QValueAxis()
        ay.setRange(y_lo, top)
        ay.setTickCount(6)
    ay.setLabelFormat(y_format)
    style_axis(ay, y_title)

    chart.addAxis(ax, Qt.AlignBottom)
    chart.addAxis(ay, Qt.AlignLeft)
    if fill_between and fill_between[0] in by_name and fill_between[1] in by_name:
        up, lo, color_key, text = fill_between
        band = QAreaSeries(by_name[up], by_name[lo])
        band.setName(text)
        c = theme.qcolor(color_key)
        c.setAlpha(60)
        band.setBrush(QBrush(c))
        band.setPen(QPen(Qt.NoPen))
        chart.addSeries(band)
        band.attachAxis(ax)
        band.attachAxis(ay)
    for s in by_name.values():
        chart.addSeries(s)
        s.attachAxis(ax)
        s.attachAxis(ay)

    to_y = (lambda v: math.log10(v) if v > 0 else float("nan")) if y_log else (lambda v: v)   # NaN is never "nearest"
    plot_lines = [[(x, to_y(y)) for x, y in ln["points"]] for ln in lines]
    y_rng = (to_y(y_lo), to_y(top))

    def locate(ch, p):
        plot = ch.plotArea()
        hit = nearest_point(plot_lines, (x_lo, x_hi), y_rng,
                            (plot.left(), plot.top(), plot.width(), plot.height()), (p.x(), p.y()))
        if hit is None:
            return None
        li, i, px, py = hit
        if tips and tip_fn:
            key, text = i, tip_fn(tips[i])                   # one tooltip per x position, listing every line
        else:
            key, text = (li, i), f"{lines[li]['name']}: {lines[li]['points'][i][1]:,.4g}"
        r = HOVER_RADIUS
        return key, text, QRectF(px - r, py - r, 2 * r, 2 * r), QPointF(px, py)

    chart.locator = locate
    return chart


def donut_chart(parts: list[dict], value_fmt: Callable | None = None) -> tuple[QChart, int]:
    """
    parts: [{"label", "color_key", "value"}]. Returns (chart, number of slices drawn).
    value_fmt turns a slice value into legend text (default: a count with thousands separators, e.g. money for the Cost page).
    """
    show = value_fmt or (lambda v: f"{v:,.0f}" if float(v).is_integer() else f"{v:,.1f}")
    chart = new_chart()
    total = sum(p["value"] for p in parts) or 1
    series = QPieSeries()
    series.setHoleSize(0.58)
    series.setPieSize(0.92)
    drawn = 0
    for p in parts:
        if p["value"] <= 0:
            continue
        value = f"{show(p['value'])}  ({100 * p['value'] / total:.0f}%)"
        sl = series.append(f"{p['label']}   {value}", float(p["value"]))
        sl.setProperty("legendName", p["label"])
        sl.setProperty("legendValue", value)
        sl.setBrush(QBrush(theme.qcolor(p["color_key"])))
        sl.setPen(QPen(theme.qcolor("panel"), 2))
        sl.setLabelVisible(False)
        sl.hovered.connect(partial(_slice_hover, sl))
        drawn += 1
    chart.addSeries(series)
    return chart, drawn


def _slice_hover(sl, state: bool) -> None:
    sl.setExploded(state)
    sl.setExplodeDistanceFactor(0.06)
    if state:
        QToolTip.showText(QCursor.pos(), sl.label())
    else:
        QToolTip.hideText()


# histograms and tables (shared by the Cache, Routing and Risk pages)
def nice_axis(max_value: float, max_steps: int = 5) -> tuple[float, int]:
    """Smallest round axis top >= max_value, with whole-number ticks. Returns (top, tick_count)."""
    need = max(math.ceil(max_value * 1.05), 1)
    scale = 1
    while True:
        for mult in (1, 2, 5):
            step = scale * mult
            if math.ceil(need / step) <= max_steps:
                top = step * math.ceil(need / step)
                return float(top), top // step + 1
        scale *= 10


def step_points(edges: list[float], counts: list[int]) -> list[tuple[float, float]]:
    """A histogram as a staircase that starts and ends on the x axis: [(x0, 0), (x0, c0), (x1, c0), (x1, c1) ...]."""
    pts = [(edges[0], 0.0)]
    for i, c in enumerate(counts):
        pts += [(edges[i], float(c)), (edges[i + 1], float(c))]
    pts.append((edges[len(counts)], 0.0))
    return pts


def hist_tip(hist: dict, x: float, noun: str = "Value") -> str:
    """Tooltip for the bin under x: its range and how many requests of each series fall in it."""
    edges = hist["edges"]
    bins = len(edges) - 1
    width = (edges[-1] - edges[0]) / bins
    i = min(max(int((x - edges[0]) / width), 0), bins - 1)
    lines = [f"{noun} {edges[i]:.3f} – {edges[i + 1]:.3f}"]
    lines += [f"{s['label']}: {s['counts'][i]:,}" for s in hist["series"]]
    return "\n".join(lines)


def histogram_chart(hist: dict, markers: Sequence[tuple[str, str, float]] = (), *, x_title: str = "Value",
                    y_title: str = "Requests", tip_noun: str = "Value", x_format: str = "%.1f") -> QChart:
    """
    Filled step histogram on a 0..1 x axis, one translucent area per series (drawn in the order given, so put the
    biggest first), plus dashed vertical lines for thresholds.
    hist:    {"edges": [...], "series": [{"color": theme key, "label", "n", "counts"}], "max_count": int}
    markers: [(legend text, theme color key, x)]
    """
    chart = new_chart()
    top, ticks = nice_axis(hist["max_count"])
    ax, ay = QValueAxis(), QValueAxis()
    ax.setRange(0.0, 1.0)
    ax.setTickCount(11)
    ax.setLabelFormat(x_format)
    style_axis(ax, x_title)
    ay.setRange(0.0, top)
    ay.setTickCount(ticks)
    ay.setLabelFormat("%d")
    style_axis(ay, y_title)
    chart.addAxis(ax, Qt.AlignBottom)
    chart.addAxis(ay, Qt.AlignLeft)
    for s in hist["series"]:
        upper = QLineSeries()
        for x, y in step_points(hist["edges"], s["counts"]):
            upper.append(float(x), float(y))
        area = QAreaSeries(upper)
        upper.setParent(area)                     # the area keeps only a raw pointer to `upper`; without a parent Python frees it -> crash
        area.setName(f"{s['label']}  ({s['n']:,})")
        area.setPen(QPen(theme.qcolor(s["color"]), 1.6))
        fill = theme.qcolor(s["color"])
        fill.setAlpha(80)
        area.setBrush(QBrush(fill))
        chart.addSeries(area)
        area.attachAxis(ax)
        area.attachAxis(ay)
    for name, color_key, x in markers:
        line = QLineSeries()
        line.setName(name)
        line.setPen(QPen(theme.qcolor(color_key), 1.6, Qt.DashLine))
        line.append(x, 0.0)
        line.append(x, top)
        chart.addSeries(line)
        line.attachAxis(ax)
        line.attachAxis(ay)

    bins = len(hist["edges"]) - 1

    def locate(ch, p):
        plot = ch.plotArea()
        box = (plot.left(), plot.top(), plot.width(), plot.height())
        i = bin_index(bins, box, (p.x(), p.y()))
        if i is None:
            return None
        lo, hi = hist["edges"][0], hist["edges"][-1]
        text = hist_tip(hist, lo + (hi - lo) * (p.x() - plot.left()) / plot.width(), tip_noun)
        w_bin = plot.width() / bins
        return i, text, QRectF(plot.left() + i * w_bin, plot.top(), w_bin, plot.height()), QPointF(p.x(), p.y())

    chart.locator = locate
    return chart


def bar_chart(categories: list[str], series: list[dict], *, y_title: str = "Requests") -> QChart:
    """
    Grouped columns, one group per category (e.g. latency buckets, one column each for cache hits and model calls).
    series: [{"name", "color": theme key, "values": [one number per category]}]. The tooltip lists every series for the
    group under the cursor and stays while the cursor stays in that group.
    """
    chart = new_chart()
    bars = QBarSeries()
    bars.setBarWidth(0.75)
    for s in series:
        bs = QBarSet(s["name"])
        for v in s["values"]:
            bs.append(float(v))
        bs.setBrush(QBrush(theme.qcolor(s["color"])))
        bs.setPen(QPen(Qt.NoPen))
        bars.append(bs)
    chart.addSeries(bars)
    ax, ay = QBarCategoryAxis(), QValueAxis()
    ax.append(categories)
    style_axis(ax)
    top, ticks = nice_axis(max((v for s in series for v in s["values"]), default=0))
    ay.setRange(0.0, top)
    ay.setTickCount(ticks)
    ay.setLabelFormat("%d")
    style_axis(ay, y_title)
    chart.addAxis(ax, Qt.AlignBottom)
    chart.addAxis(ay, Qt.AlignLeft)
    bars.attachAxis(ax)
    bars.attachAxis(ay)
    n = len(categories)

    def locate(ch, p):
        plot = ch.plotArea()
        i = bin_index(n, (plot.left(), plot.top(), plot.width(), plot.height()), (p.x(), p.y()))
        if i is None:
            return None
        text = "\n".join([categories[i]] + [f"{s['name']}: {s['values'][i]:,}" for s in series])
        w_col = plot.width() / n
        return i, text, QRectF(plot.left() + i * w_col, plot.top(), w_col, plot.height()), QPointF(p.x(), p.y())

    chart.locator = locate
    return chart


class TableCard(QFrame):
    """Fit short tables to their rows and scroll longer ones below the header."""

    MAX_VISIBLE_ROWS = 10

    def __init__(self, title: str, subtitle: str, headers: list[str], right_aligned: tuple[int, ...] = ()):
        super().__init__()
        self.setProperty("card", True)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.right_aligned = right_aligned
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 10)
        lay.setSpacing(6)
        self.title = ElidedLabel(title, max_lines=1)
        self.subtitle = ElidedLabel(subtitle, max_lines=2)
        self.note = ElidedLabel("", max_lines=2)
        for label, role in ((self.title, "h2"), (self.subtitle, "faint"), (self.note, "muted")):
            label.setProperty("role", role)
            lay.addWidget(label)
        self.note.hide()
        self.table = QTableWidget(0, len(headers))
        self.table.setHorizontalHeaderLabels(headers)
        for i, h in enumerate(headers):
            self.table.horizontalHeaderItem(i).setToolTip(h)          # hover shows a heading that was cut
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.setWordWrap(False)
        self.table.setTextElideMode(Qt.ElideRight)
        self.table.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(26)
        head = self.table.horizontalHeader()
        for i in range(len(headers) - 1):
            head.setSectionResizeMode(i, QHeaderView.ResizeToContents)
        last = len(headers) - 1
        if last in right_aligned:
            head.setSectionResizeMode(last, QHeaderView.ResizeToContents)
        else:
            head.setSectionResizeMode(last, QHeaderView.Stretch)
        self.empty = EmptyState("Loading…", self)
        lay.addWidget(self.empty)
        lay.addWidget(self.table)
        self.table.hide()
        self.table.horizontalScrollBar().rangeChanged.connect(self._fit_rows)
        head.geometriesChanged.connect(self._fit_rows)

    def _fit_rows(self) -> None:
        table = self.table
        height = table.horizontalHeader().sizeHint().height() + 2 * table.frameWidth()
        height += min(table.rowCount(), self.MAX_VISIBLE_ROWS) * table.verticalHeader().defaultSectionSize()
        if table.horizontalScrollBar().maximum() > 0:
            height += table.horizontalScrollBar().sizeHint().height()
        if table.minimumHeight() != height:
            table.setFixedHeight(height)

    @property
    def showing(self) -> str:
        return "empty" if self.table.isHidden() else "table"

    def set_note(self, text: str) -> None:
        self.note.setText(text)

    def set_rows(self, rows: list[list[str]]) -> None:
        self.table.clearContents()
        self.table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, text in enumerate(row):
                item = QTableWidgetItem(text)
                item.setToolTip(text)
                if c in self.right_aligned:
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.table.setItem(r, c, item)
        if self.table.columnCount() - 1 in self.right_aligned:
            # Stretch from the measured width, not Qt's default 100-pixel section.
            head = self.table.horizontalHeader()
            head.setStretchLastSection(False)
            head.resizeSections(QHeaderView.ResizeToContents)
            head.setStretchLastSection(True)
        self.empty.hide()
        self.table.show()
        self._fit_rows()

    def show_empty(self, message: str) -> None:
        self.empty.setText(message)
        self.table.hide()
        self.empty.show()


# page layout helper
def scroll_page(content: QWidget) -> QScrollArea:
    sa = QScrollArea()
    sa.setWidgetResizable(True)
    sa.setFrameShape(QFrame.NoFrame)
    sa.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)     # a scroll bar if something ever overflows, never a silent cut
    sa.setWidget(content)
    return sa
