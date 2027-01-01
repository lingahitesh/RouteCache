"""Offline layout checks for the desktop dashboard. Run with the frontend environment."""
import os
import unittest
from collections import defaultdict

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from PySide6.QtWidgets import QApplication
except ModuleNotFoundError as exc:
    if exc.name != "PySide6":
        raise
    raise unittest.SkipTest("Install the dashboard dependencies to run Qt layout tests") from exc

from frontend import theme
from frontend.widgets import ChartCard, TableCard, WarningList, bar_chart, donut_chart, line_chart


class DashboardLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        theme.apply(cls.app)

    def show(self, widget, width):
        widget.resize(width, 430)
        widget.show()
        self.addCleanup(widget.deleteLater)
        self.addCleanup(widget.close)
        self.settle()

    def settle(self):
        # Child size changes can enqueue another layout pass on the parent.
        for _ in range(6):
            self.app.processEvents()

    def check_legend(self, card, count):
        self.settle()
        legend = card.legend_bottom
        self.assertTrue(legend.isVisible())
        self.assertGreaterEqual(legend.y(), card.view.y() + card.view.height())
        lines = defaultdict(list)
        self.assertEqual(len(legend._entries), count)
        for item, *_ in legend._entries:
            self.assertTrue(legend.rect().contains(item.geometry()))
            lines[item.y()].append(item)
        for line in lines.values():
            left = line[0].x()
            right = legend.width() - line[-1].x() - line[-1].width()
            self.assertLessEqual(abs(left - right), 1)
            for before, after in zip(line, line[1:]):
                self.assertLess(before.x() + before.width(), after.x())
        return len(lines)

    def test_centered_keys_after_resize_and_refresh(self):
        card = ChartCard("Chart")
        self.show(card, 940)
        series = [dict(name=n, color=c, points=[(0, 1), (1, 4)])
                  for n, c in [("Median", "good"), ("p95", "warn")]]
        card.set_chart(line_chart(series))
        self.assertEqual(self.check_legend(card, 2), 1)
        bars = [dict(name=f"Series {i}", color="accent", values=[1, 3]) for i in range(5)]
        card.set_chart(bar_chart(["A", "B"], bars))
        card.resize(320, 430)
        self.assertGreater(self.check_legend(card, 5), 1)
        card.resize(940, 430)
        self.assertEqual(self.check_legend(card, 5), 1)
        card.show_empty("No measurements")
        self.assertTrue(card.legend_bottom.isHidden())

    def test_donut_legend_sits_below_chart(self):
        card = ChartCard("Requests")
        self.show(card, 650)
        parts = [dict(label=n, color_key=c, value=5) for n, c in
                 [("Hit", "good"), ("Miss", "warn"), ("Small", "small"), ("Large", "large")]]
        card.set_chart(donut_chart(parts)[0])
        self.assertLess(self.check_legend(card, 4), 4)
        for entry, *_ in card.legend_bottom._entries:
            self.assertIn("25%", entry.toolTip())

    def test_table_grows_scrolls_and_shrinks(self):
        card = TableCard("Latency by path", "Window", ["Path", "Median"], (1,))
        self.show(card, 600)
        table = card.table
        for count in (2, 10, 20, 1):
            card.set_rows([["Cache", "20 ms"]] * count)
            self.settle()
            self.assertEqual(table.rowCount(), count)
            self.assertEqual(table.viewport().height(), min(count, 10) * table.rowHeight(0))
            self.assertEqual(table.verticalScrollBar().maximum() > 0, count > 10)
        card.show_empty("No observations")
        self.assertEqual(card.showing, "empty")
        self.assertTrue(table.isHidden())

    def test_warnings_loaded_after_show_wrap_and_scroll(self):
        card = WarningList("Verification checks")
        self.show(card, 640)
        warning = {"message": "One verification issue in a recent request. " * 3}
        card.set_warnings([warning])
        self.settle()
        first = card.scroll.height()
        self.assertGreater(first, 0)
        card.resize(300, 420)
        self.settle()
        self.assertGreater(card.scroll.height(), first)
        card.set_warnings([warning] * 25)
        self.settle()
        self.assertEqual(card.scroll.height(), card.MAX_BODY_HEIGHT)
        self.assertGreater(card.scroll.verticalScrollBar().maximum(), 0)
        card.set_warnings([])
        self.settle()
        self.assertLess(card.scroll.height(), card.MAX_BODY_HEIGHT)
        self.assertEqual(card.scroll.verticalScrollBar().maximum(), 0)
