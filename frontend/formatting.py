"""
Number and time formatting shared by every page. Pure Python, no Qt.

A value that is unavailable (None) is always shown as an em dash "—", never as 0, so a chart or card can never
suggest "0 ms" or "0%" when the truth is "not measured".
"""
from __future__ import annotations

from datetime import datetime, timezone

NA = "—"


def fmt_int(n) -> str:
    return NA if n is None else f"{int(round(n)):,}"


def fmt_pct(fraction, digits: int = 1) -> str:
    """0.1701 -> '17.0%'."""
    return NA if fraction is None else f"{fraction * 100:.{digits}f}%"


def fmt_pct_value(percent, digits: int = 1) -> str:
    """Already a percentage: 5.33 -> '5.3%'."""
    return NA if percent is None else f"{percent:.{digits}f}%"


def fmt_money(usd) -> str:
    """LLM costs are tiny, so the precision adapts: $0.000042, $0.0957, $12.35, $1,234."""
    if usd is None:
        return NA
    sign, v = ("-" if usd < 0 else ""), abs(usd)
    if v == 0:
        return "$0.00"
    if v < 0.001:
        return f"{sign}${v:.6f}"
    if v < 1:
        return f"{sign}${v:.4f}"
    if v < 100:
        return f"{sign}${v:,.2f}"
    return f"{sign}${v:,.0f}"


def money_axis_format(max_value: float) -> str:
    """printf-style label format for a cost axis whose largest value is `max_value`."""
    if max_value < 0.001:
        return "$%.6f"
    if max_value < 1:
        return "$%.4f"
    return "$%.2f"


def fmt_ms(ms) -> str:
    if ms is None:
        return NA
    if ms < 1:
        return "<1 ms"
    if ms < 10:
        return f"{ms:.1f} ms"
    if ms < 1000:
        return f"{ms:.0f} ms"
    return f"{ms / 1000:.2f} s"


def plural(n: int, word: str) -> str:
    return f"{n:,} {word}" + ("" if n == 1 else "s")


def parse_utc(ts: str | None) -> datetime | None:
    """The database stores UTC as 'YYYY-MM-DD HH:MM:SS' (sometimes ISO with 'T'). Returns an aware datetime."""
    if not ts:
        return None
    try:
        d = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def epoch_ms(ts: str | None) -> float | None:
    d = parse_utc(ts)
    return d.timestamp() * 1000 if d else None


def fmt_local(ts: str | None, with_seconds: bool = False) -> str:
    """UTC database timestamp -> local time text."""
    d = parse_utc(ts)
    if d is None:
        return NA
    return d.astimezone().strftime("%Y-%m-%d %H:%M:%S" if with_seconds else "%Y-%m-%d %H:%M")