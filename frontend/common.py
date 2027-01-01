"""
Small helpers shared by several pages. Nothing here touches a widget except through the text it returns, and nothing here
needs Qt, so all of it is tested without a window.

    optional(call)          run a secondary API call so that one failing card does not blank the whole page
    ROUTES / MODEL_ROUTES   the route names the backend logs, with the labels and theme colours the pages use
    zone_line(zone, th)     "VERIFY  (similarity from 0.820 up to 0.930)": a cache zone with the rule that put a request in it
    facts_html(pairs)       label/value pairs as a small, escaped, two-column table for a rich-text label
"""
from __future__ import annotations

import html

from frontend import theme
from frontend.api_client import AnalyticsUnavailable, ApiError, BackendTimeout, BackendUnreachable
from frontend.formatting import NA

ROUTES = {"large-model": ("Large model", "large"), "cache": ("Served from cache", "cache"), "small-model": ("Small model", "small")}
MODEL_ROUTES = ("small-model", "large-model")


def optional(call):
    """Run a secondary API call. API errors become (None, message); connection problems still reach the page banner."""
    try:
        return call(), None
    except (BackendUnreachable, BackendTimeout, AnalyticsUnavailable):
        raise
    except ApiError as e:
        return None, e.user_message()


def zone_line(zone: str | None, thresholds: dict | None) -> str:
    """A cache zone with the similarity rule behind it, from the thresholds that applied to the request. A dash without a zone."""
    if not zone:
        return NA
    lo, hi = (thresholds or {}).get("t_low"), (thresholds or {}).get("t_high")
    if lo is None or hi is None:
        return zone
    rule = {"SERVE": f"similarity at or above {hi:.3f}", "VERIFY": f"similarity from {lo:.3f} up to {hi:.3f}",
            "MISS": f"similarity below {lo:.3f}"}.get(zone)
    return f"{zone}  ({rule})" if rule else zone


CONFLICT_LABELS = {
    "unit_mismatch": "the measurement unit or conversion direction",
    "intent_mismatch": "what is being asked (for example, when or why)",
    "attribute_mismatch": "the detail requested (for example, a name or a location)",
    "number_mismatch": "a number", "temporal_mismatch": "a date or time", "negation_mismatch": "a negation (not, n't, never ...)",
    "antonym_mismatch": "an opposite word (for example before/after, ascending/descending)", "entity_mismatch": "a named thing (a place, person or product)",
}


def conflict_sentence(reason: str, similarity: float | None = None) -> str:
    """Why a close cache candidate was not reused (the backend's parity guard, app/risk/parity.py)."""
    sim = "" if similarity is None else f" (similarity {similarity:.3f})"
    if reason in {"reference_mismatch", "empty_answer", "reviewed_wrong", "calculation_mismatch",
                  "unsupported_calculation", "source_similarity", "source_expired",
                  "time_sensitive", "sensitive_fact"}:
        return f"Cache reuse was skipped{sim}. Reason: {reason.replace('_', ' ')}."
    return f"A similar cached question was found{sim}, but it differs in {CONFLICT_LABELS.get(reason, reason)}, so it was not reused and a model answered."


def facts_html(pairs: list[tuple[str, str]]) -> str:
    """Label/value pairs as a small two-column table for a rich-text QLabel. Every value is escaped: query text is user input."""
    muted = theme.PALETTE["muted"]
    rows = "".join(f'<tr><td style="color:{muted}; padding-right:14px; white-space:nowrap;">{html.escape(k)}</td>'
                   f'<td>{html.escape(v)}</td></tr>' for k, v in pairs)
    return f"<table cellspacing='2'>{rows}</table>"
