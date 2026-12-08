"""
Export the request history to a CSV file. Qt-free and read-only on the backend: it only reads pages from /v1/analytics/requests
and writes the file the person chose.

Rules this module keeps:
  * Only the filters apply (search text, route, zone, path, verdict, similarity, time). The rows come oldest first whatever
    the list on screen is sorted by, because paging through a list that is growing at the newest end would otherwise skip
    or repeat rows. Sort the CSV in a spreadsheet if you need another order.
  * The complete query text is exported, not the shortened text shown in the list.
  * A cell that starts with = + - @ (or a tab or carriage return) is prefixed with an apostrophe, so a spreadsheet shows the
    text instead of running it as a formula. Query text is user input, so this matters.
  * The file starts with a byte-order mark so Excel reads accented and non-Latin characters correctly.
  * The file is written under a temporary name and moved into place only when it is complete, so a failure never leaves
    a half-written file at the chosen path.
  * At most EXPORT_CAP rows; if there are more, the result says so.
"""
from __future__ import annotations

import csv
import os

PAGE = 5000                                                  # the API's largest page
EXPORT_CAP = 100_000
FORMULA_STARTS = ("=", "+", "-", "@", "\t", "\r")
STAGES = ("embed", "faiss", "risk", "verify", "route", "model", "total")
COLUMNS = ["timestamp_utc", "request_id", "query", "route", "path", "cache_zone", "similarity", "t_low", "t_high", "verifier_ran",
           "verifier_verdict", "verifier_score", "risk_score", "risk_flags", "router_score", "model", "cost_usd", "baseline_cost_usd",
           *(f"latency_{s}_ms" for s in STAGES)]


def csv_safe(value) -> str:
    """One cell as text. None is an empty cell (a missing value is never written as 0); text that could run as a formula is defused."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return format(value, ".10g")
    if isinstance(value, int):
        return str(value)          # a number is never formula text, even when negative
    text = str(value)
    return "'" + text if text.startswith(FORMULA_STARTS) else text


def csv_row(item: dict) -> list[str]:
    """One request in COLUMNS order."""
    lat = item.get("latency_ms") or {}
    values = [item.get("timestamp"), item.get("request_id"), item.get("query"), item.get("route"), item.get("path"), item.get("zone"),
              item.get("similarity"), item.get("t_low"), item.get("t_high"), item.get("verifier_ran"), item.get("verifier_verdict"),
              item.get("verifier_score"), item.get("risk_score"), ";".join(item.get("risk_flags") or []), item.get("router_score"),
              item.get("model_used"), item.get("cost_usd"), item.get("baseline_cost_usd"), *(lat.get(s) for s in STAGES)]
    return [csv_safe(v) for v in values]


def fetch_all(client, params: dict, cap: int = EXPORT_CAP) -> tuple[list[dict], int, bool]:
    """Every request matching `params` (the filters of an explorer query), oldest first: (items, total matching, cut at the cap?)."""
    base = {**params, "limit": PAGE, "offset": 0, "sort": "time", "order": "asc", "include_text": True, "max_text": 0}
    items: list[dict] = []
    total = 0
    while len(items) < cap:
        page = client.requests(**{**base, "offset": len(items)})
        total = page.get("total_matching", 0)
        got = page.get("items") or []
        if not got:
            break
        items += got
        if len(items) >= total:
            break
    return items[:cap], total, total > cap


def write_csv(path: str, items: list[dict]) -> int:
    """Write the rows to `path` atomically. Returns the number of rows written."""
    part = path + ".part"
    try:
        with open(part, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(COLUMNS)
            for it in items:
                w.writerow(csv_row(it))
        os.replace(part, path)
    except BaseException:
        try:
            os.remove(part)
        except OSError:
            pass
        raise
    return len(items)


def export_requests(client, params: dict, path: str, cap: int = EXPORT_CAP) -> dict:
    """Fetch every matching request and write the CSV. Runs on a worker thread. Returns {path, count, total, truncated}."""
    items, total, truncated = fetch_all(client, params, cap)
    return {"path": path, "count": write_csv(path, items), "total": total, "truncated": truncated}


def export_error_text(exc: BaseException) -> str:
    if isinstance(exc, PermissionError):
        return "Cannot write to that file. Check that it is not open in another program and that the folder allows writing."
    if isinstance(exc, OSError):
        return f"Could not write the file: {exc.strerror or exc}."
    user = getattr(exc, "user_message", None)
    return user() if callable(user) else f"Export failed: {type(exc).__name__}: {exc}"