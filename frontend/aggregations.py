"""
Chart and KPI maths for the dashboard. Pure Python (no Qt, no network), so it is fast to test.

Input is always the JSON returned by the analytics API; output is plain dicts/lists that the widgets draw.
"""
from __future__ import annotations

import math

from frontend.formatting import (NA, epoch_ms, fmt_int, fmt_local, fmt_ms, fmt_money, fmt_pct, fmt_pct_value,
                                 parse_utc, plural)

TARGET_BUCKETS = 30


# ── KPI cards ────────────────────────────────────────────────────────
def kpis(summary: dict, window: int = 0) -> list[dict]:
    """Six KPI cards: key, title, value, sub, tone (None|good|warn|bad), tooltip."""
    n = summary.get("n", 0)
    if n == 0:
        return [dict(key=k, title=t, value=NA, sub=s, tone=None, tooltip="No requests in the selected window.")
                for k, t, s in (("requests", "REQUESTS", "no requests yet"), ("hit_rate", "CACHE HIT RATE", ""),
                                ("verified", "VERIFIED HITS", ""), ("saved", "COST SAVED", ""),
                                ("p95", "P95 LATENCY", ""), ("rejections", "VERIFIER REJECTIONS", ""))]
    paths = summary.get("paths", {})
    direct, verified = paths.get("cache_direct", 0), paths.get("cache_verified", 0)
    hits = direct + verified
    ver = summary.get("verifier", {})
    lat = summary.get("latency_ms", {}).get("total", {})
    saved_pct = summary.get("cost_saved_pct")

    since = fmt_local(summary.get("first"))
    scope = f"most recent {n:,}" if window and n >= window else f"since {since}"
    saved_tone = None if saved_pct is None or saved_pct == 0 else ("good" if saved_pct > 0 else "bad")
    rej = ver.get("unsafe_rate")
    return [
        dict(key="requests", title="REQUESTS", value=fmt_int(n), sub=scope, tone=None,
             tooltip=f"{n:,} requests analysed. First: {fmt_local(summary.get('first'), True)}, last: "
                     f"{fmt_local(summary.get('last'), True)}."),
        dict(key="hit_rate", title="CACHE HIT RATE", value=fmt_pct(summary.get("hit_rate")),
             sub=f"{hits:,} of {n:,} served from cache", tone=None,
             tooltip="Share of requests answered from the cache (direct hits plus verified hits)."),
        dict(key="verified", title="VERIFIED HITS", value=fmt_pct(summary.get("verified_hit_rate")),
             sub=f"{verified:,} passed the verifier · {direct:,} direct", tone=None,
             tooltip="Cache hits where the verifier actually ran and returned SAFE. Direct hits skipped the verifier."),
        dict(key="saved", title="COST SAVED", value=fmt_pct_value(saved_pct),
             sub=(f"{fmt_money(summary.get('saved_usd'))} of {fmt_money(summary.get('baseline_cost_usd'))} baseline"
                  if saved_pct is not None else "no baseline cost to compare"), tone=saved_tone,
             tooltip="1 - actual cost / always-large baseline cost. A cache hit is credited with what its stored answer "
                     "originally cost on the large model; hits on older entries with unknown token usage count a $0 "
                     "baseline, so this figure can be understated."),
        dict(key="p95", title="P95 LATENCY", value=fmt_ms(lat.get("p95")),
             sub=f"median {fmt_ms(lat.get('p50'))} · max {fmt_ms(lat.get('max'))}", tone=None,
             tooltip="95% of requests finished faster than this (end to end, as logged by the server)."),
        dict(key="rejections", title="VERIFIER REJECTIONS", value=fmt_pct(rej),
             sub=(f"{ver.get('unsafe', 0):,} of {ver.get('ran', 0):,} candidates rejected" if ver.get("ran") else
                  "verifier has not run yet"),
             tone=("warn" if rej is not None and rej > 0.8 else None),
             tooltip="Of the candidates the verifier checked, how many it rejected (UNSAFE). A very high share "
                     "suggests the verify band is wider than needed."),
    ]


# ── route mix donut ──────────────────────────────────────────────────
def route_mix(summary: dict) -> list[dict]:
    """Four slices: direct hit, verified hit, small model, large model (only non-zero are drawn)."""
    paths, routes = summary.get("paths", {}), summary.get("routes", {})
    parts = [("Direct cache hit", "cache_direct", paths.get("cache_direct", 0)),
             ("Verified cache hit", "cache_verified", paths.get("cache_verified", 0)),
             ("Small model", "small", routes.get("small-model", 0)),
             ("Large model", "large", routes.get("large-model", 0))]
    known = sum(v for _, _, v in parts)
    other = max(summary.get("n", 0) - known, 0)           # any route value we do not recognise stays visible
    if other:
        parts.append(("Other", "baseline", other))
    return [dict(label=l, color_key=k, value=v) for l, k, v in parts]


# ── time series ──────────────────────────────────────────────────────
def pick_time_bucket(first: str | None, last: str | None) -> str:
    a, b = parse_utc(first), parse_utc(last)
    if not a or not b:
        return "hour"
    span_h = (b - a).total_seconds() / 3600
    return "minute" if span_h <= 2 else "hour" if span_h <= 96 else "day"


def count_bucket_size(n: int) -> int:
    return max(1, math.ceil(n / TARGET_BUCKETS))


def series(ts: dict, mode: str) -> dict:
    """
    Turn a /timeseries payload into plotted points.
    mode "count": x = requests processed so far (end of bucket);  mode "time": x = bucket start in epoch ms.
    """
    xs, tips = [], []
    actual, baseline, hit, verified = [], [], [], []
    done = 0
    for b in ts.get("buckets", []):
        done += b["requests"]
        if mode == "time":
            x = epoch_ms(b["start"])
            if x is None:
                continue
            where = fmt_local(b["start"])
        else:
            x = float(done)
            where = f"requests {done - b['requests'] + 1:,}–{done:,}"
        n = b["requests"]
        xs.append(x)
        actual.append((x, b["cum_cost_usd"]))
        baseline.append((x, b["cum_baseline_cost_usd"]))
        hit.append((x, 100.0 * b["hit_rate"]))
        verified.append((x, 100.0 * b["verified_hits"] / n if n else 0.0))
        tips.append({"where": where, "requests": n, "hit_rate": b["hit_rate"],
                     "verified": b["verified_hits"], "direct": b["direct_hits"], "model": b["model_calls"],
                     "cum_cost": b["cum_cost_usd"], "cum_baseline": b["cum_baseline_cost_usd"],
                     "cum_saved": b["cum_saved_usd"]})
    return {"mode": mode, "actual": actual, "baseline": baseline, "hit": hit, "verified": verified, "tips": tips,
            "n_points": len(xs)}


def cost_tip(t: dict) -> str:
    return (f"{t['where']}\nActual {fmt_money(t['cum_cost'])}\nBaseline {fmt_money(t['cum_baseline'])}\n"
            f"Saved {fmt_money(t['cum_saved'])}")


def hit_tip(t: dict) -> str:
    return (f"{t['where']}\nHit rate {fmt_pct(t['hit_rate'])}  ({t['direct'] + t['verified']} of {t['requests']})\n"
            f"Verified {t['verified']} · Direct {t['direct']} · Model {t['model']}")


# ── warnings ─────────────────────────────────────────────────────────
SEVERITY_ORDER = {"high": 0, "warn": 1, "info": 2}


def warnings(summary: dict) -> list[dict]:
    return sorted(summary.get("warnings", []), key=lambda w: SEVERITY_ORDER.get(w.get("severity"), 3))


def window_label(summary: dict, window: int) -> str:
    n = summary.get("n", 0)
    if n == 0:
        return "No requests in the database yet"
    scope = f"the most recent {window:,} requests" if window else "all history"
    return f"Analysing {scope} · {plural(n, 'request')} in this window"