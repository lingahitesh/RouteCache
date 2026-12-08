"""
RouteCache analytics API — read-only data source for the desktop dashboard.

    GET /v1/analytics/meta                   connection check, row counts, time span, schema flags
    GET /v1/analytics/summary                KPIs, breakdowns, latency percentiles, data-quality warnings
    GET /v1/analytics/timeseries             chart buckets (minute | hour | day | count of requests)
    GET /v1/analytics/distributions          histograms: similarity by zone, router score, risk, latency, ...
    GET /v1/analytics/requests               filtered / sorted / paged request log, or a live cursor feed
    GET /v1/analytics/requests/{request_id}  one request in full (+ the cache entry it was served from)
    GET /v1/analytics/cache                  cache_entries statistics
    GET /v1/analytics/thresholds             configured thresholds + tuner history (if the table exists)

Principles
  * READ-ONLY. Each call opens its own SQLite connection with mode=ro and query_only=ON. It never
    shares the app's connection (app/db/connection.py) and cannot modify anything.
  * "Unavailable" is never shown as zero. Metrics that cannot be computed come back as null.
  * One definition of a request's `path`, shared by every client:
        cache_verified  route == "cache" and the verifier ran
        cache_direct    route == "cache" and the verifier did not run
        model           everything else (small / large model call)
  * The `warnings` list in /summary reports data-quality and behaviour problems found in the logs
    themselves (e.g. borderline hits served without verification), so charts are never silently misleading.
  * Set ROUTECACHE_DB to analyse another database file (a backup, or a copy from an evaluation run).
"""
from __future__ import annotations

import json
import math
import os
import sqlite3
from contextlib import contextmanager
from functools import lru_cache
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Query

router = APIRouter(prefix="/v1/analytics", tags=["analytics"])

LATENCY_STAGES = ("embed", "faiss", "risk", "verify", "route", "model", "total")
SORTS = {"time": "rowid", "similarity": "similarity", "latency": "latency_total_ms",
         "cost": "cost_usd", "risk": "risk_score", "router": "router_score"}


# ── database access ──────────────────────────────────────────────────
def _db_path() -> Path:
    env = os.environ.get("ROUTECACHE_DB")
    if env:
        return Path(env)
    from config.config import load_config          # same source of truth as the rest of the app
    return Path(load_config().logging.db_path)


@contextmanager
def _conn():
    path = _db_path()
    if not path.exists():
        raise HTTPException(503, f"Database not found: {path}")
    c = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True, timeout=5)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA query_only=ON")
    try:
        yield c
    finally:
        c.close()


def _tables(c) -> set[str]:
    return {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def _columns(c, table: str) -> set[str]:
    return {r[1] for r in c.execute(f"PRAGMA table_info({table})")}


def _select_cols(c) -> str:
    """Column list that tolerates older databases (no verifier_ran column)."""
    have = _columns(c, "request_logs")
    ran = "verifier_ran" if "verifier_ran" in have else "(verifier_verdict IS NOT NULL) AS verifier_ran"
    return ("rowid AS cursor, request_id, timestamp, query_text, cache_zone, similarity, risk_features_json, "
            "risk_score, thresholds_json, verifier_verdict, verifier_score, " + ran + ", route, router_score, "
            "served_entry_id, model_used, cost_usd, baseline_cost_usd, latency_embed_ms, latency_faiss_ms, "
            "latency_risk_ms, latency_verify_ms, latency_route_ms, latency_model_ms, latency_total_ms")


# ── small helpers ────────────────────────────────────────────────────
def _json(s):
    try:
        return json.loads(s) if s else None
    except (TypeError, ValueError):
        return None


@lru_cache(maxsize=8192)
def _json_cached(s):
    """Risk-feature / threshold JSON repeats heavily across rows, so parse each distinct string once.
    Callers must treat the returned dict as read-only."""
    return _json(s)


def _path_of(route, ran) -> str:
    return ("cache_verified" if ran else "cache_direct") if route == "cache" else "model"


def _ts(value: str | None, name: str) -> str | None:
    """Accept ISO-8601 (with or without timezone) -> SQLite's 'YYYY-MM-DD HH:MM:SS' in UTC."""
    if not value:
        return None
    try:
        d = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise HTTPException(422, f"{name} must be ISO-8601, got {value!r}")
    if d.tzinfo:
        d = d.astimezone(timezone.utc).replace(tzinfo=None)
    return d.strftime("%Y-%m-%d %H:%M:%S")


def _pct(vals: list[float], p: float):
    if not vals:
        return None
    v = sorted(vals)
    k = (len(v) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return round(v[lo] + (v[hi] - v[lo]) * (k - lo), 3)


def _lat(vals) -> dict:
    vals = [x for x in vals if x is not None]
    return {"n": len(vals), "mean": round(sum(vals) / len(vals), 3) if vals else None,
            "p50": _pct(vals, 50), "p95": _pct(vals, 95), "p99": _pct(vals, 99),
            "max": round(max(vals), 3) if vals else None}


def _hist(vals, lo: float, hi: float, bins: int) -> dict:
    vals = [v for v in vals if v is not None]
    width = (hi - lo) / bins if hi > lo else 1.0
    counts = [0] * bins
    for v in vals:
        counts[min(max(int((v - lo) / width), 0), bins - 1)] += 1
    return {"n": len(vals), "edges": [round(lo + i * width, 6) for i in range(bins + 1)], "counts": counts}


def _row(r: sqlite3.Row, text: bool = True, max_text: int = 200) -> dict:
    risk = _json_cached(r["risk_features_json"]) or {}
    thr = _json_cached(r["thresholds_json"]) or {}
    q = r["query_text"] or ""
    return {
        "cursor": r["cursor"], "request_id": r["request_id"], "timestamp": r["timestamp"],
        "query": (q[:max_text] if max_text else q) if text else None,
        "zone": r["cache_zone"], "similarity": r["similarity"],
        "risk_flags": risk.get("active_flags") or risk.get("flags") or [], "risk_score": r["risk_score"],
        "t_low": thr.get("t_low"), "t_high": thr.get("t_high"),
        "verifier_verdict": r["verifier_verdict"], "verifier_score": r["verifier_score"],
        "verifier_ran": bool(r["verifier_ran"]), "route": r["route"], "router_score": r["router_score"],
        "path": _path_of(r["route"], r["verifier_ran"]), "model_used": r["model_used"],
        "cost_usd": r["cost_usd"], "baseline_cost_usd": r["baseline_cost_usd"],
        "latency_ms": {"embed": r["latency_embed_ms"], "faiss": r["latency_faiss_ms"], "risk": r["latency_risk_ms"],
                       "verify": r["latency_verify_ms"], "route": r["latency_route_ms"],
                       "model": r["latency_model_ms"], "total": r["latency_total_ms"]},
    }


def _fetch(c, last: int = 0, since: str | None = None, until: str | None = None, text: bool = False) -> list[dict]:
    """Chronological list of rows for a window (most recent `last` rows, and/or a time range)."""
    cl, args = [], []
    if since:
        cl.append("timestamp >= ?"); args.append(_ts(since, "since"))
    if until:
        cl.append("timestamp <= ?"); args.append(_ts(until, "until"))
    sql = f"SELECT {_select_cols(c)} FROM request_logs" + (" WHERE " + " AND ".join(cl) if cl else "")
    sql += " ORDER BY rowid DESC" + (" LIMIT ?" if last else "")
    rows = c.execute(sql, args + ([last] if last else [])).fetchall()
    return [_row(r, text, 0) for r in reversed(rows)]


def _filters(route, zone, path, verdict, min_sim, max_sim, since, until, q):
    cl, args = [], []
    if route:
        cl.append("route = ?"); args.append(route)
    if zone:
        if zone.upper() == "NONE":
            cl.append("cache_zone IS NULL")
        else:
            cl.append("cache_zone = ?"); args.append(zone.upper())
    if path == "cache_verified":
        cl.append("route = 'cache' AND verifier_ran = 1")
    elif path == "cache_direct":
        cl.append("route = 'cache' AND verifier_ran = 0")
    elif path == "model":
        cl.append("(route IS NULL OR route != 'cache')")
    if verdict:
        cl.append("verifier_verdict = ?"); args.append(verdict.upper())
    if min_sim is not None:
        cl.append("similarity >= ?"); args.append(min_sim)
    if max_sim is not None:
        cl.append("similarity <= ?"); args.append(max_sim)
    if since:
        cl.append("timestamp >= ?"); args.append(_ts(since, "since"))
    if until:
        cl.append("timestamp <= ?"); args.append(_ts(until, "until"))
    if q:
        cl.append("query_text LIKE ? ESCAPE '\\'")
        args.append("%" + q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%")
    return (" WHERE " + " AND ".join(cl)) if cl else "", args


# ── /meta ────────────────────────────────────────────────────────────
@router.get("/meta")
def meta():
    with _conn() as c:
        t = _tables(c)
        n, first, last = c.execute("SELECT COUNT(*), MIN(timestamp), MAX(timestamp) FROM request_logs").fetchone()
        return {"database": _db_path().name, "server_time_utc": datetime.now(timezone.utc).isoformat(),
                "requests": n, "first_timestamp": first, "last_timestamp": last,
                "has_verifier_ran": "verifier_ran" in _columns(c, "request_logs"),
                "has_threshold_history": "threshold_history" in t,
                "has_wrong_hit_labels": "wrong_hit_labels" in t,
                "cache_entries": c.execute("SELECT COUNT(*) FROM cache_entries").fetchone()[0] if "cache_entries" in t else None}


# ── /summary ─────────────────────────────────────────────────────────
@router.get("/summary")
def summary(last: int = Query(0, ge=0, description="only the most recent N requests (0 = all)"),
            since: str | None = None, until: str | None = None):
    with _conn() as c:
        items = _fetch(c, last, since, until)
        t = _tables(c)
        labels = c.execute("SELECT COUNT(*) FROM wrong_hit_labels").fetchone()[0] if "wrong_hit_labels" in t else None
    n = len(items)
    if n == 0:
        return {"n": 0, "warnings": [{"code": "no_data", "severity": "info", "count": 0,
                                      "message": "No requests in the selected window."}]}

    def tally(key):
        out: dict = {}
        for i in items:
            k = "none" if i[key] is None else str(i[key])
            out[k] = out.get(k, 0) + 1
        return out

    cost = sum(i["cost_usd"] or 0 for i in items)
    base = sum(i["baseline_cost_usd"] or 0 for i in items)
    by_path = {p: [i for i in items if i["path"] == p] for p in ("cache_direct", "cache_verified", "model")}
    flags: dict = {}
    for i in items:
        for f in i["risk_flags"]:
            flags[f] = flags.get(f, 0) + 1
    ran = [i for i in items if i["verifier_ran"]]
    unsafe = sum(i["verifier_verdict"] == "UNSAFE" for i in ran)
    rs = [i["router_score"] for i in items if i["router_score"] is not None]
    sims = [i["similarity"] for i in items if i["similarity"] is not None]
    r_mean = sum(rs) / len(rs) if rs else None
    r_std = math.sqrt(sum((x - r_mean) ** 2 for x in rs) / len(rs)) if rs else None

    warnings = []
    unver = sum(1 for i in items if i["route"] == "cache" and i["zone"] == "VERIFY" and not i["verifier_ran"])
    if unver:
        warnings.append({"code": "unverified_borderline_serves", "severity": "high", "count": unver,
                         "message": "Cache hits in the VERIFY zone were served without running the verifier."})
    if rs and len(rs) >= 30 and r_std < 0.05:
        warnings.append({"code": "router_non_discriminating", "severity": "high", "count": len(rs),
                         "message": f"Router scores barely vary (std {r_std:.3f}, range {min(rs):.2f}-{max(rs):.2f}); "
                                    "routing cannot separate easy from hard queries."})
    if len(ran) >= 30 and unsafe / len(ran) > 0.8:
        warnings.append({"code": "verify_band_mostly_rejected", "severity": "info", "count": unsafe,
                         "message": f"{unsafe / len(ran):.0%} of verified candidates were rejected; the verify band "
                                    "(t_low..t_high) may be wider than it needs to be."})
    if labels == 0:
        warnings.append({"code": "no_wrong_hit_labels", "severity": "info", "count": 0,
                         "message": "wrong_hit_labels is empty, so a wrong-hit rate cannot be computed from the logs."})

    return {
        "n": n, "first": items[0]["timestamp"], "last": items[-1]["timestamp"],
        "routes": tally("route"), "zones": tally("zone"), "paths": {p: len(v) for p, v in by_path.items()},
        "hit_rate": round(len(by_path["cache_direct"] + by_path["cache_verified"]) / n, 4),
        "verified_hit_rate": round(len(by_path["cache_verified"]) / n, 4),
        "cost_usd": round(cost, 8), "baseline_cost_usd": round(base, 8),
        "saved_usd": round(base - cost, 8),
        "cost_saved_pct": round(100 * (1 - cost / base), 2) if base > 0 else None,
        "verifier": {"ran": len(ran), "safe": len(ran) - unsafe, "unsafe": unsafe,
                     "unsafe_rate": round(unsafe / len(ran), 4) if ran else None},
        "latency_ms": {s: _lat([i["latency_ms"][s] for i in items]) for s in LATENCY_STAGES},
        "latency_by_path_ms": {p: _lat([i["latency_ms"]["total"] for i in v]) for p, v in by_path.items()},
        "risk_flags": flags,
        "router_score": {"n": len(rs), "min": min(rs) if rs else None, "max": max(rs) if rs else None,
                         "mean": round(r_mean, 4) if rs else None, "std": round(r_std, 4) if rs else None},
        "similarity": {"n": len(sims), "p50": _pct(sims, 50), "p95": _pct(sims, 95)},
        "wrong_hit_labels": labels,
        "warnings": warnings,
    }


# ── /timeseries ──────────────────────────────────────────────────────
@router.get("/timeseries")
def timeseries(bucket: Literal["minute", "hour", "day", "count"] = "hour",
               size: int = Query(25, ge=1, le=10000, description="requests per bucket when bucket=count"),
               last: int = Query(0, ge=0), since: str | None = None, until: str | None = None):
    """Bucketed series for line/bar charts, with cumulative cost and savings."""
    with _conn() as c:
        items = _fetch(c, last, since, until)
    groups: dict[str, list[dict]] = {}
    width = {"minute": 16, "hour": 13, "day": 10}
    for idx, i in enumerate(items):
        key = f"#{idx // size:06d}" if bucket == "count" else (i["timestamp"] or "")[:width[bucket]]
        groups.setdefault(key, []).append(i)
    out, cum_cost, cum_base = [], 0.0, 0.0
    for key, g in groups.items():
        cost = sum(i["cost_usd"] or 0 for i in g)
        base = sum(i["baseline_cost_usd"] or 0 for i in g)
        cum_cost += cost
        cum_base += base
        lat = [i["latency_ms"]["total"] for i in g]
        direct = sum(i["path"] == "cache_direct" for i in g)
        verified = sum(i["path"] == "cache_verified" for i in g)
        out.append({"bucket": key, "start": g[0]["timestamp"], "end": g[-1]["timestamp"],
                    "first_cursor": g[0]["cursor"], "last_cursor": g[-1]["cursor"], "requests": len(g),
                    "direct_hits": direct, "verified_hits": verified, "model_calls": len(g) - direct - verified,
                    "hit_rate": round((direct + verified) / len(g), 4),
                    "cost_usd": round(cost, 8), "baseline_cost_usd": round(base, 8), "saved_usd": round(base - cost, 8),
                    "cum_cost_usd": round(cum_cost, 8), "cum_baseline_cost_usd": round(cum_base, 8),
                    "cum_saved_usd": round(cum_base - cum_cost, 8),
                    "latency_p50_ms": _pct([x for x in lat if x is not None], 50),
                    "latency_p95_ms": _pct([x for x in lat if x is not None], 95)})
    return {"bucket": bucket, "size": size if bucket == "count" else None, "n_buckets": len(out), "buckets": out}


# ── /distributions ───────────────────────────────────────────────────
@router.get("/distributions")
def distributions(bins: int = Query(40, ge=5, le=200), last: int = Query(0, ge=0),
                  since: str | None = None, until: str | None = None):
    with _conn() as c:
        items = _fetch(c, last, since, until)
    sim_zone = {z: _hist([i["similarity"] for i in items if i["zone"] == z], 0.0, 1.0, bins)
                for z in ("SERVE", "VERIFY", "MISS")}
    lat = [i["latency_ms"]["total"] for i in items if i["latency_ms"]["total"] is not None]
    hi = max(_pct(lat, 99) or 1.0, 1.0)             # clip at p99 so one outlier cannot flatten the chart
    return {
        "n": len(items),
        "similarity_by_zone": sim_zone,
        "similarity_all": _hist([i["similarity"] for i in items], 0.0, 1.0, bins),
        "router_score": _hist([i["router_score"] for i in items], 0.0, 1.0, bins),
        "risk_score": _hist([i["risk_score"] for i in items], 0.0, 1.0, 10),
        "verifier_score_by_verdict": {v: _hist([i["verifier_score"] for i in items if i["verifier_verdict"] == v], 0.0, 1.0, bins)
                                      for v in ("SAFE", "UNSAFE")},
        "latency_total_ms": {**_hist(lat, 0.0, hi, bins), "clipped_at_p99": round(hi, 3)},
        "thresholds_seen": sorted({(i["t_low"], i["t_high"]) for i in items if i["t_low"] is not None}),
    }


# ── /requests ────────────────────────────────────────────────────────
@router.get("/requests")
def requests_log(after: int | None = Query(None, ge=0, description="live mode: rows with cursor > after, oldest first (0 = from the start)"),
                 limit: int = Query(200, ge=1, le=5000), offset: int = Query(0, ge=0),
                 sort: Literal["time", "similarity", "latency", "cost", "risk", "router"] = "time",
                 order: Literal["asc", "desc"] = "desc",
                 route: str | None = None, zone: str | None = None,
                 path: Literal["cache_direct", "cache_verified", "model"] | None = None,
                 verdict: Literal["SAFE", "UNSAFE", "safe", "unsafe"] | None = None,
                 min_similarity: float | None = None, max_similarity: float | None = None,
                 since: str | None = None, until: str | None = None,
                 q: str | None = Query(None, description="substring search in the query text"),
                 include_text: bool = True, max_text: int = Query(200, ge=0, le=5000)):
    where, args = _filters(route, zone, path, verdict, min_similarity, max_similarity, since, until, q)
    with _conn() as c:
        cols = _select_cols(c)
        total = c.execute(f"SELECT COUNT(*) FROM request_logs{where}", args).fetchone()[0]
        if after is not None:                              # live feed: cursor paging, always oldest-first
            sql = f"SELECT {cols} FROM request_logs{where + (' AND ' if where else ' WHERE ')}rowid > ? ORDER BY rowid LIMIT ?"
            rows = c.execute(sql, args + [after, limit]).fetchall()
        else:
            col = SORTS[sort]
            # NULLs sort last in either direction so empty values never crowd the first page
            sql = (f"SELECT {cols} FROM request_logs{where} ORDER BY ({col} IS NULL), {col} {order.upper()}, rowid DESC "
                   f"LIMIT ? OFFSET ?")
            rows = c.execute(sql, args + [limit, offset]).fetchall()
    items = [_row(r, include_text, max_text) for r in rows]
    return {"total_matching": total, "returned": len(items), "offset": offset,
            "cursor": max((i["cursor"] for i in items), default=after or 0), "items": items}


@router.get("/requests/{request_id}")
def request_detail(request_id: str):
    with _conn() as c:
        r = c.execute(f"SELECT {_select_cols(c)} FROM request_logs WHERE request_id = ?", (request_id,)).fetchone()
        if r is None:
            raise HTTPException(404, f"Unknown request_id {request_id!r}")
        item = _row(r, True, 0)                            # max_text=0 -> full text
        item["risk_features"] = _json(r["risk_features_json"])      # fresh copy, safe to hand out
        entry = None
        if r["served_entry_id"] is not None and "cache_entries" in _tables(c):
            e = c.execute("SELECT id, query, answer, source_model, route_decision, created_at, last_accessed_at, "
                          "access_count, verification_status, ttl_expires_at FROM cache_entries WHERE id = ?",
                          (r["served_entry_id"],)).fetchone()
            entry = dict(e) if e else {"id": r["served_entry_id"], "note": "entry no longer exists (evicted or deleted)"}
    item["served_entry"] = entry
    return item


# ── /cache ───────────────────────────────────────────────────────────
@router.get("/cache")
def cache_stats(top: int = Query(10, ge=1, le=100)):
    with _conn() as c:
        if "cache_entries" not in _tables(c):
            raise HTTPException(503, "cache_entries table not found")
        total = c.execute("SELECT COUNT(*) FROM cache_entries").fetchone()[0]
        by_src = dict(c.execute("SELECT source_model, COUNT(*) FROM cache_entries GROUP BY 1").fetchall())
        by_ver = dict(c.execute("SELECT verification_status, COUNT(*) FROM cache_entries GROUP BY 1").fetchall())
        span = c.execute("SELECT MIN(created_at), MAX(created_at), AVG(access_count), SUM(access_count) FROM cache_entries").fetchone()
        dup = c.execute("SELECT COUNT(*), COALESCE(SUM(n - 1), 0) FROM (SELECT COUNT(*) AS n FROM cache_entries "
                        "GROUP BY query HAVING n > 1)").fetchone()
        expired = c.execute("SELECT COUNT(*) FROM cache_entries WHERE ttl_expires_at IS NOT NULL "
                            "AND ttl_expires_at < ?", (datetime.now(timezone.utc).isoformat(),)).fetchone()[0]
        never = c.execute("SELECT COUNT(*) FROM cache_entries WHERE access_count = 0").fetchone()[0]
        topr = c.execute("SELECT id, substr(query, 1, 100) AS query, access_count, source_model FROM cache_entries "
                         "ORDER BY access_count DESC, id LIMIT ?", (top,)).fetchall()
    try:
        from config.config import load_config
        max_entries = load_config().cache.max_entries
    except Exception:
        max_entries = None
    return {"entries": total, "max_entries": max_entries,
            "utilization_pct": round(100 * total / max_entries, 3) if max_entries else None,
            "by_source_model": by_src, "by_verification_status": by_ver,
            "oldest": span[0], "newest": span[1],
            "mean_access_count": round(span[2], 3) if span[2] is not None else None,
            "total_reuses": span[3] or 0, "never_reused": never, "expired_pending_sweep": expired,
            "duplicate_query_texts": dup[0], "redundant_duplicate_rows": dup[1],
            "top_reused": [dict(r) for r in topr]}


# ── /thresholds ──────────────────────────────────────────────────────
@router.get("/thresholds")
def thresholds(history: int = Query(100, ge=1, le=1000)):
    out: dict = {"configured": None, "history": [], "history_available": False}
    try:
        from config.config import load_config
        cfg = load_config()
        out["configured"] = {"t_low": cfg.cache.t_low, "t_high": cfg.cache.t_high,
                             "verifier_pass_threshold": cfg.verifier.pass_threshold,
                             "router_threshold": cfg.router.threshold, "adaptive_slope": cfg.risk.adaptive_slope,
                             "wrong_hit_ceiling": cfg.decision.wrong_hit_ceiling}
    except Exception as e:                                # configured values unavailable != zero
        out["configured_error"] = str(e)
    with _conn() as c:
        if "threshold_history" in _tables(c):             # exists once the self-tuning module is installed
            out["history_available"] = True
            out["history"] = [dict(r) for r in c.execute(
                "SELECT ts, t_low, t_high, mode, reason, applied FROM threshold_history ORDER BY id DESC LIMIT ?", (history,))]
        seen = c.execute("SELECT thresholds_json, COUNT(*) FROM request_logs WHERE thresholds_json IS NOT NULL "
                         "GROUP BY thresholds_json ORDER BY COUNT(*) DESC LIMIT 20").fetchall()
    out["effective_in_logs"] = [{"thresholds": _json(s), "requests": n} for s, n in seen]
    return out