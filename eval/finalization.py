"""Frozen final-evaluation inputs and reports. No fitting or threshold search."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import platform
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODES = ("routecache_initial", "routecache_warm", "always_small", "always_large", "router_only")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_groups(path):
    groups = read_json(path)
    if not isinstance(groups, list) or not groups:
        raise ValueError("Expected a nonempty list of evaluation groups.")
    ids, queries = set(), set()
    for group in groups:
        for key in ("id", "topic", "seed", "same", "different", "reference_seed", "reference_different"):
            if not isinstance(group.get(key), str) or not group[key].strip():
                raise ValueError(f"Missing nonempty string: {key}")
        if group["id"] in ids:
            raise ValueError("Repeated group ID.")
        ids.add(group["id"])
        for key in ("seed", "same", "different"):
            if group[key] in queries:
                raise ValueError("Repeated exact query; groups must be separate.")
            queries.add(group[key])
    return groups


def workload(groups):
    return [
        {"id": f"{g['id']}:{kind}", "group": g["id"], "topic": g["topic"],
         "kind": kind, "query": g[kind],
         "reference": g["reference_different"] if kind == "different" else g["reference_seed"]}
        for g in groups for kind in ("seed", "same", "different")
    ]


def candidate_pairs(groups):
    return [
        {"id": f"{g['id']}:{kind}", "group": g["id"], "query_a": g[kind],
         "query_b": g["seed"], "label": "equivalent" if kind == "same" else "different"}
        for g in groups for kind in ("same", "different")
    ]


def audit_key(text):
    # Conservative leakage audit only, never a cache key or pair deduplication rule.
    return " ".join(text.casefold().split())


def historical_queries(value):
    if isinstance(value, list):
        for item in value:
            yield from historical_queries(item)
    elif isinstance(value, dict):
        for key in ("query", "query_a", "query_b", "seed", "same", "different"):
            item = value.get(key)
            if isinstance(item, str):
                yield item
            elif isinstance(item, list):
                yield from (q for q in item if isinstance(q, str))


def leakage_audit(groups, source_paths):
    fresh = {audit_key(row["query"]) for row in workload(groups)}
    result = {}
    for path in source_paths:
        path = Path(path)
        if path.is_file():
            previous = {audit_key(q) for q in historical_queries(read_json(path))}
            result[str(path.relative_to(ROOT))] = {
                "overlapping_queries": len(fresh & previous), "sha256": fingerprint(path),
            }
    return result


def prepare(dataset, output):
    groups = load_groups(dataset)
    sources = [ROOT / "data/groups.json", *sorted((ROOT / "data").glob("traffic_batch*.json")),
               *sorted((ROOT / "data/pairs").glob("*.json")),
               *sorted((ROOT / "data").glob("router_labels*.json"))]
    audit = leakage_audit(groups, sources)
    if any(row["overlapping_queries"] for row in audit.values()):
        raise ValueError("Evaluation queries overlap prior data: " + json.dumps(audit))
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "groups.json", groups)
    write_json(output / "workload.json", workload(groups))
    write_json(output / "pairs.json", candidate_pairs(groups))
    code = [p for folder in ("app", "config", "scripts", "eval")
            for p in (ROOT / folder).rglob("*.py")]
    files = set(code + list((ROOT / "config").glob("*.yaml")))
    files.update((ROOT / "models/verifier_ft_deberta").glob("*"))
    files.update([ROOT / "data/router_model_v2.pkl", ROOT / "pyproject.toml", Path(dataset).resolve()])
    fingerprints = {str(p.relative_to(ROOT)): fingerprint(p) for p in sorted(files) if p.is_file()}
    packages = {}
    for package in ("torch", "transformers", "sentence-transformers", "faiss-cpu", "scikit-learn", "fastapi", "httpx"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    from config.config import load_config
    config = load_config().model_dump()
    write_json(output / "config_snapshot.json", config)
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "python": platform.python_version(), "platform": platform.platform(), "packages": packages,
        "files": fingerprints, "groups_sha256": fingerprint(output / "groups.json"),
        "config_snapshot_sha256": fingerprint(output / "config_snapshot.json"),
        "historical_overlap": audit, "n_groups": len(groups), "n_pairs": len(groups) * 2,
        "n_queries": len(groups) * 3, "live_requests_all_modes": len(groups) * 3 * len(MODES),
        "limits": [
            "Synthetic pilot; references were written before any scoring and need human review.",
            "Exact/casefolded whitespace overlap audited; this is not a semantic independence guarantee.",
            "Pairs within a group are correlated. Pair-level Wilson bounds are descriptive.",
            "This small pilot cannot establish a general 2% wrong-answer guarantee.",
            "Do not tune on these results and continue calling this set untouched.",
        ],
    }
    write_json(output / "manifest.json", manifest)
    return manifest


def verify_frozen(output):
    output = Path(output)
    manifest = read_json(output / "manifest.json")
    changed = [name for name, digest in manifest["files"].items()
               if not (ROOT / name).is_file() or fingerprint(ROOT / name) != digest]
    for filename, key in (("groups.json", "groups_sha256"), ("config_snapshot.json", "config_snapshot_sha256")):
        if fingerprint(output / filename) != manifest[key]:
            changed.append(filename)
    if changed:
        raise ValueError("Frozen inputs changed; make a new run instead: " + ", ".join(changed))
    return manifest


def percentile(values, fraction):
    if not values:
        return None
    values = sorted(values)
    pos = (len(values) - 1) * fraction
    lo, hi = math.floor(pos), math.ceil(pos)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def summarize_pairs(rows, ceiling):
    from app.tuning.optimizer import wilson_bounds
    ok = [r for r in rows if not r.get("error")]
    served = [r for r in ok if r["served"]]
    wrong = sum(r["label"] == "different" for r in served)
    positives = sum(r["label"] == "equivalent" for r in rows)
    warm_verify = [r["verifier_ms"] for r in ok
                   if r.get("verifier_ms") is not None and not r.get("first_verifier_call")]
    upper = wilson_bounds(wrong / len(served), len(served), 1.645)[1] if served else None
    return {
        "scope": "Synthetic candidate-pair pilot, supplied large-tier cached candidate; no retrieval or generated-answer grading",
        "n_pairs": len(rows), "errors": len(rows) - len(ok), "served": len(served), "wrong": wrong,
        "wrong_rate_upper_descriptive": upper, "ceiling": ceiling,
        "meets_pair_bound": bool(upper is not None and upper <= ceiling and len(rows) == len(ok)),
        "acceptance_status": "PILOT_ONLY_NOT_CERTIFICATION",
        "reusable_pair_recall": (len(served) - wrong) / positives if positives else None,
        "local_decision_p50_ms": percentile([r["elapsed_ms"] for r in ok], .5),
        "local_decision_p95_ms": percentile([r["elapsed_ms"] for r in ok], .95),
        "warm_verifier_p50_ms": percentile(warm_verify, .5),
        "warm_verifier_p95_ms": percentile(warm_verify, .95),
        "warm_verifier_samples": len(warm_verify),
        "first_verifier_call_ms": next((r.get("verifier_ms") for r in rows if r.get("first_verifier_call")), None),
        "wrong_pair_ids": [r["id"] for r in served if r["label"] == "different"],
    }


def mode_options(mode):
    if mode in ("routecache_initial", "routecache_warm"):
        return {}
    if mode == "router_only":
        return {"bypass_cache": True}
    if mode in ("always_small", "always_large"):
        return {"bypass_cache": True, "force_model": mode.removeprefix("always_")}
    raise ValueError("Unknown evaluation mode.")


def summarize_live(rows):
    for row in rows:
        grade = row.get("correct")
        if grade is not None and type(grade) is not bool:
            raise ValueError("Answer grades must be true, false or null")
        if row.get("error") and grade is not None:
            raise ValueError("Failed requests cannot receive an answer grade")
    summaries = {}
    for mode in MODES:
        attempted = [r for r in rows if r["mode"] == mode]
        if not attempted:
            continue
        good = [r for r in attempted if not r.get("error")]
        times = [r["client_ms"] for r in good]
        verify = [r["client_ms"] for r in good if r["metadata"].get("zone") == "VERIFY"]
        costs = [r["metadata"]["cost_usd"] for r in good]
        graded = [r for r in good if isinstance(r.get("correct"), bool)]
        hits = [r for r in good if r["metadata"]["cache"] in ("hit", "verified_hit")]
        summaries[mode] = {
            "attempted": len(attempted), "completed": len(good), "errors": len(attempted) - len(good),
            "reported_cost_usd": sum(costs), "cost_per_completed_request": sum(costs) / len(good) if good else None,
            "client_p50_ms": percentile(times, .5), "client_p95_ms": percentile(times, .95),
            "verify_zone_client_p95_ms": percentile(verify, .95), "verify_zone_samples": len(verify),
            "cache_hits": len(hits), "routes": dict(Counter(r["metadata"].get("route") for r in good)),
            "quality_graded": len(graded),
            "quality_accuracy": sum(r["correct"] for r in graded) / len(graded) if graded else None,
            "quality_status": "complete" if good and len(graded) == len(good) else "human_review_required",
        }
    return summaries
