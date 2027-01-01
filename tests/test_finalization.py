import json

import pytest

from eval import finalization as f


def groups():
    return [{"id": "g1", "topic": "case", "seed": "Is Q uppercase?", "same": "Is Q an uppercase letter?",
             "different": "Is q uppercase?", "reference_seed": "yes", "reference_different": "no"}]


def test_workload_keeps_seed_before_reuse_and_preserves_case():
    rows = f.workload(groups())
    assert [r["kind"] for r in rows] == ["seed", "same", "different"]
    assert [r["reference"] for r in rows] == ["yes", "yes", "no"]
    pairs = f.candidate_pairs(groups())
    assert pairs[1]["query_a"] != pairs[1]["query_b"]
    assert pairs[1]["label"] == "different"


def test_leakage_audit_detects_case_and_spacing_variants(tmp_path, monkeypatch):
    monkeypatch.setattr(f, "ROOT", tmp_path)
    path = tmp_path / "old.json"
    f.write_json(path, [{"same": ["  is  Q UPPERCASE? "], "different": []}])
    assert f.leakage_audit(groups(), [path])["old.json"]["overlapping_queries"] == 1


def test_baseline_overrides_do_not_silently_use_cache():
    assert f.mode_options("always_small") == {"bypass_cache": True, "force_model": "small"}
    assert f.mode_options("always_large") == {"bypass_cache": True, "force_model": "large"}
    assert f.mode_options("router_only") == {"bypass_cache": True}
    assert f.mode_options("routecache_initial") == f.mode_options("routecache_warm") == {}
    with pytest.raises(ValueError):
        f.mode_options("other")


def test_latency_and_quality_summary_does_not_invent_missing_grades():
    rows = [
        {"mode": "always_small", "client_ms": 10, "correct": None,
         "metadata": {"cost_usd": .1, "cache": "miss", "route": "small-model", "zone": None}},
        {"mode": "always_small", "client_ms": 30, "correct": None,
         "metadata": {"cost_usd": .2, "cache": "miss", "route": "large-model", "zone": None}},
        {"mode": "always_small", "client_ms": 50, "error": "Timeout"},
    ]
    summary = f.summarize_live(rows)["always_small"]
    assert summary["attempted"] == 3 and summary["completed"] == 2 and summary["errors"] == 1
    assert summary["client_p50_ms"] == 20 and summary["client_p95_ms"] == 29
    assert summary["quality_accuracy"] is None
    assert summary["routes"]["large-model"] == 1  # fallback is visible in a nominal small-model arm
    assert summary["reported_cost_usd"] == pytest.approx(.3)


def test_pair_summary_keeps_errors_and_separates_cold_verifier():
    rows = [
        {"id": "a", "label": "equivalent", "served": True, "elapsed_ms": 1000,
         "verifier_ms": 900, "first_verifier_call": True},
        {"id": "b", "label": "different", "served": True, "elapsed_ms": 20,
         "verifier_ms": 10, "first_verifier_call": False},
        {"id": "c", "label": "equivalent", "served": False, "elapsed_ms": 50, "error": "Timeout"},
    ]
    summary = f.summarize_pairs(rows, .02)
    assert summary["served"] == 2 and summary["wrong"] == 1 and summary["errors"] == 1
    assert summary["warm_verifier_p95_ms"] == 10
    assert summary["first_verifier_call_ms"] == 900
    assert summary["wrong_pair_ids"] == ["b"]
    assert not summary["meets_pair_bound"]
    assert summary["acceptance_status"] == "PILOT_ONLY_NOT_CERTIFICATION"


def test_frozen_run_rejects_changed_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(f, "ROOT", tmp_path)
    source = tmp_path / "model.txt"
    source.write_text("original")
    run = tmp_path / "run"
    run.mkdir()
    f.write_json(run / "groups.json", groups())
    f.write_json(run / "config_snapshot.json", {"threshold": .9})
    f.write_json(run / "manifest.json", {
        "files": {"model.txt": f.fingerprint(source)},
        "groups_sha256": f.fingerprint(run / "groups.json"),
        "config_snapshot_sha256": f.fingerprint(run / "config_snapshot.json"),
    })
    f.verify_frozen(run)
    source.write_text("changed")
    with pytest.raises(ValueError, match="Frozen inputs changed"):
        f.verify_frozen(run)


def test_pilot_is_valid_and_has_long_prompt_coverage():
    dataset = f.load_groups(f.ROOT / "eval/final_acceptance_pilot.json")
    assert len(dataset) == 24
    assert any(len(g["seed"].split()) > 96 for g in dataset)
    assert len(f.workload(dataset)) == 72


def test_frozen_labels_must_be_nonempty_and_exact_queries_unique(tmp_path):
    path = tmp_path / "bad.json"
    bad = groups()
    bad[0]["different"] = bad[0]["seed"]
    f.write_json(path, bad)
    with pytest.raises(ValueError, match="Repeated exact"):
        f.load_groups(path)


def test_benchmark_dry_run_cannot_create_http_client(tmp_path, monkeypatch):
    import httpx
    from scripts import final_evaluation as runner

    f.write_json(tmp_path / "groups.json", groups())
    monkeypatch.setattr(runner, "verify_frozen", lambda run: {})
    monkeypatch.setattr(httpx, "Client", lambda **kw: pytest.fail("Dry runs must not make HTTP requests"))
    assert runner.benchmark(tmp_path, "http://127.0.0.1:8001", False, None, 10) == 0


def test_live_run_requires_request_limit_before_opening_http_client(tmp_path, monkeypatch):
    import httpx
    from scripts import final_evaluation as runner

    f.write_json(tmp_path / "groups.json", groups())
    monkeypatch.setattr(runner, "verify_frozen", lambda run: {})
    monkeypatch.setattr(httpx, "Client", lambda **kw: pytest.fail("Check the limit before any HTTP request"))
    with pytest.raises(ValueError, match="max-requests"):
        runner.benchmark(tmp_path, "http://127.0.0.1:8001", True, 1, 10)
