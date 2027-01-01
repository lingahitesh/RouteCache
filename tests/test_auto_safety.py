"""Safety checks use temporary stores only. No production config changes or model calls."""
import json
import math
import sys
from types import SimpleNamespace

import pytest

from app.tuning.store import TuningStore
from app.tuning.tuner import ThresholdTuner, make_canary
from eval.sustained_load import overlap, request_number
from scripts import tune_thresholds

BASE = (.82, 1.0)


def test_matched_benchmarks_freeze_auto_only_within_isolated_run():
    from contextlib import ExitStack
    from eval.fixed_policy import freeze_thresholds
    cfg = SimpleNamespace(tuning=SimpleNamespace(mode="auto", canary_path="development.json"))
    with ExitStack() as stack:
        freeze_thresholds(stack, cfg)
        assert cfg.tuning.mode == "shadow" and cfg.tuning.canary_path is None
    assert cfg.tuning.mode == "auto" and cfg.tuning.canary_path == "development.json"


def test_batched_canary_embeds_each_normalized_question_once(tmp_path):
    from app.tuning.wiring import _development_canary
    path = tmp_path / "canary.json"
    path.write_text(json.dumps([dict(query_a="  Where is the lake? ", query_b="Locate the lake.",
                                     label="equivalent")] * 2))

    class Embeddings:
        def embed(self, _):
            raise AssertionError("expected a batch")

        def embed_batch(self, texts):
            assert texts == ["Where is the lake?", "Locate the lake."]
            return [[1.0], [1.0]]

    verifier = SimpleNamespace(check=lambda **_: SimpleNamespace(verdict="SAFE"))
    canary = _development_canary(str(path), Embeddings().embed, verifier)
    assert canary(*BASE) == sample(1)


def sample(n=200, errors=0):
    return {"served": n, "wrong": errors, "wrong_rate": errors/n if n else 0.0}


def clean(*_):
    return sample()


@pytest.fixture
def store(tmp_path):
    db = TuningStore(str(tmp_path/"test.db"))
    yield db
    db.close()


def auto(store, canary=clean):
    return ThresholdTuner(store, *BASE, mode="auto", canary=canary)


def test_semantic_window_resumes_and_separates_answer_failures(tmp_path):
    path = str(tmp_path / "semantic.db")
    store = TuningStore(path, semantic_only=True)
    tuner = auto(store)
    assert tuner.status()["answer_reviews"]["upper95"] is None
    for i in range(49):
        tuner.record_verification(str(i), .91, "SAFE", .99999, 0)
    store.close()
    store = TuningStore(path, semantic_only=True)
    try:
        tuner = auto(store)
        assert tuner.status()["new_observations"] == 49
        tuner.record_verification("49", .91, "SAFE", .99999, 0)
        assert tuner.thresholds()[0] > BASE[0]
        with store._db as db:
            db.execute("INSERT INTO cache_entries(query,embedding_id,answer,source_model,route_decision,"
                       "system_context_hash,temperature,ttl_expires_at) "
                       "VALUES ('q',1,'a','small','small','hash',0,'2040-01-01')")
            for i in range(30):
                db.execute("INSERT INTO request_logs(request_id,query_text,query_hash,route,served_entry_id)"
                           " VALUES (?,'q','h','cache',1)", (str(i),))
                db.execute("INSERT INTO wrong_hit_labels(request_id,served_entry_id,pair_level_label,"
                           "answer_level_verdict) VALUES (?,1,'equivalent','wrong')", (str(i),))
        tuner.record_gold("1", .91, False, "judge")
        store.add_observation(.92, False, "offline", dataset_split="test")
        status = tuner.status()
        assert status["semantic_reviews"]["failures"] == 0
        assert status["answer_reviews"]["failures"] == 30
        assert status["new_observations"] == 0
        assert len(store.observations()) == 50 and all(o.ok for o in store.observations())
        tuner.retune(force=True)
        assert not tuner.paused
        with store._db as db:
            db.execute("UPDATE wrong_hit_labels SET pair_level_label='non_equivalent' WHERE request_id='1'")
        assert sum(not o.ok for o in store.observations()) == 1
        tuner.retune(force=True)
        assert tuner.paused and tuner.thresholds() == BASE
        assert auto(store).paused
    finally:
        store.close()


def evidence(store, similarity=.91, n=200):
    with store._db:
        store._db.executemany(
            "INSERT INTO tuning_observations(observation_key,dataset_split,similarity,ok,source) "
            "VALUES (?, 'live', ?, 1, 'verifier')", [(str(i), similarity) for i in range(n)])


def test_reviewed_hits_count_incomplete_answers_once_and_prefer_explicit_verdicts(store):
    with store._db:
        store._db.execute("INSERT INTO cache_entries(query,embedding_id,answer,source_model,route_decision,"
                          "system_context_hash,temperature,ttl_expires_at) "
                          "VALUES ('q',1,'a','small','small','hash',0,'2040-01-01')")
        for i, (pair, answer) in enumerate([
            ("equivalent", "wrong"), ("equivalent", "insufficient"), ("non_equivalent", "insufficient"),
            ("equivalent", "correct"), ("non_equivalent", "unjudged"), ("equivalent", "unjudged")
        ]):
            store._db.execute("INSERT INTO request_logs(request_id,query_text,query_hash,route,served_entry_id)"
                              " VALUES (?,'q','h','cache',1)", (str(i),))
            store._db.execute("INSERT INTO wrong_hit_labels(request_id,served_entry_id,pair_level_label,"
                              "answer_level_verdict) VALUES (?,1,?,?)", (str(i), pair, answer))
    t = auto(store)
    t.record_gold("1", .99, True, "judge")
    t.record_gold("3", .99, False, "judge")
    assert store.reviewed_hits(0, 100) == (5, 4)
    assert store.reviewed_hits(2, 100) == (3, 2)
    assert store.reviewed_hits(0, 2) == (2, 1)


@pytest.mark.parametrize("canary,reason", [
    (None, "canary_unavailable"),
    (lambda *_: 1/0, "canary_unavailable"),
    (lambda *_: {}, "canary_unavailable"),
    (lambda *_: sample(0), "canary_insufficient"),
    (lambda *_: sample(132), "canary_insufficient"),
    (lambda *_: sample(200, 6), "canary_blocked"),
    (lambda *_: dict(sample(), wrong_rate=math.nan), "canary_invalid"),
    (lambda *_: dict(sample(), wrong=-1), "canary_invalid"),
    (lambda *_: dict(sample(), wrong=10), "canary_invalid"),
])
def test_no_auto_change_without_safe_baseline(store, canary, reason):
    tuner = auto(store, canary)
    evidence(store)
    result = tuner.retune()
    assert not result["applied"] and result["reason"] == reason
    assert tuner.thresholds() == BASE and store.latest_applied() is None


@pytest.mark.parametrize("candidate,expected", [
    (sample(500, 1), "canary_blocked"),  # below absolute ceiling but regressed
    (sample(1000, 21), "canary_blocked"),
    (sample(100), "canary_insufficient"),
])
def test_candidate_checked_even_for_tightening(store, candidate, expected):
    tuner = auto(store, lambda *pair: clean() if pair == BASE else candidate)
    evidence(store, n=80)
    result = tuner.retune()
    assert result["info"]["proposed"][0] > BASE[0]
    assert result["reason"] == expected and tuner.thresholds() == BASE


def test_old_manual_change_does_not_override_config(store):
    store.save_history(.847, .93, "manual", "cli_apply", {}, True)
    assert auto(store).thresholds() == BASE
    assert store.latest_applied() == (.847, .93)  # historical record preserved


def test_missing_canary_on_restart_rolls_back_and_latches(store):
    t = auto(store)
    evidence(store)
    assert t.retune()["applied"]
    assert auto(store).thresholds() == t.thresholds() != BASE
    blocked = auto(store, None)
    assert blocked.thresholds() == BASE and blocked.paused
    assert store.last_change()[1] == "rollback"
    restarted = auto(store)
    assert restarted.paused and restarted.retune(force=True) is None


def test_changed_canary_or_base_cannot_restore_previous_approval(store):
    t = auto(store)
    evidence(store)
    assert t.retune()["applied"]
    restarted = ThresholdTuner(store, .81, 1., mode="auto", canary=clean)
    assert restarted.thresholds() == (.81, 1.) and restarted.paused
    assert store.last_change()[3]["cause"] == "untrusted_history"


def test_active_canary_failure_rolls_back_even_without_new_proposal(store):
    state = {"value": sample()}
    t = auto(store, lambda *_: state["value"])
    evidence(store)
    assert t.retune()["applied"]
    state["value"] = sample(200, 10)
    r = t.retune(force=True)
    assert r["reason"] == "rollback" and r["info"]["cause"] == "canary_blocked"
    assert t.thresholds() == BASE and t.paused


def test_active_relative_regression_below_ceiling_rolls_back(store):
    state = {"errors": 0}
    t = auto(store, lambda *p: sample(500, 0 if p == BASE else state["errors"]))
    evidence(store)
    assert t.retune()["applied"]
    state["errors"] = 1
    assert t.retune(force=True)["reason"] == "rollback"
    assert t.paused and t.thresholds() == BASE


def test_reviewed_hit_regression_persists_and_requires_explicit_resume(store, monkeypatch):
    t = auto(store)
    evidence(store)
    assert t.retune()["applied"]
    with store._db:
        store._db.executemany(
            "INSERT INTO request_logs(request_id,query_text,query_hash,route) VALUES (?,'q','hash',?)",
            [(f"r{i}", "cache" if i < 30 else "large-model") for i in range(31)])
    for i in range(31):
        t.record_gold(f"r{i}", .99, i != 0, "user")
    t.record_gold("r0", .99, False, "judge")
    assert store.reviewed_hits(0, 100) == (30, 1)
    assert t.paused and t.thresholds() == BASE
    assert store.last_change()[3]["cause"] == "review_ceiling"
    assert auto(store).paused
    monkeypatch.setattr(sys, "argv", ["tune_thresholds.py", "resume", "--db", store.db_path,
                                    "--t-low", "0.82", "--t-high", "1.0"])
    tune_thresholds.main()
    restarted = auto(store)
    assert not restarted.paused and restarted.thresholds() == BASE


def test_shadow_never_applies_or_rolls_back(store):
    t = ThresholdTuner(store, *BASE, mode="shadow")
    evidence(store)
    assert not t.retune()["applied"]
    with pytest.raises(ValueError):
        t.rollback()
    assert store.latest_applied() is None and t.thresholds() == BASE


def test_count_eligible_rows_not_gaps(store):
    t = auto(store)
    for i in range(55):
        store.add_observation(.99, True, "offline", observation_key=f"test{i}", dataset_split="test")
    store.add_observation(.95, True, "verifier")
    assert t.retune() is None


def test_rare_exploration_cannot_reverse_direction(store):
    t = auto(store)
    evidence(store, .83, 176)
    for i in range(2):
        store.add_observation(.79, True, "verifier", propensity=.05, request_id=f"explore{i}")
    r = t.retune()
    assert r["reason"] == "unstable_exploration" and t.thresholds() == BASE


def test_wiring_with_invalid_dataset_cannot_apply(tmp_path):
    from app.tuning.wiring import build_tuner
    from config.config import load_config
    cfg = load_config().model_copy(deep=True)
    cfg.logging.db_path = str(tmp_path/"isolated.db")
    cfg.tuning.mode = "auto"
    cfg.tuning.canary_path = str(tmp_path/"missing.json")
    t = build_tuner(cfg, None, None)
    try:
        evidence(t.store)
        assert t.retune()["reason"] == "canary_unavailable"
        assert t.thresholds() == BASE
    finally:
        t.store.close()


@pytest.mark.parametrize("verdict,approved", [("SAFE", True), ("ERROR", False)])
def test_development_canary_loaded_through_service_wiring(tmp_path, verdict, approved):
    from app.tuning.wiring import build_tuner
    from config.config import load_config

    pairs = [{"query_a": f"item {i}", "query_b": f"item {i}", "label": "equivalent"}
             for i in range(133)]
    path = tmp_path / "development.json"
    path.write_text(json.dumps(pairs))
    cfg = load_config().model_copy(deep=True)
    cfg.logging.db_path = str(tmp_path/"test.db")
    cfg.tuning.mode = "auto"
    cfg.tuning.canary_path = str(path)
    verifier = SimpleNamespace(check=lambda **_: SimpleNamespace(verdict=verdict))
    t = build_tuner(cfg, lambda _: [1.0], verifier)
    try:
        evidence(t.store)
        result = t.retune()
        assert result["applied"] is approved
        assert (t.thresholds() != BASE) is approved
        if not approved:
            assert result["reason"] == "canary_unavailable"
    finally:
        t.store.close()


def test_overlap_counts_area_not_just_peak():
    events = [(0, 1)]*49 + [(2, 1), (5, -1)] + [(8, -1)]*49
    stats = overlap(events, 1, 7)
    assert stats["minimum"] == 49 and stats["peak"] == 50
    assert stats["mean"] == 49.5 and stats["seconds_at_least_50"] == 3


def test_load_phases_keep_cold_queries_distinct():
    cold = [request_number("cold", i, j, 80) for i in range(80) for j in range(10)]
    assert len({n for n, fresh in cold if fresh and n > 150}) == 800
    assert [request_number("mixed", 0, j, 80) for j in range(2)] == [(10000, True), (101, False)]
    assert request_number("warm", 49, 15, 50) == (150, False)


def test_canary_duplicates_and_identity():
    def build(pairs):
        return make_canary(pairs, lambda _: [1.0], lambda *_: True)

    pair = {"query_a": "alpha", "query_b": "beta", "label": "equivalent"}
    repeated = build([pair] * 200)
    assert repeated(*BASE) == sample(1)
    assert repeated.fingerprint == build([pair]).fingerprint
    assert repeated.fingerprint != build([dict(pair, query_b="gamma")]).fingerprint
    with pytest.raises(ValueError, match="contradictory"):
        build([pair, dict(pair, label="different")])


def test_changed_development_data_requires_reapproval(store):
    def canary(*pair):
        return clean()

    canary.fingerprint = "original"
    t = auto(store, canary)
    evidence(store)
    assert t.retune()["applied"]
    canary.fingerprint = "replacement"
    restarted = auto(store, canary)
    assert restarted.paused and restarted.thresholds() == BASE


def test_inconsistent_history_cannot_restore(store):
    t = auto(store)
    evidence(store)
    assert t.retune()["applied"]
    with store._db:
        store._db.execute("UPDATE threshold_history SET t_low=.81 WHERE applied=1")
    restarted = auto(store)
    assert restarted.paused and restarted.thresholds() == BASE


def test_history_write_failure_cannot_activate_a_proposal(store, monkeypatch):
    def fail(*args):
        raise OSError("disk full")

    t = auto(store)
    evidence(store)
    monkeypatch.setattr(store, "save_history", fail)
    with pytest.raises(OSError):
        t.retune()
    assert t.thresholds() == BASE and store.latest_applied() is None


def test_offline_reviews_detected_on_restart(store):
    t = auto(store)
    evidence(store)
    assert t.retune()["applied"]
    with store._db:
        store._db.execute("INSERT INTO cache_entries(id,query,embedding_id,answer,source_model,route_decision) "
                          "VALUES (1,'q',1,'a','large','large')")
        store._db.executemany(
            "INSERT INTO request_logs(request_id,query_text,query_hash,route,served_entry_id) "
            "VALUES (?,'q','hash','cache',1)", [(str(i),) for i in range(30)])
        store._db.executemany(
            "INSERT INTO wrong_hit_labels(request_id,served_entry_id,answer_level_verdict) VALUES (?,1,?)",
            [(str(i), 'wrong' if i == 0 else 'correct') for i in range(30)])
    restarted = auto(store)
    assert restarted.paused and restarted.thresholds() == BASE
    assert store.last_change()[3]["cause"] == "review_ceiling"


def test_operator_rollback_and_no_manual_bypass(store, monkeypatch):
    t = auto(store)
    evidence(store)
    assert t.retune()["applied"]
    options = ["--db", store.db_path, "--t-low", "0.82", "--t-high", "1.0"]
    monkeypatch.setattr(sys, "argv", ["tune_thresholds.py", "rollback", *options])
    tune_thresholds.main()
    assert auto(store).paused
    monkeypatch.setattr(sys, "argv", ["tune_thresholds.py", "apply", *options])
    with pytest.raises(SystemExit) as exc:
        tune_thresholds.main()
    assert exc.value.code == 2 and auto(store).paused
