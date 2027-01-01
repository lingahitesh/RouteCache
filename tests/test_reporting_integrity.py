"""Regression checks for development inputs, live metrics and reviewed results."""

from collections import Counter
import json

import pytest

from app.metrics.recorder import MetricsRecorder
from app.pair_schema import development_pairs
from app.tuning.calibrate import build_features
from app.tuning.compare import score_pairs
from app.tuning.finetune import load_pairs, training_examples
from app.tuning.wiring import _development_canary
from eval.stress_sets.code_mixed import generate_code_mixed_pairs
from scripts import check_config_on_pairs, final_evaluation, tune_thresholds


def test_held_out_hinglish_keeps_both_labels_for_evaluation_only(tmp_path, monkeypatch):
    rows = generate_code_mixed_pairs()
    path = tmp_path / "renamed.json"
    path.write_text(json.dumps(rows))
    checked = check_config_on_pairs.load_pairs([path])
    assert Counter(row["label"] for row in checked) == {"equivalent": 120, "different": 120}
    for read in (development_pairs, load_pairs):
        with pytest.raises(ValueError, match="held-out"):
            read(path)
    with pytest.raises(ValueError, match="held-out"):
        training_examples(rows)
    with pytest.raises(ValueError, match="held-out"):
        _development_canary(str(path), None, None)
    monkeypatch.setattr("sys.argv", ["tune_thresholds.py", "seed-pairs", str(path)])
    monkeypatch.setattr(tune_thresholds, "TuningStore", lambda *_: pytest.fail("Unexpected tuning write"))
    with pytest.raises(ValueError, match="held-out"):
        tune_thresholds.main()


@pytest.mark.parametrize("label", ["equivalant", None, "", 1, False])
def test_invalid_pair_labels_fail_before_scoring(tmp_path, label):
    good = {"query_a": "What is a cat?", "query_b": "Define cat", "label": "equivalent"}
    pairs = [good, {**good, "label": label}]
    path = tmp_path / "data.json"
    path.write_text(json.dumps(pairs))

    def unused(*args):
        pytest.fail("A model ran before validation")

    for fn in (build_features, score_pairs):
        with pytest.raises(ValueError, match="label"):
            fn(pairs, unused)
    with pytest.raises(ValueError, match="label"):
        check_config_on_pairs.load_pairs([path])


def test_negative_aliases_are_retained_in_development(tmp_path):
    pairs = [{"query_a": "Is Q uppercase?", "query_b": "Is q uppercase?", "label": "non_equivalent"}]
    path = tmp_path / "dev.json"
    path.write_text(json.dumps(pairs))
    assert load_pairs(path)[0]["label"] == "different"
    assert build_features(pairs, lambda _: [1])[0].label == 0
    assert score_pairs(pairs, lambda *_: 1)[0][0].label == 0


def test_zero_baseline_never_implies_savings():
    recorder = MetricsRecorder()
    assert recorder.snapshot()["cost_saved_percent"] is None
    recorder.record_request("large", "MISS", .001, 0, None, 1)
    assert recorder.snapshot()["cost_saved_percent"] is None
    recorder.record_request("small", "MISS", .002, .002, None, 1)
    assert recorder.snapshot()["cost_saved_percent"] == -50
    recorder.reset()
    recorder.record_request("serve", "SERVE", 0, .002, None, 1)
    assert recorder.snapshot()["cost_saved_percent"] == 100


@pytest.mark.parametrize("cache,verdict,expected", [
    ("verified_hit", "SAFE", True), ("verified_hit", None, True), ("hit", None, False),
])
def test_playground_explains_backend_serve_action(cache, verdict, expected):
    pytest.importorskip("PySide6")
    from frontend.api_client import ChatResult
    from frontend.pages.playground import result_view

    meta = {"cache": cache, "decision": "serve", "route": "cache",
            "zone": "VERIFY" if expected else "SERVE", "verifier": {"verdict": verdict}}
    view = result_view(ChatResult("one", "answer", "stop", meta, 10))
    facts = dict(view["facts"])
    assert ("verified first" in facts["Result"]) == expected
    assert ("verifier approved" in facts["Decision"]) == expected
    assert ("without running" in view["outcome"]) != expected
    assert ("verifier approved" in view["outcome"]) == expected


@pytest.mark.parametrize("grade", [0, 1, 0.0, 1.0, "false", True, False, None])
def test_legacy_grade_validation_and_evidence_preservation(tmp_path, monkeypatch, grade):
    raw = {"mode": "always_large", "correct": None, "client_ms": 5,
           "metadata": {"cache": "miss", "cost_usd": .01}}
    (tmp_path / "live_rows.jsonl").write_text(json.dumps(raw))
    (tmp_path / "answer_review.json").write_text(json.dumps([dict(raw, correct=grade)]))
    prior = tmp_path / "live_summary.json"
    prior.write_bytes(b"existing result")
    output = tmp_path / "graded_summary.json"
    monkeypatch.setattr("sys.argv", ["final_evaluation.py", "summarize", "--run", str(tmp_path)])
    if type(grade) is bool or grade is None:
        assert final_evaluation.main() == 0
        summary = json.loads(output.read_text())["always_large"]
        assert summary["quality_graded"] == int(grade is not None)
        assert summary["quality_accuracy"] == grade
        with pytest.raises(FileExistsError):
            final_evaluation.main()
    else:
        with pytest.raises(ValueError, match="grades"):
            final_evaluation.main()
        assert not output.exists()
    assert prior.read_bytes() == b"existing result"
