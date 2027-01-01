import copy
import json

import pytest

from eval.io import read_records
from eval.judge import apply_review, prepare_review, summarize_answers, validate_rows
from eval.plots.charts import plot_live, plot_pairs
from eval.workloads import build_workload, save_workload_bundle


def groups():
    return [{"id": f"g{i}", "topic": "letter case", "seed": f"Is {letter} uppercase?",
             "same": f"Is the letter {letter} uppercase?", "different": f"Is {letter.lower()} uppercase?",
             "reference_seed": "yes", "reference_different": "no"}
            for i, letter in enumerate("QRT")]


def live_rows():
    return [{"id": f"g:{i}", "group": "g", "mode": mode, "query": f"Question {i}",
             "reference": "yes", "answer": "yes", "correct": None, "client_ms": 10 + i,
             "metadata": {"cache": "hit" if mode == "routecache_warm" else "miss",
                          "cost_usd": 0 if mode == "routecache_warm" else .1, "route": "large-model"}}
            for mode in ("routecache_warm", "always_large") for i in range(2)]


def test_workload_keeps_literals_references_and_preceding_parents():
    source = groups()
    before = copy.deepcopy(source)
    rows = build_workload(source, seed=7, shuffle=True, repeats=2)
    assert source == before
    assert rows == build_workload(source, seed=7, shuffle=True, repeats=2)
    assert len(rows) == 15
    seen = {}
    for row in rows:
        if row["parent_id"]:
            parent = seen[row["parent_id"]]
            assert parent["group"] == row["group"]
            if row["kind"] == "repeat":
                assert (row["query"], row["reference"]) == (parent["query"], parent["reference"])
        seen[row["id"]] = row
    assert any(row["query"] == "Is q uppercase?" and row["reference"] == "no" for row in rows)


@pytest.mark.parametrize("options", [{"repeats": -1}, {"repeats": True}, {"seed": True}, {"shuffle": 1}])
def test_workload_rejects_invalid_options(options):
    with pytest.raises(ValueError):
        build_workload(groups(), **options)


def test_workload_rejects_duplicate_queries_and_ids():
    source = groups()
    source[1]["seed"] = source[0]["seed"]
    with pytest.raises(ValueError, match="Repeated exact"):
        build_workload(source)
    with pytest.raises(ValueError, match="Repeated group"):
        build_workload([groups()[0], groups()[0]])


def test_workload_bundle_is_reproducible_and_never_overwrites(tmp_path):
    source = tmp_path / "groups.json"
    source.write_text(json.dumps(groups()))
    first, second = tmp_path / "one", tmp_path / "two"
    one = save_workload_bundle(source, first, seed=12, shuffle=True)
    two = save_workload_bundle(source, second, seed=12, shuffle=True)
    assert one == two
    assert (first / "workload.json").read_bytes() == (second / "workload.json").read_bytes()
    with pytest.raises(FileExistsError):
        save_workload_bundle(source, first)


def test_review_is_blinded_and_applies_only_grades_without_mutating_source():
    rows = live_rows()
    original = copy.deepcopy(rows)
    review = prepare_review(rows, seed=3)
    assert review == prepare_review(rows, seed=3)
    assert all("mode" not in item and "metadata" not in item for item in review)
    for item in review:
        item["correct"] = True
        item["notes"] = "Matches the reference."
    graded = apply_review(rows, list(reversed(review)), require_complete=True)
    assert rows == original
    assert all(row["correct"] is True for row in graded)
    for before, after in zip(rows, graded):
        assert {k: v for k, v in before.items() if k != "correct"} == {k: v for k, v in after.items() if k != "correct"}


@pytest.mark.parametrize("field", ["answer", "query", "reference"])
def test_review_rejects_changed_result_content(field):
    rows = live_rows()
    review = prepare_review(rows)
    review[0][field] = "altered"
    with pytest.raises(ValueError, match="only correct and notes"):
        apply_review(rows, review)


def test_review_rejects_deleted_duplicate_and_foreign_items():
    rows = live_rows()
    review = prepare_review(rows)
    with pytest.raises(ValueError, match="retain every"):
        apply_review(rows, review[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        apply_review(rows, review + [review[0]])
    review[0]["review_id"] = "unknown"
    with pytest.raises(ValueError, match="Unknown"):
        apply_review(rows, review)


@pytest.mark.parametrize("grade", [0, 1, "true", .5, []])
def test_numeric_or_string_grades_are_not_booleans(grade):
    rows = live_rows()
    review = prepare_review(rows)
    review[0]["correct"] = grade
    with pytest.raises(ValueError, match="true, false or null"):
        apply_review(rows, review)


def test_partial_review_does_not_claim_a_complete_wrong_hit_rate():
    rows = live_rows()
    rows[0]["correct"] = False
    summary = summarize_answers(rows)["modes"]["routecache_warm"]
    assert summary["quality_graded"] == 1 and summary["quality_ungraded"] == 1
    assert summary["wrong_answer_hits_observed"] == 1
    assert summary["wrong_answer_rate_per_graded_hit"] == 1
    assert summary["wrong_answer_rate_per_hit"] is None
    assert summary["wrong_answer_rate_per_request"] is None
    with pytest.raises(ValueError, match="incomplete"):
        apply_review(rows, prepare_review(rows), require_complete=True)


def test_failed_requests_remain_in_denominator_and_cannot_be_graded():
    rows = live_rows()[:2]
    rows[0]["correct"] = False
    rows[1].update(error="Timeout", correct=None)
    assert len(prepare_review(rows)) == 1
    result = summarize_answers(rows)["modes"]["routecache_warm"]
    assert result["errors"] == 1
    assert result["wrong_answer_rate_per_hit"] == 1
    assert result["wrong_answer_rate_per_request"] == .5
    rows[1]["correct"] = True
    with pytest.raises(ValueError, match="Failed requests"):
        validate_rows(rows)


def test_no_hits_is_undefined_per_hit_but_zero_per_request():
    result = summarize_answers(live_rows()[2:])["modes"]["always_large"]
    assert result["wrong_answer_rate_per_hit"] is None
    assert result["wrong_answer_rate_per_request"] == 0
    assert result["quality_accuracy"] is None


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1, True])
def test_invalid_costs_are_rejected(bad):
    rows = live_rows()
    rows[0]["metadata"]["cost_usd"] = bad
    with pytest.raises(ValueError, match="cost_usd"):
        validate_rows(rows)


def test_pair_plot_preserves_error_counts_and_writes_real_artifacts(tmp_path):
    rows = [{"id": "one", "label": "equivalent", "served": True},
            {"id": "two", "label": "different", "served": False, "error": "Timeout"}]
    result = plot_pairs(rows, tmp_path / "pairs")
    assert result["served"] == 1 and result["outcomes"]["different"]["errors"] == 1
    assert (tmp_path / "pairs/pair_outcomes.png").read_bytes().startswith(b"\x89PNG")
    assert "<svg" in (tmp_path / "pairs/pair_outcomes.svg").read_text()
    with pytest.raises(FileExistsError):
        plot_pairs(rows, tmp_path / "pairs")


def test_comparison_rejects_mismatched_requests_and_order(tmp_path):
    rows = live_rows()
    rows[-1]["query"] = "A different question"
    with pytest.raises(ValueError, match="same ordered"):
        plot_live(rows, tmp_path / "bad")
    rows = live_rows()
    rows[-1], rows[-2] = rows[-2], rows[-1]
    with pytest.raises(ValueError, match="same ordered"):
        plot_live(rows, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_frontier_requires_complete_grades(tmp_path):
    rows = live_rows()
    summary = plot_live(rows, tmp_path / "partial")
    assert summary["frontier"]["status"] == "not_measured"
    assert not (tmp_path / "partial/cost_wrong_hit.png").exists()
    for row in rows:
        row["correct"] = True
    summary = plot_live(rows, tmp_path / "complete")
    assert summary["frontier"]["modes"] == ["routecache_warm"]
    assert (tmp_path / "complete/cost_wrong_hit.png").is_file()


def test_json_loader_rejects_nonfinite_values_and_accepts_jsonl(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"value": NaN}\n')
    with pytest.raises(ValueError, match="Non-finite"):
        read_records(path)
    path.write_text('{"value": 1}\n\n{"value": 2}\n')
    assert read_records(path) == [{"value": 1}, {"value": 2}]
