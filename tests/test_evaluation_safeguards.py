import json

import httpx
import numpy as np
import pytest

from eval.io import read_records, write_json
from eval.metrics.bootstrap import bootstrap_ci, bootstrap_cost_saved, bootstrap_wrong_hit_rate
from eval.stress_sets.adversarial import save_adversarial_set
from eval.stress_sets.error_analysis import analyze_by_category, run_adversarial_evaluation
from eval.workload_generator import WorkloadConfig, generate_workload, save_workload
from scripts.first_evaluation import report


@pytest.mark.parametrize("query", [
    "Is Q uppercase?", "Print 'What is  Q?' exactly??", "How do I print this?\n    print('X  y')\n",
])
def test_wrappers_preserve_the_entire_original(query):
    config = WorkloadConfig(total_requests=32, exact_repeat_rate=0, paraphrase_rate=1)
    rows = generate_workload([query], config)
    assert rows == generate_workload([query], config)
    for row in rows[1:]:
        assert row["type"] == "paraphrase" and row["parent_request_id"] == 0
        assert row["query"] != query and row["query"].endswith(query)


@pytest.mark.parametrize("save", [save_adversarial_set, lambda path: save_workload([{"query": "Q"}], path)])
def test_existing_inputs_are_preserved(tmp_path, save):
    path = tmp_path / "new" / "queries.json"
    save(path)
    assert read_records(path)
    path.write_bytes(b"prior data\r\n")
    with pytest.raises(FileExistsError):
        save(path)
    assert path.read_bytes() == b"prior data\r\n"


@pytest.mark.parametrize("system,baseline", [
    ([1], [1, 2]), ([1, 2], [1]), ([], []), ([float("nan")], [1]),
    ([1], [float("inf")]), ([1], [-1]), ([[1]], [[1]]),
])
def test_invalid_cost_pairs_fail(system, baseline):
    with pytest.raises(ValueError):
        bootstrap_cost_saved(system, baseline)


def test_zero_cost_is_undefined_even_in_one_resample():
    assert bootstrap_cost_saved([1, 2], [0, 0]) == (None, None, None)
    assert bootstrap_cost_saved([1, 2], [0, 6]) == (50, None, None)


def test_resamples_keep_nonadjacent_group_rows_and_paired_costs_together():
    groups = ["a", "b", "a"]
    # The two rows of a have opposite savings, but cancel in every complete block.
    assert bootstrap_cost_saved([0, 1, 3], [2, 2, 4], groups=groups) == (50, 50, 50)
    sizes = set()

    def check_block(values):
        sizes.add(len(values))
        assert (values == 1).sum() == (values == 3).sum()
        return np.mean(values)

    assert bootstrap_ci([1, 2, 3], check_block, groups=groups) == (2, 2, 2)
    assert sizes == {2, 3, 4}


@pytest.mark.parametrize("groups", [["a"], ["a", None], ["a", ""], "ab"])
def test_bad_blocks_cannot_fall_back_to_independent_rows(groups):
    with pytest.raises(ValueError, match="group|Group"):
        bootstrap_wrong_hit_rate([True, False], groups=groups)


def test_boundary_rates_and_insufficient_groups():
    assert bootstrap_wrong_hit_rate([False] * 6) == pytest.approx((0, 0, .4592581264))
    assert bootstrap_wrong_hit_rate([True] * 6) == pytest.approx((1, .5407418736, 1))
    assert bootstrap_wrong_hit_rate([False] * 6, groups=[1, 2] * 3) == (0, None, None)
    assert bootstrap_wrong_hit_rate([False, True], groups=["a", "a"]) == (.5, None, None)
    assert bootstrap_wrong_hit_rate([False, True, False], groups=["a", "b", "a"]) == (1/3, 0, 1)
    with pytest.raises(ValueError):
        bootstrap_wrong_hit_rate([0, 2])


def test_report_detects_families_and_rejects_truthy_strings(capsys):
    rows = [dict(system_cost_usd=1, baseline_cost_usd=0, is_wrong=False,
                 family=i % 2, group_id=i) for i in range(6)]
    report(rows)
    output = capsys.readouterr().out
    assert "2 groups by family" in output and "undefined" in output and "CI unavailable" in output
    for row in rows:
        del row["family"], row["group_id"]
    report(rows)
    assert "exact binomial" in capsys.readouterr().out
    rows[0]["is_wrong"] = "false"
    with pytest.raises(ValueError, match="boolean"):
        report(rows)


def pair(label):
    return {"query_a": "Is Q uppercase?", "query_b": "Is q uppercase?",
            "category": "case_change", "label": label}


@pytest.fixture
def requests_made(monkeypatch, request):
    requests = []
    probe = getattr(request, "param", "verified_hit")

    def respond(request):
        requests.append(json.loads(request.content)["messages"])
        outcome = "miss" if len(requests) % 2 else probe
        return httpx.Response(200, json={"x_routecache": {"cache": outcome, "verifier": None}})

    client = httpx.Client(base_url="http://test", transport=httpx.MockTransport(respond))
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: client)
    return requests


@pytest.mark.parametrize("requests_made,expected", [
    ("verified_hit", [False, False, True]), ("hit", [False, False, True]), ("miss", [True, True, False]),
], indirect=["requests_made"])
def test_stress_runner_grades_both_negative_labels_and_isolates_pairs(tmp_path, requests_made, expected):
    source, result = tmp_path / "pairs.json", tmp_path / "out.json"
    equivalent = {**pair("equivalent"), "query_b": "Is the letter Q uppercase?"}
    write_json(source, [pair("different"), pair("non_equivalent"), equivalent])
    stats = run_adversarial_evaluation(source, output_path=result)
    assert stats == analyze_by_category(result) == {
        "case_change": {"total": 3, "correct": sum(expected), "wrong": 3 - sum(expected)}}
    assert [r["correct"] for r in read_records(result)] == expected
    assert len(requests_made) == 6
    assert requests_made[0][0] == requests_made[1][0] != requests_made[2][0]


def test_stress_runner_refuses_invalid_labels_and_existing_results_before_requests(tmp_path, requests_made):
    source, result = tmp_path / "pairs.json", tmp_path / "out.json"
    write_json(source, [pair("different"), pair("typo")])
    with pytest.raises(ValueError, match="label"):
        run_adversarial_evaluation(source, output_path=result)
    assert not result.exists()
    result.write_bytes(b"previous evidence")
    with pytest.raises(FileExistsError):
        run_adversarial_evaluation(source, output_path=result)
    assert result.read_bytes() == b"previous evidence" and not requests_made


def test_offline_report_rejects_previously_misgraded_rows(tmp_path):
    result = tmp_path / "out.json"
    write_json(result, [{**pair("different"), "correct": True, "served_from_cache": True}])
    with pytest.raises(ValueError, match="conflicts"):
        analyze_by_category(result)
