"""Regression checks for the published, offline evaluation."""
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
try:
    import view
    from collect import read
    from report import api, auc, build, candidates, routing, sampled_ratio
    from demo import questions
finally:
    sys.path.pop(0)

SOURCE = HERE / "evidence"
CFG = {**read(HERE / "config.json"), "bootstrap_draws": 50}


def test_undefined_rates_and_ties():
    zeros = np.zeros(3)
    assert sampled_ratio(zeros, zeros, np.array([[0, 1, 2]])) is None
    assert auc(np.array([True, False, True]), zeros) == .5


def test_router_denominators_and_endpoints():
    rows = read(SOURCE / "router.json")
    result = routing(rows, CFG)
    assert (result["n"], result["matched"], result["resolved"]) == (1000, 997, 941)
    assert set(r["fold"] for r in rows["rows"]) == set(range(CFG["folds"]))
    assert result["curve"][0]["cost"] == result["models"]["always_large"]["cost"]
    assert result["curve"][-1]["cost"] == result["models"]["always_small"]["cost"]
    assert result["models"]["embedding"]["large"] == 799
    for point in result["retention"].values():
        assert point["pareto"]


def test_guard_and_verification_effects():
    result = candidates(read(SOURCE / "paws.json"), CFG)
    full = result["models"]["full"]
    assert (result["n"], full["hits"], full["wrong"]) == (512, 144, 39)
    assert full["wrong_hit"] == 39 / 144
    assert full["wrong_request"] == 39 / 512
    assert full["recall"] == 105 / 230
    for mode in ("no_guard", "no_verifier", "fixed"):
        assert result["models"][mode]["hits"] >= full["hits"]
    for curve in result["curves"].values():
        assert all(a["hits"] >= b["hits"] for a, b in zip(curve, curve[1:]))


def test_api_matched_requests():
    fixture = read(SOURCE / "demo.json")
    result = api(fixture, CFG)
    assert result["full"]["incorrect"] == 0
    assert result["always_small"]["wrong_hit"] is None
    assert result["unverified"]["wrong_hit"] > 0
    assert result["exact"]["hits"] == CFG["demo_groups"]
    missed = [r["group"] for r in fixture["rows"]
              if r["arm"] == "exact_top1" and r["kind"] == "repeat" and not r["hit"]]
    assert missed == list(range(1, 24, 4))
    assert len(questions(CFG)) == result["full"]["n"]
    fixture["rows"][1]["kind"] = "seed"
    with pytest.raises(ValueError, match="Unmatched"):
        api(fixture, CFG)


def test_no_raw_prompts_in_frozen_rows():
    for name in ("router", "paws", "demo"):
        rows = read(SOURCE / (name + ".json"))["rows"]
        for r in rows:
            assert not ({"query", "answer", "text", "messages", "key", "candidate_query"} & r.keys())
            assert all(len(v) < 80 for v in r.values() if isinstance(v, str))


def test_render_and_refuse_overwrite(tmp_path):
    assert callable(view.render)
    build(CFG, SOURCE, tmp_path)
    page = (tmp_path / "report.html").read_text(encoding="utf8")
    assert "__SUMMARY__" not in page and "https://" not in page
    assert '"api":' in page
    with pytest.raises(FileExistsError):
        build(CFG, SOURCE, tmp_path)
