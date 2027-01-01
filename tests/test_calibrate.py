import json
import math
import random
from pathlib import Path

import pytest

from app.tuning.calibrate import PairFeatures as PF, build_features, evaluate, grid_search, guard_report, separation, serves

SEED = Path(__file__).resolve().parents[1] / "data" / "calibration_seed_pairs.json"


def pf(sim, label, conflict=None, score=None, cat=""):
    return PF("a", "b", label, sim, conflict, score, cat)


def test_serves_rule_matches_the_live_zones():
    assert not serves(pf(0.95, 0), 0.82, 0.93, 0.85)                   # nonidentical SERVE candidate needs verification
    assert serves(PF("a", "a", 1, .95, None, None), .82, .93, .85)    # exact repeat fast path
    assert not serves(pf(0.95, 0, conflict="negation_mismatch"), 0.82, 0.93, 0.85)   # guard beats similarity
    assert not serves(pf(0.88, 1), 0.82, 0.93, 0.85)                   # VERIFY zone, verifier not run
    assert serves(pf(0.88, 1, score=0.9), 0.82, 0.93, 0.85)
    assert not serves(pf(0.88, 1, score=0.84), 0.82, 0.93, 0.85)
    assert not serves(pf(0.81, 1, score=0.99), 0.82, 0.93, 0.85)       # MISS zone
    assert serves(pf(0.93, 1, score=.85), 0.82, 0.93, 0.85)            # inclusive verifier threshold
    assert not serves(pf(1.0, 0, score=.84), .82, 1., .85)            # similarity 1 is not text identity


def test_evaluate_counts():
    pairs = [pf(0.97, 1, score=.9), pf(0.96, 0, score=.9), pf(0.90, 1, score=0.9), pf(0.90, 0, score=0.4), pf(0.5, 1)]
    r = evaluate(pairs, 0.82, 0.93, 0.85)
    assert (r["served"], r["right"], r["wrong"], r["positives"]) == (3, 2, 1, 3)
    assert r["hit_rate"] == pytest.approx(2 / 3) and r["wrong_rate"] == pytest.approx(1 / 3)
    assert 1 / 3 < r["wrong_rate_upper"] <= 1
    empty = evaluate([pf(0.5, 1)], 0.82, 0.93, 0.85)
    assert empty["served"] == 0 and empty["wrong_rate"] is None and empty["wrong_rate_upper"] is None


def _synthetic(n=600, seed=3):
    rng = random.Random(seed)
    pairs = []
    for _ in range(n):
        eq = rng.random() < 0.5
        sim = min(max(rng.gauss(0.93 if eq else 0.84, 0.04), 0.0), 1.0)
        score = min(max(rng.gauss(0.9 if eq else 0.35, 0.12), 0.0), 1.0)
        pairs.append(pf(sim, int(eq), score=score))
    return pairs


def test_grid_search_finds_certified_settings_and_respects_the_ceiling():
    pairs = _synthetic()
    lows, highs, passes = [0.80, 0.84, 0.88], [0.88, 0.92, 0.96], [0.5, 0.7, 0.9]
    res = grid_search(pairs, ceiling=0.05, t_low_grid=lows, t_high_grid=highs, pass_grid=passes)
    best = res["best_certified"]
    assert best is not None and best["wrong_rate_upper"] <= 0.05 and best["served"] >= 20
    # independent brute force over the same grid: nothing certified beats the winner's hit rate
    certified = [evaluate(pairs, lo, hi, pt) for hi in highs for lo in lows for pt in passes if hi - lo >= 0.02]
    certified = [r for r in certified if r["served"] >= 20 and r["wrong_rate_upper"] <= 0.05]
    assert res["certified_count"] == len(certified)
    assert best["hit_rate"] == pytest.approx(max(r["hit_rate"] for r in certified))
    # a stricter ceiling can only cost hit rate
    strict = grid_search(pairs, ceiling=0.01, t_low_grid=lows, t_high_grid=highs, pass_grid=passes)["best_certified"]
    assert strict is None or strict["hit_rate"] <= best["hit_rate"] + 1e-9


def test_grid_search_refuses_to_certify_on_tiny_data():
    pairs = [pf(0.97, 1, score=.99), pf(0.96, 1, score=.99), pf(0.95, 1, score=.99)]
    res = grid_search(pairs, ceiling=0.02, min_served=20)
    assert res["best_certified"] is None and res["best_with_zero_wrong"] is not None


def test_a_blind_verifier_cannot_be_certified():
    """If the verifier gives the same score to right and wrong pairs, no setting that uses it is safe: the search must not invent one."""
    pairs = [pf(0.88, i % 2, score=0.9) for i in range(200)]
    res = grid_search(pairs, ceiling=0.02)
    assert res["best_certified"] is None


def test_build_features_uses_the_guard_and_skips_the_verifier_on_conflicts():
    vecs = {"x is y?": (1.0, 0.0), "x is not y?": (0.6, 0.8), "is x y": (1.0, 0.0)}
    calls = []
    feats = build_features(
        [{"query_a": "x is y?", "query_b": "x is not y?", "label": "different", "category": "negation"},
         {"query_a": "x is y?", "query_b": "is x y", "label": "equivalent"}],
        embed=lambda t: vecs[t], verify_score=lambda a, b: calls.append((a, b)) or 0.9)
    assert feats[0].sim == pytest.approx(0.6) and feats[0].conflict == "negation_mismatch" and feats[0].verifier_score is None
    assert feats[1].sim == pytest.approx(1.0) and feats[1].conflict is None and feats[1].verifier_score == 0.9
    assert calls == [("x is y?", "is x y")]


def test_guard_report_and_separation():
    pairs = [pf(0.95, 0, conflict="negation_mismatch", cat="negation"), pf(0.95, 0, cat="role_swap"), pf(0.97, 1), pf(0.9, 1, conflict="number_mismatch")]
    g = guard_report(pairs)
    assert g["different_blocked"] == 1 and g["different_total"] == 2 and g["equivalent_wrongly_blocked"] == 1 and g["equivalent_total"] == 2
    assert g["by_category"]["role_swap"] == {"n": 1, "blocked": 0}
    s = separation(pairs)
    assert s["equivalent"]["n"] == 2 and s["different"]["median"] == pytest.approx(0.95)


@pytest.mark.skipif(not SEED.exists(), reason="seed pairs not generated")
def test_seed_pairs_regression():
    """Regression test for the guard on the starter set (written alongside the guard, so a regression test, not an accuracy estimate)."""
    pairs = json.loads(SEED.read_text(encoding="utf-8"))
    feats = build_features(pairs, embed=lambda t: (1.0,))             # similarity is irrelevant to the guard
    g = guard_report(feats)
    assert g["equivalent_wrongly_blocked"] == 0                        # no good paraphrase is blocked
    for cat in ("negation", "number", "temporal", "entity", "antonym"):
        assert g["by_category"][cat]["blocked"] == g["by_category"][cat]["n"], cat
    assert g["by_category"]["role_swap"]["blocked"] >= 1               # unit, same-family and name-order rules catch some; the rest is left to the verifier


def test_report_end_to_end_with_fake_models():
    from app.tuning.calibrate import calibration_report, format_report, verifier_auroc
    pairs = json.loads(SEED.read_text(encoding="utf-8"))
    # fake model: equivalent pairs are close, different ones less so, plus overlap; fake verifier agrees most of the time
    rng = random.Random(1)
    sims = {}
    def embed(t):
        return (1.0, 0.0)
    feats_by_pair = {}
    def verify(a, b):
        eq = any(p["query_a"] == a and p["query_b"] == b and p["label"] == "equivalent" for p in pairs)
        return rng.uniform(0.8, 1.0) if eq else rng.uniform(0.2, 0.9)
    rep = calibration_report(pairs, embed, verify, ceiling=0.05, min_served=5)
    text = format_report(rep)
    assert rep["n_pairs"] == len(pairs) and "Parity guard" in text and "Verifier AUROC" in text and "Thresholds + verifier" in text
    assert rep["guard"]["equivalent_wrongly_blocked"] == 0
    assert 0.5 < rep["verifier_auroc"] <= 1.0
    # without a verifier the report still works and says so
    rep2 = calibration_report(pairs, embed, None, ceiling=0.05)
    assert rep2["with_verifier"] is None and rep2["verifier_auroc"] is None and "Thresholds + verifier" not in format_report(rep2)


def test_verifier_auroc_values():
    from app.tuning.calibrate import verifier_auroc
    assert verifier_auroc([pf(0, 1, score=0.9), pf(0, 0, score=0.1)]) == 1.0
    assert verifier_auroc([pf(0, 1, score=0.1), pf(0, 0, score=0.9)]) == 0.0
    assert verifier_auroc([pf(0, 1, score=0.5), pf(0, 0, score=0.5)]) == 0.5
    assert verifier_auroc([pf(0, 1, score=0.5)]) is None


def test_verifier_operating_point_picks_the_most_reuse_that_is_still_safe():
    from app.tuning.calibrate import verifier_operating_point
    pairs = [pf(0.9, 1, score=0.95 - i * 0.001) for i in range(60)] + [pf(0.9, 0, score=0.40 + i * 0.001) for i in range(60)]
    op = verifier_operating_point(pairs, ceiling=0.05, min_served=20)
    assert op["wrong"] == 0 and op["hit_rate"] == 1.0 and op["pass_threshold"] <= 0.95 - 59 * 0.001 + 1e-9
    # it is the LOWEST certified threshold: going lower would let wrong pairs in
    assert op["pass_threshold"] > 0.46
    assert verifier_operating_point([pf(0.9, i % 2, score=0.9) for i in range(100)], ceiling=0.02) is None      # blind verifier
    assert verifier_operating_point([pf(0.9, 1, score=0.9) for _ in range(5)], ceiling=0.05, min_served=20) is None   # too little data
    guarded = [pf(0.9, 0, conflict="negation_mismatch", score=None)] * 50
    assert verifier_operating_point(guarded, 0.05) is None                                                    # guarded pairs never reach the verifier


def test_suggestion_only_names_values_it_could_certify():
    from app.tuning.calibrate import format_suggestion, suggest_config
    nothing = suggest_config({"similarity_only": {"best_certified": None}, "with_verifier": None})
    assert nothing["cache"] == {} and nothing["verifier"] == {} and "Nothing could be certified" in format_suggestion(nothing)
    sim = suggest_config({"similarity_only": {"best_certified": {"t_low": 0.8, "t_high": 0.95}}, "with_verifier": None})
    assert sim["cache"] == {} and sim["verifier"] == {} and "not the deployed policy" in format_suggestion(sim)
    full = suggest_config({"similarity_only": {"best_certified": None},
                           "with_verifier": {"best_certified": {"t_low": 0.8, "t_high": 0.95, "pass_threshold": 0.7}}})
    text = format_suggestion(full)
    assert "t_high: 0.95" in text and "pass_threshold: 0.7" in text


def test_report_contains_a_suggestion_and_prints_it():
    from app.tuning.calibrate import calibration_report, format_report
    pairs = json.loads(SEED.read_text(encoding="utf-8"))
    rep = calibration_report(pairs, lambda t: (1.0,), lambda a, b: 0.5, ceiling=0.05, min_served=5)
    assert "suggestion" in rep and "Suggested config.yaml values" in format_report(rep) and "Verifier alone" in format_report(rep)


def test_operating_point_stops_at_the_first_unsafe_threshold():
    from app.tuning.calibrate import verifier_operating_point
    # 80 good pairs at 0.9, then a wrong pair at 0.8 breaks the bound, then 400 good pairs at 0.1 would "re-certify" it by dilution
    pairs = [pf(0.9, 1, score=0.9) for _ in range(80)] + [pf(0.9, 0, score=0.8) for _ in range(10)] + [pf(0.9, 1, score=0.1) for _ in range(400)]
    op = verifier_operating_point(pairs, ceiling=0.05, min_served=20)
    assert op["pass_threshold"] == 0.9 and op["wrong"] == 0


def test_default_grids_reach_the_strict_end_for_a_saturated_verifier():
    # verifier scores of 0.9995 for good pairs and 0.99995 for a few bad ones: only a pass threshold above 0.99 can separate them
    pairs = [PF("a", "b", 1, 0.9, None, 0.9995) for _ in range(300)] + [PF("c", "d", 0, 0.9, None, 0.99995) for _ in range(3)] \
        + [PF("e", "f", 0, 0.9, None, 0.5) for _ in range(300)]
    res = grid_search(pairs, ceiling=0.05)
    assert res["best_certified"] is not None
    assert res["best_certified"]["pass_threshold"] >= 0.995


def test_build_features_without_guard_scores_every_pair():
    pairs = [{"query_a": "Is Paris not the capital of France?", "query_b": "Is Paris the capital of France?", "label": "different"}]
    emb = lambda t: [1.0, 0.0]
    with_guard = build_features(pairs, emb, lambda a, b: 0.9)[0]
    without = build_features(pairs, emb, lambda a, b: 0.9, use_guard=False)[0]
    assert with_guard.conflict and with_guard.verifier_score is None
    assert without.conflict is None and without.verifier_score == 0.9


def test_no_guard_check_detects_pairs_without_saved_scores():
    from app.tuning.calibrate import unscored_guard_pairs
    pairs = [{"query_a": "Is Paris not the capital of France?", "query_b": "Is Paris the capital of France?", "label": "different"},
             {"query_a": "What is the capital of France?", "query_b": "Which city is France's capital?", "label": "equivalent"}]
    assert unscored_guard_pairs(pairs, lambda a, b: None) == 1        # only the guard-stopped pair counts
    assert unscored_guard_pairs(pairs, lambda a, b: 0.9) == 0
