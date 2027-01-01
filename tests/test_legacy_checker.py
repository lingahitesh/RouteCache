"""Deployed calibration uses real policies with deterministic model substitutes."""
import json
from types import SimpleNamespace

import pytest

from app.decision.expected_cost import ExpectedCostPolicy
from app.decision.fixed_rule import FixedRulePolicy
from app.errors import RouterUnavailableError, VerifierUnavailableError
from app.tuning.calibrate import PairFeatures, check_deployed, serves
from app.verifier.base import VerifierResult
from scripts.check_config_on_pairs import check_pairs, load_pairs


def settings(cls=ExpectedCostPolicy, risk="fixed"):
    return SimpleNamespace(
        cache=SimpleNamespace(t_low=.82, t_high=.99),
        verifier=SimpleNamespace(pass_threshold=.9),
        risk=SimpleNamespace(policy=risk, adaptive_slope=.05, features=["numbers"]),
        decision=SimpleNamespace(policy="expected_cost" if cls is ExpectedCostPolicy else "fixed_rule",
                                 wrong_hit_ceiling=.02),
    )


def make_policy(cls=ExpectedCostPolicy, verdict="SAFE", router_score=.1):
    policy = object.__new__(cls)
    calls = []
    policy.router = SimpleNamespace(predict=lambda _: router_score)
    policy.router_threshold, policy.hard_query_threshold = .25, .7
    policy.penalty_lambda, policy.C_verify, policy.C_small, policy.C_large = .5, 0., .001, .002
    def check(**kwargs):
        calls.append(kwargs)
        # Deliberately high even for UNSAFE: the checker must use the verdict.
        return VerifierResult(verdict, .99999, {}, 1.)
    policy.verifier = SimpleNamespace(check=check, close=lambda: None)
    return policy, calls


def pair(a="What is a UUID?", b="Define UUID", label="equivalent", tier="large"):
    return {"query_a": a, "query_b": b, "label": label, "source_model": tier}


@pytest.mark.parametrize("cls", [ExpectedCostPolicy, FixedRulePolicy])
@pytest.mark.parametrize("verdict", ["SAFE", "UNSAFE"])
def test_similarity_one_uses_policy_verdict_not_raw_score(cls, verdict):
    policy, calls = make_policy(cls, verdict)
    report = check_pairs([pair(label="different")], lambda _: [1., 0.], policy, settings(cls))
    assert report["served"] == report["wrong"] == int(verdict == "SAFE")
    assert len(report["wrong_pairs"]) == report["wrong"]
    assert len(calls) == 1
    assert report["rows"][0]["zone"] == "SERVE"


@pytest.mark.parametrize("cls", [ExpectedCostPolicy, FixedRulePolicy])
def test_live_normalization_preserves_exact_repeat_fast_path(cls):
    policy, calls = make_policy(cls, "UNSAFE")
    report = check_pairs([pair("What  is a UUID?", "What is a UUID?")],
                         lambda _: [1.], policy, settings(cls))
    assert report["served"] == 1 and not calls


@pytest.mark.parametrize("a,b", [
    ("Is Q uppercase?", "Is q uppercase?"),
    ("Is q uppercase?", "Is Q uppercase?"),
    ('What does len("a  b") return?', 'What does len("a b") return?'),
])
def test_guard_blocks_before_always_safe_verifier(a, b):
    policy, calls = make_policy()
    report = check_pairs([pair(a, b, "different")], lambda _: [1.], policy, settings())
    assert report["served"] == 0 and report["guard_blocked_different"] == 1
    assert not calls


def test_adaptive_threshold_rejects_candidate_above_base_low():
    policy, calls = make_policy()
    p = pair("Explain version 2", "Describe version 2")
    def embed(q):
        return [1., 0.] if q == p["query_a"] else [.825, (1 - .825**2)**.5]
    fixed = check_pairs([p], embed, policy, settings())
    adaptive = check_pairs([p], embed, policy, settings(risk="adaptive"))
    assert fixed["served"] == 1 and adaptive["served"] == 0
    assert adaptive["rows"][0]["thresholds"]["t_low"] > .825
    assert adaptive["rows"][0]["zone"] == "MISS" and len(calls) == 1


@pytest.mark.parametrize("tier,score,served", [
    ("small", .8, 0), ("small", .1, 1), ("large", .8, 1),
])
@pytest.mark.parametrize("component", [1., 0.99999994])
def test_exact_repeat_respects_small_tier_hard_query_rule(tier, score, served, component):
    policy, calls = make_policy(verdict="UNSAFE", router_score=score)
    cfg = settings()
    cfg.cache.t_high = 1.
    report = check_pairs([pair("Define UUID", "Define UUID", tier=tier)],
                         lambda _: [component], policy, cfg)
    assert report["rows"][0]["zone"] == "SERVE"
    assert report["served"] == served
    assert len(calls) == 1 - served
    assert report["rows"][0]["provenance_override"] == (tier == "small" and score >= .7)


def test_fixed_rule_allows_only_identical_repeat_at_rounded_unit_similarity():
    policy, calls = make_policy(FixedRulePolicy, verdict="UNSAFE")
    cfg = settings(FixedRulePolicy)
    cfg.cache.t_high = 1.
    pairs = [pair("Define UUID", "Define UUID"), pair("Define UUID", "What is a UUID?")]
    report = check_pairs(pairs, lambda _: [.99999994], policy, cfg)
    assert [row["zone"] for row in report["rows"]] == ["SERVE", "VERIFY"]
    assert report["served"] == len(calls) == 1


def test_router_failure_uses_live_verifier_fallback():
    policy, calls = make_policy()
    def down(_):
        raise RouterUnavailableError("offline test")
    policy.router.predict = down
    report = check_pairs([pair()], lambda _: [1.], policy, settings())
    assert report["served"] == 1 and len(calls) == 1
    assert report["rows"][0]["router_score"] is None


def test_verifier_failure_aborts_instead_of_producing_passing_report():
    policy, _ = make_policy()
    def down(**kwargs):
        raise VerifierUnavailableError("offline test")
    policy.verifier.check = down
    with pytest.raises(VerifierUnavailableError):
        check_pairs([pair()], lambda _: [1.], policy, settings())


def test_load_keeps_case_direction_literal_spacing_and_provenance(tmp_path):
    rows = [
        pair("Is Q uppercase?", "Is q uppercase?", "different"),
        pair("Is q uppercase?", "Is Q uppercase?", "different"),
        pair("Is Q uppercase?", "Is Q uppercase?"),
        pair("Is  Q uppercase?", "Is Q uppercase?"),  # one true duplicate
        pair('len("a  b")', 'len("a b")', "different"),
        pair('len("a b")', 'len("a b")'),
        pair("Is Q uppercase?", "Is Q uppercase?", tier="small"),
    ]
    path = tmp_path / "pairs.json"
    path.write_text(json.dumps(rows))
    loaded = load_pairs([path, path])
    assert len(loaded) == 6
    assert loaded[0]["query_a"] != loaded[1]["query_a"]
    assert loaded[3]["query_a"] == 'len("a  b")'


def test_load_rejects_conflicting_labels(tmp_path):
    path = tmp_path / "pairs.json"
    path.write_text(json.dumps([pair(), pair(label="different")]))
    with pytest.raises(ValueError, match="conflicting labels"):
        load_pairs([path])


def test_similarity_only_baseline_is_explicit():
    p = PairFeatures("new", "cached", 0, 1., None, None)
    assert not serves(p, .82, 1., .9)
    assert serves(p, .82, 1., .9, similarity_only=True)


@pytest.mark.parametrize("decisions", [[], [True, False], [1]])
def test_policy_decision_count_and_type_are_validated(decisions):
    with pytest.raises(ValueError, match="one boolean"):
        check_deployed([PairFeatures("a", "b", 1, 1., None, None)], .82, 1., .9,
                       served_decisions=decisions)


def test_cli_closes_verifier_on_failure(tmp_path, monkeypatch):
    import app.decision
    import app.embeddings.embedder
    from scripts import check_config_on_pairs as cli
    policy, _ = make_policy()
    closed = []
    policy.verifier.close = lambda: closed.append(True)
    monkeypatch.setattr(app.decision, "create_decision_policy", lambda: policy)
    monkeypatch.setattr(app.embeddings.embedder, "Embedder", lambda: SimpleNamespace(embed=lambda _: [1.]))
    def fail(*args, **kwargs):
        raise VerifierUnavailableError("offline test")
    monkeypatch.setattr(cli, "check_pairs", fail)
    path = tmp_path / "pairs.json"
    path.write_text(json.dumps([pair()]))
    monkeypatch.setattr("sys.argv", ["check_config_on_pairs.py", str(path)])
    with pytest.raises(VerifierUnavailableError):
        cli.main()
    assert closed == [True]
