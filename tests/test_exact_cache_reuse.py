"""Similarity 1.0 is not text identity; both deployed policies must verify."""

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from app.cache.models import CacheCandidate, Provenance
from app.decision.base import Action
from app.decision.expected_cost import ExpectedCostPolicy
from app.decision.fixed_rule import FixedRulePolicy
from app.errors import VerifierUnavailableError
from app.metrics.recorder import MetricsRecorder
from app.risk.parity import candidate_conflict
from app.risk.risk import RiskFeatures
from app.router.features import RouterFeatures
from app.verifier.base import VerifierResult
from app.verifier.cross_encoder import CrossEncoderVerifier


def make_policy(cls, verdict):
    calls = []
    policy = object.__new__(cls)
    policy.router = SimpleNamespace(predict=lambda features: 0.1)
    policy.router_threshold, policy.hard_query_threshold = 0.4, 0.7
    policy.penalty_lambda, policy.C_verify, policy.C_small, policy.C_large = .5, 0., .001, .002

    def check(**kwargs):
        calls.append(kwargs)
        return VerifierResult(verdict, .99999 if verdict == "SAFE" else .1, {}, 1.0)

    policy.verifier = SimpleNamespace(check=check)
    return policy, calls


def decide(policy, query, cached, tier, sim):
    features = RouterFeatures(query, len(query), 8, False, False, 0., 0, 0)
    candidate = CacheCandidate(1, cached, "cached answer", sim,
                               Provenance(tier, tier, False, datetime.now(timezone.utc)))
    return policy.decide(candidate, RiskFeatures(), features, "SERVE", 0., .82, .99)


@pytest.mark.parametrize("cls", [ExpectedCostPolicy, FixedRulePolicy])
@pytest.mark.parametrize("tier", ["small", "large"])
@pytest.mark.parametrize("sim", [.99, 1., 1.0000001])
@pytest.mark.parametrize("verdict", ["SAFE", "UNSAFE"])
def test_nonidentical_serve_candidates_always_require_verifier(cls, tier, sim, verdict):
    policy, calls = make_policy(cls, verdict)
    trace = decide(policy, "Is Q uppercase?", "Is q uppercase?", tier, sim)
    assert len(calls) == 1
    assert trace.verifier_result.verdict == verdict
    assert trace.zone == "SERVE"  # preserve similarity-zone observability
    assert trace.action == (Action.SERVE if verdict == "SAFE" else Action.SMALL)


@pytest.mark.parametrize("cls", [ExpectedCostPolicy, FixedRulePolicy])
@pytest.mark.parametrize("tier", ["small", "large"])
def test_exact_repeats_keep_direct_fast_path(cls, tier):
    policy, calls = make_policy(cls, "UNSAFE")
    trace = decide(policy, 'len("a  b")', 'len("a  b")', tier, 1.)
    assert trace.action == Action.SERVE and calls == []


@pytest.mark.parametrize("cls", [ExpectedCostPolicy, FixedRulePolicy])
def test_whitespace_changes_are_not_exact_matches(cls):
    policy, calls = make_policy(cls, "UNSAFE")
    assert decide(policy, 'len("a  b")', 'len("a b")', "large", 1.).action == Action.SMALL
    assert len(calls) == 1


@pytest.mark.parametrize("cls", [ExpectedCostPolicy, FixedRulePolicy])
def test_unavailable_verifier_cannot_turn_nonidentical_candidate_into_direct_hit(cls):
    policy, _ = make_policy(cls, "SAFE")

    def unavailable(**kwargs):
        raise VerifierUnavailableError("test timeout")

    policy.verifier.check = unavailable
    with pytest.raises(VerifierUnavailableError):
        decide(policy, "What is a UUID?", "Define UUID", "large", 1.)


def test_attribute_mismatch_precedes_model_inference():
    from app.verifier.nli import NLIVerifier

    for cls in (CrossEncoderVerifier, NLIVerifier):
        verifier = object.__new__(cls)
        verifier._predict_with_timeout = lambda *args: pytest.fail("Unexpected model call")
        result = verifier.check("What country is Africa's tallest mountain in?",
                                "What is the tallest mountain in Africa called?")
        assert result.verdict == "UNSAFE" and result.score is None
        assert result.detail["mismatch_type"] == "attribute_mismatch"


@pytest.mark.parametrize("letter", ["A", "Q", "Z"])
def test_character_case_guard_blocks_in_both_directions_before_model(letter):
    first, second = f"Is {letter} an uppercase letter?", f"Is {letter.lower()} an uppercase letter?"
    verifier = object.__new__(CrossEncoderVerifier)
    verifier._predict_with_timeout = lambda *args: pytest.fail("Guard must reject before model inference")
    for a, b in ((first, second), (second, first)):
        assert candidate_conflict(a, b) == "case_mismatch"
        assert verifier.check(a, b).verdict == "UNSAFE"


@pytest.mark.parametrize("first,second", [
    ('What does "a".islower() return?', 'What does "A".islower() return?'),
    ("Read the value of `myValue`", "Read the value of `myvalue`"),
    ("What happens?\n```python\nprint(Value)\n```", "What happens?\n```python\nprint(value)\n```"),
])
def test_literal_and_code_case_changes_are_guarded(first, second):
    assert candidate_conflict(first, second) == "case_mismatch"


@pytest.mark.parametrize("first,second", [
    ("What is a UUID?", "what is a uuid?"),
    ("Is Q an uppercase letter?", "is Q an uppercase letter?"),
    ("What does 'a' mean?", "what does 'a' mean?"),
])
def test_sentence_capitalization_is_not_a_case_conflict(first, second):
    assert candidate_conflict(first, second) is None


@pytest.mark.parametrize("first,second", [
    ("What does 'spill the beans' mean as an idiom?", "'Spill the beans' idiom ka kya matlab hai?"),
    ("Explain the expression 'spill the beans' when someone reveals information.",
     "'Spill the beans' idiom ka kya matlab hai?"),
    ("What does 'under the weather' mean when someone describes how they feel?",
     "'Under the weather' feel karne ka kya matlab hai?"),
    ("What does 'hit the books' mean as an idiom?", "'Hit the books' idiom ka kya matlab hai?"),
])
def test_phrase_meaning_ignores_capitalization_inside_idioms(first, second):
    assert candidate_conflict(first, second) is None


def test_meaning_word_does_not_exempt_a_literal_code_operation():
    assert candidate_conflict('What does print("Hello World") mean?',
                              'What does print("hello world") mean?') == "case_mismatch"


def test_metrics_count_verification_in_serve_zone_without_inflating_direct_hits():
    recorder = MetricsRecorder()
    recorder.record_request("serve", "SERVE", 0., 0., "SAFE", 10.)
    recorder.record_request("small", "SERVE", .01, .02, "UNSAFE", 20.)
    snapshot = recorder.snapshot()
    assert snapshot["cache_hits"] == 0 and snapshot["cache_verified_hits"] == 1
    assert snapshot["verifier_passes"] == snapshot["verifier_rejects"] == 1
    assert snapshot["verifier_pass_rate"] == .5
