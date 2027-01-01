"""Focused regression coverage for the H1-H6 repair set."""

from datetime import datetime, timezone

from app.adapters.adapters import ProviderResponse, ResponseDiskCache
from app.cache.models import CacheCandidate, Provenance
from app.decision.base import Action
from app.decision.expected_cost import ExpectedCostPolicy
from app.risk.risk import RiskFeatures
from app.router.features import RouterFeatures
from app.router.labels import parse_verdict, resolve_label
from app.tuning.store import TuningStore
from app.verifier.base import VerifierResult
from app.verifier.cross_encoder import CrossEncoderVerifier
from eval.workload_generator import WorkloadConfig, generate_workload


class FakeRouter:
    def __init__(self, score: float):
        self.score = score
        self.calls = 0

    def predict(self, _features):
        self.calls += 1
        return self.score


class FakeVerifier:
    def __init__(self, verdict: str):
        self.verdict = verdict
        self.calls = 0

    def check(self, **_kwargs):
        self.calls += 1
        return VerifierResult(self.verdict, 0.9, {"source": "model"})


def candidate(tier="large"):
    return CacheCandidate(
        entry_id=1,
        query="cached question",
        answer="cached answer",
        similarity=0.9,
        provenance=Provenance(tier, tier, False, datetime.now(timezone.utc)),
    )


def policy(router_score, verifier_verdict):
    instance = object.__new__(ExpectedCostPolicy)
    instance.router = FakeRouter(router_score)
    instance.verifier = FakeVerifier(verifier_verdict)
    instance.router_threshold = 0.4
    instance.hard_query_threshold = 0.7
    instance.penalty_lambda = 0.5
    instance.C_verify = 0.0
    instance.C_small = 0.0001
    instance.C_large = 0.0002
    return instance


def features():
    return RouterFeatures("new question", 12, 3, False, False, 0.0, 0, 0)


def test_router_labels_require_order_invariant_agreement():
    assert parse_verdict("**B**") == "B"
    assert parse_verdict("The answer is A.") == "A"
    assert parse_verdict("A or B") is None
    assert resolve_label("A", "B") == 0
    assert resolve_label("B", "A") == 1
    assert resolve_label("A", "A") == 0       # verdict follows position: the judge cannot separate the answers, so small is enough


def test_verify_zone_always_verifies_before_serving():
    p = policy(router_score=0.1, verifier_verdict="SAFE")
    trace = p.decide(candidate(), RiskFeatures(), features(), "VERIFY", 0.0, 0.82, 0.93)
    assert trace.action == Action.SERVE
    assert p.verifier.calls == 1


def test_hard_small_provenance_serve_zone_is_verified():
    p = policy(router_score=0.9, verifier_verdict="UNSAFE")
    trace = p.decide(candidate("small"), RiskFeatures(), features(), "SERVE", 0.0, 0.82, 0.93)
    assert trace.action == Action.LARGE
    assert trace.provenance_override is True
    assert p.verifier.calls == 1


def test_replay_preserves_recorded_cost(monkeypatch, tmp_path):
    cache = ResponseDiskCache(tmp_path)
    response = ProviderResponse("answer", 10, 5, 0.12, 4.0, "model")
    cache.put("model", [{"role": "user", "content": "q"}], 0.0, response)
    monkeypatch.setenv("ROUTECACHE_REPLAY", "1")
    replay = cache.get("model", [{"role": "user", "content": "q"}], 0.0)
    assert replay.replayed is True
    assert replay.cost_usd == 0.12


def test_workload_derived_requests_have_prior_originals():
    workload = generate_workload(["What is Python?"], WorkloadConfig(total_requests=10, seed=1))
    for index, item in enumerate(workload):
        if item["type"] in {"repeat", "paraphrase"}:
            assert item["parent_request_id"] is not None
            assert item["parent_request_id"] < index
        if item["type"] == "paraphrase":
            assert item["query"] != "What is Python?"


def test_deterministic_verifier_rejects_only_high_confidence_changes():
    verifier = object.__new__(CrossEncoderVerifier)
    assert verifier._deterministic_mismatch("Tokyo in 2021", "Tokyo in 2020")
    assert verifier._deterministic_mismatch("I do not agree", "I agree")
    assert verifier._deterministic_mismatch("calculate two values", "compute two values") is None


def test_tuning_stores_are_isolated_and_accept_offline_labels(tmp_path):
    first = TuningStore(str(tmp_path / "first.db"))
    second = TuningStore(str(tmp_path / "second.db"))
    first.add_observation(0.9, True, "offline", observation_key="development:1", dataset_split="development")
    second.add_observation(0.8, False, "offline", observation_key="development:2", dataset_split="development")
    assert len(first.observations()) == 1
    assert len(second.observations()) == 1
    first.close()
    second.close()
