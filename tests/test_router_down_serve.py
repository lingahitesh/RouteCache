"""With no working router, a small-tier cache entry in the SERVE zone must not force a paid regeneration of an identical question."""
import importlib.util
import sys
import types
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest


def _stub(name):
    """Stand in for a heavy package only when it is not installed."""
    if name not in sys.modules and importlib.util.find_spec(name) is None:
        mod = types.ModuleType(name)
        mod.__getattr__ = lambda item: type(item, (Exception,), {"__init__": lambda self, *a, **k: None})
        sys.modules[name] = mod


for _n in ("sentence_transformers", "faiss", "httpx"):
    _stub(_n)

from app.cache.models import CacheCandidate, Provenance
from app.decision.base import Action
from app.decision.expected_cost import ExpectedCostPolicy
from app.errors import RouterUnavailableError
from app.router.features import RouterFeatures


class DownRouter:
    def predict(self, features): raise RouterUnavailableError("not trained")


class Verifier:
    def __init__(self, verdict): self.verdict, self.calls = verdict, 0
    def check(self, new_query, cached_query):
        self.calls += 1
        return SimpleNamespace(verdict=self.verdict, score=0.9)


def policy(verdict="SAFE"):
    p = object.__new__(ExpectedCostPolicy)
    p.router, p.verifier, p.hard_query_threshold, p.router_threshold = DownRouter(), Verifier(verdict), 0.7, 0.4
    return p


def cand(query, source="small", sim=1.0):
    return CacheCandidate(entry_id=1, query=query, answer="a", similarity=sim,
                          provenance=Provenance(source, source, False, datetime.now(timezone.utc)))


def feats(q):
    return RouterFeatures(raw_query=q, length=len(q), token_count=5, has_code=False, has_math=False, reasoning_signal=0.0, **{
        k: 0 for k in RouterFeatures.__dataclass_fields__ if k not in ("raw_query", "length", "token_count", "has_code", "has_math", "reasoning_signal")})


def decide(p, q, c, zone="SERVE"):
    return p.decide(c, SimpleNamespace(active_flags=[]), feats(q), zone, 0.0, 0.82, 0.93)


def test_identical_question_is_served_without_a_router_or_verifier():
    p = policy()
    t = decide(p, "What is a UUID?", cand("What is a UUID?"))
    assert t.action == Action.SERVE and p.verifier.calls == 0


def test_different_wording_needs_the_verifier():
    p = policy("SAFE")
    assert decide(p, "What is a UUID?", cand("Define a UUID", sim=0.95)).action == Action.SERVE and p.verifier.calls == 1


def test_verifier_rejection_goes_to_large_and_keeps_the_verdict():
    t = decide(policy("UNSAFE"), "What is a UUID?", cand("Define a UUID", sim=0.95))
    assert t.action == Action.LARGE and t.verifier_result.verdict == "UNSAFE" and t.router_score is None


def test_verify_zone_still_runs_the_verifier_when_the_router_is_down():
    p = policy("SAFE")
    t = decide(p, "How do I test a FastAPI endpoint?", cand("How do I test an API endpoint?", source="large", sim=0.88), zone="VERIFY")
    assert t.action == Action.SERVE and p.verifier.calls == 1 and t.zone == "VERIFY" and t.verifier_result.verdict == "SAFE"
    p2 = policy("UNSAFE")
    t2 = decide(p2, "How do I test a FastAPI endpoint?", cand("Something else", source="large", sim=0.88), zone="VERIFY")
    assert t2.action == Action.LARGE and p2.verifier.calls == 1 and t2.verifier_result.verdict == "UNSAFE"


def test_large_tier_identical_entries_skip_verification():
    p = policy()
    assert decide(p, "x", cand("x", source="large", sim=0.95)).action == Action.SERVE and p.verifier.calls == 0


def test_miss_zone_still_needs_the_router():
    with pytest.raises(RouterUnavailableError):
        decide(policy(), "x", None, zone="MISS")


def test_case_sensitive_code_question_is_not_treated_as_identical():
    p = policy("UNSAFE")
    t = decide(p, '"A".islower()', cand('"a".islower()'))
    assert t.action != Action.SERVE and p.verifier.calls == 1          # the verifier is asked, and it says no


def test_identical_code_question_is_still_served_without_the_verifier():
    p = policy("UNSAFE")
    assert decide(p, '"a".islower()', cand('"a".islower()')).action == Action.SERVE and p.verifier.calls == 0


def test_router_down_whitespace_change_requires_verification():
    p = policy("UNSAFE")
    trace = decide(p, 'len("a  b")', cand('len("a b")'))
    assert trace.action == Action.LARGE and p.verifier.calls == 1


@pytest.mark.parametrize("query,cached", [
    ("Is A an uppercase letter?", "Is a an uppercase letter?"),
    ("What is a UUID?", "what is a uuid?"),
])
def test_case_changes_in_prose_require_verification(query, cached):
    p = policy("UNSAFE")
    trace = decide(p, query, cand(cached, sim=0.9), zone="VERIFY")
    assert trace.action == Action.LARGE
    assert p.verifier.calls == 1
