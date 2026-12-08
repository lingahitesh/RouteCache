"""
End-to-end through the real chat_completions() with fake cache/models: the Delhi bug from 2026-12-06 and its relatives.

Heavy packages (fastapi, httpx, faiss, sentence-transformers) are replaced by stubs ONLY when they are not installed,
so this runs anywhere and uses the real ones on a fully installed machine.
"""
import importlib.util
import os
import sys
import types
from datetime import datetime, timezone

import pytest


def _stub(name, **attrs):
    if name in sys.modules or importlib.util.find_spec(name) is not None:
        return
    mod = types.ModuleType(name)
    mod.__getattr__ = lambda item: type(item, (Exception,), {"__init__": lambda self, *a, **k: None})
    for k, v in attrs.items():
        setattr(mod, k, v)
    sys.modules[name] = mod


class _HTTPException(Exception):
    def __init__(self, status_code, detail=None):
        super().__init__(detail)
        self.status_code, self.detail = status_code, detail


class _APIRouter:
    def post(self, *a, **k): return lambda f: f
    get = post


class _BackgroundTasks:
    def __init__(self): self.tasks = []
    def add_task(self, fn, *a, **k): self.tasks.append((fn, a, k))


_stub("fastapi", APIRouter=_APIRouter, HTTPException=_HTTPException, BackgroundTasks=_BackgroundTasks)
_stub("httpx"); _stub("faiss"); _stub("sentence_transformers")
os.environ.setdefault("LARGE_LLM", "x"); os.environ.setdefault("SMALL_LLM", "x")

from app.api import routes                                   # noqa: E402
from app.api.models import ChatMessage, ChatRequest          # noqa: E402
from app.cache.models import CacheCandidate, Provenance      # noqa: E402
from app.adapters.adapters import ProviderResponse           # noqa: E402
from app.verifier.base import VerifierResult                 # noqa: E402


class FakeCache:
    def __init__(self, cached_query, cached_answer, similarity):
        self.cand = CacheCandidate(entry_id=7, query=cached_query, answer=cached_answer, similarity=similarity,
                                   provenance=Provenance("large", "large", False, datetime.now(timezone.utc)),
                                   generation_tokens_in=10, generation_tokens_out=10)
        self.looked_up, self.stored = [], []

    class index: size = 1

    def lookup(self, query, context):
        self.looked_up.append(query)
        return self.cand, 1.0, 1.0

    def store(self, **kw): self.stored.append(kw)


class FakeVerifier:
    """Worst case: approves everything. If the guard works it is never even asked."""
    def __init__(self): self.calls = 0
    def check(self, new_query, cached_query):
        self.calls += 1
        return VerifierResult(verdict="SAFE", score=0.99, detail={}, latency_ms=1.0)


class FakeAdapter:
    def __init__(self, text): self.text, self.calls = text, 0
    def call(self, messages, temperature=0.0):
        self.calls += 1
        return ProviderResponse(self.text, 10, 10, 0.001, 5.0, "fake")


@pytest.fixture
def world(monkeypatch):
    from app.decision.expected_cost import ExpectedCostPolicy
    policy = ExpectedCostPolicy()
    policy.router = types.SimpleNamespace(predict=lambda feats: 0.9)      # always "large"
    policy.verifier = FakeVerifier()
    logged = []
    large = FakeAdapter("FRESH ANSWER FROM THE MODEL")
    monkeypatch.setattr(routes, "_runtime_initialized", True)
    monkeypatch.setattr(routes, "decision_policy", policy)
    monkeypatch.setattr(routes, "tuner", None)
    monkeypatch.setattr(routes, "large_adapter", large)
    monkeypatch.setattr(routes, "small_adapter", large)
    monkeypatch.setattr(routes, "log_request", lambda **kw: logged.append(kw))
    return types.SimpleNamespace(policy=policy, logged=logged, large=large, monkeypatch=monkeypatch)


def ask(world, query, cached_query, cached_answer, similarity):
    cache = FakeCache(cached_query, cached_answer, similarity)
    world.monkeypatch.setattr(routes, "cache_manager", cache)
    req = ChatRequest(messages=[ChatMessage(role="user", content=query)])
    return routes.chat_completions(req, _BackgroundTasks()), cache


def test_delhi_negation_in_serve_zone_is_not_served(world):
    """REAL: 'delhi is the capital of india?' was served the answer cached for 'Is delhi not the capital of india?'."""
    resp, cache = ask(world, "delhi is the capital of india?\n", "Is delhi not the capital of india?", "No, Delhi is...", 0.931)
    meta = resp.x_routecache
    assert resp.choices[0].message.content == "FRESH ANSWER FROM THE MODEL"
    assert meta.cache == "miss" and meta.route == "large-model"
    assert meta.zone == "SERVE" and meta.similarity == pytest.approx(0.931)        # the log still tells the truth
    assert meta.candidate_conflict == "negation_mismatch"
    assert world.logged[-1]["risk_features"]["candidate_conflict"] == "negation_mismatch"
    assert world.logged[-1]["served_entry_id"] is None and world.logged[-1]["route"] == "large-model"
    assert world.policy.verifier.calls == 0                                         # not left to the verifier
    assert len(cache.stored) == 1 and cache.stored[0]["answer"] == "FRESH ANSWER FROM THE MODEL"


def test_ascending_vs_descending_is_not_served(world):
    resp, _ = ask(world, "Sort a list in descending order in Python.", "Sort a list in ascending order in Python.", "ASC answer", 0.952)
    assert resp.choices[0].message.content != "ASC answer" and resp.x_routecache.candidate_conflict == "antonym_mismatch"


def test_verify_zone_conflict_never_reaches_the_verifier(world):
    resp, _ = ask(world, "What is the population of Osaka?", "What is the population of Tokyo?", "Tokyo ...", 0.848)
    assert resp.x_routecache.zone == "VERIFY" and resp.x_routecache.candidate_conflict == "entity_mismatch"
    assert world.policy.verifier.calls == 0 and resp.choices[0].message.content == "FRESH ANSWER FROM THE MODEL"


def test_real_paraphrase_is_still_served(world):
    resp, _ = ask(world, "What city is the capital of France?", "What is the capital of France?", "Paris.", 0.961)
    assert resp.choices[0].message.content == "Paris." and resp.x_routecache.cache == "hit"
    assert resp.x_routecache.candidate_conflict is None and world.large.calls == 0
    assert "candidate_conflict" not in world.logged[-1]["risk_features"]


def test_trailing_newline_and_spaces_are_normalised_everywhere(world):
    resp, cache = ask(world, "  delhi is the capital of india?\n", "Is delhi the capital of india", "Yes.", 0.95)
    assert cache.looked_up == ["delhi is the capital of india?"]
    assert world.logged[-1]["query_text"] == "delhi is the capital of india?"
    assert resp.choices[0].message.content == "Yes."


def test_blank_message_is_rejected(world):
    world.monkeypatch.setattr(routes, "cache_manager", FakeCache("x", "y", 0.9))
    with pytest.raises(Exception) as err:
        routes.chat_completions(ChatRequest(messages=[ChatMessage(role="user", content="   \n ")]), _BackgroundTasks())
    assert getattr(err.value, "status_code", None) == 400


def test_model_calls_teach_the_policy_real_token_counts_and_cache_hits_do_not(world):
    ask(world, "What city is the capital of France?", "What is the capital of France?", "Paris.", 0.961)       # served from cache
    assert world.policy.tokens.describe() == {}
    ask(world, "What is the population of Osaka?", "What is the population of Tokyo?", "Tokyo ...", 0.848)    # model call (guard)
    assert world.policy.tokens.describe() == {"large": {"n": 1, "mean_in": 10.0, "mean_out": 10.0}}
