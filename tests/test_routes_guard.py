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
                                   provenance=Provenance("large", "large", False, datetime.now(timezone.utc),
                                                         source_verified=True),
                                   generation_tokens_in=10, generation_tokens_out=10)
        self.looked_up, self.stored = [], []

    class index: size = 1

    def lookup(self, query, context):
        self.looked_up.append(query)
        return self.cand, 1.0, 1.0

    def store(self, **kw): self.stored.append(kw)

    def record_reuse(self, entry_id): self.reused = getattr(self, 'reused', []) + [entry_id]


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
    monkeypatch.setattr(routes.config.cache, "t_low", 0.82)       # these tests assume the stock zones, not whatever
    monkeypatch.setattr(routes.config.cache, "t_high", 0.93)      # the deployed config.yaml currently says
    monkeypatch.setattr(routes, "large_adapter", large)
    monkeypatch.setattr(routes, "small_adapter", large)
    monkeypatch.setattr(routes, "log_request", lambda **kw: logged.append(kw))
    return types.SimpleNamespace(policy=policy, logged=logged, large=large, monkeypatch=monkeypatch)


def ask(world, query, cached_query, cached_answer, similarity):
    cache = FakeCache(cached_query, cached_answer, similarity)
    world.monkeypatch.setattr(routes, "cache_manager", cache)
    req = ChatRequest(messages=[ChatMessage(role="user", content=query)])
    return routes.chat_completions(req, _BackgroundTasks()), cache


@pytest.mark.parametrize("query,source,answer", [
    ("What is NFC used for?", "What does NFC stand for?", "Near Field Communication"),
    ("Who directed DDLJ?", "Who directed DDLJ?", "Karan Johar"),
    ("What is a barometer?", "What is a barometer?", "Ein Barometer ist ein Gerät für die Luftdruckmessung."),
])
def test_reviewed_failures_never_reuse_a_top_scoring_entry(world, query, source, answer):
    response, cache = ask(world, query, source, answer, 1.)
    assert response.x_routecache.cache == "miss"
    assert world.large.calls == 1 and world.policy.verifier.calls == 0
    assert not getattr(cache, "reused", [])


@pytest.mark.parametrize("query,source,answer,similarity", [
    pytest.param("Give one English antonym for the adjective fierce.",
                 "Give an English synonym for the adjective fierce.", "intense", .9700458645820618, id="V186"),
    pytest.param("What is a spark plug in a scooter made from?",
                 "What is the job of a spark plug in a scooter?",
                 "It ignites the air‑fuel mixture in the scooter’s engine.", .90156090259552, id="V223"),
    pytest.param("Give one English antonym for the adjective polite.",
                 "Give one English synonym for the adjective polite.", "courteous", .9605188965797424, id="V266"),
])
@pytest.mark.parametrize("zone", ["VERIFY", "SERVE"])
def test_conflicting_tasks_preempt_even_an_approving_verifier(world, query, source, answer, similarity, zone):
    world.monkeypatch.setattr(routes.config.cache, "t_high", 1. if zone == "VERIFY" else .93)
    score = similarity if zone == "VERIFY" else 1.
    response, cache = ask(world, query, source, answer, score)
    meta = response.x_routecache
    assert (meta.zone, meta.cache, meta.candidate_conflict) == (zone, "miss", "intent_mismatch")
    assert response.choices[0].message.content == world.large.text
    assert world.policy.verifier.calls == 0 and world.large.calls == 1
    assert world.logged[-1]["served_entry_id"] is None
    assert not getattr(cache, "reused", [])


@pytest.mark.parametrize("query,similarity,tier,score", [
    ("In Python, a loop visits 1, 2, 3, 4 in order. It executes continue at 2 and otherwise prints the number. "
     "Which numbers print?", 0.9999998807907104, "small", .106),
    ("Of Maple, Lotus and Cedar, who ranked highest if Maple beat Lotus and Lotus beat Cedar in the standings?",
     0.9999999403953552, "large", .258),
])
def test_identical_live_repeat_survives_float32_roundoff(world, query, similarity, tier, score):
    world.monkeypatch.setattr(routes.config.cache, "t_high", 1.0)
    world.policy.router.predict = lambda _: score
    cache = FakeCache(query, "previous answer", similarity)
    cache.cand.provenance.source_model = tier
    world.monkeypatch.setattr(routes, "cache_manager", cache)
    request = ChatRequest(messages=[ChatMessage(role="user", content=query)])
    response = routes.chat_completions(request, _BackgroundTasks())
    meta = response.x_routecache
    assert (meta.zone, meta.cache, meta.route) == ("SERVE", "hit", "cache")
    assert meta.similarity == world.logged[-1]["similarity"] == similarity
    assert world.logged[-1]["cache_zone"] == "SERVE"
    assert world.logged[-1]["verifier_ran"] is False
    assert world.policy.verifier.calls == world.large.calls == 0
    assert cache.reused == [7] and not cache.stored


@pytest.mark.parametrize("query,cached,similarity,expected", [
    ("Define UUID", "Define UUID", .9999, "verified_hit"),
    ("Define UUID", "What is a UUID?", .99999994, "verified_hit"),
    ("Is Q uppercase?", "Is q uppercase?", .99999994, "miss"),
    ('What is len("a  b")?', 'What is len("a b")?', .99999994, "miss"),
])
def test_roundoff_does_not_bypass_verification_or_guards(world, query, cached, similarity, expected):
    world.monkeypatch.setattr(routes.config.cache, "t_high", 1.0)
    response, _ = ask(world, query, cached, "cached", similarity)
    assert response.x_routecache.zone == "VERIFY"
    assert response.x_routecache.cache == expected
    assert world.policy.verifier.calls == int(expected == "verified_hit")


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


@pytest.mark.parametrize("similarity,zone", [(0.920646071434021, "VERIFY"), (1.0, "SERVE")])
def test_r130_cannot_reuse_a_mountain_name_for_a_country(world, similarity, zone):
    world.monkeypatch.setattr(routes.config.cache, "t_high", 1.0)
    resp, cache = ask(world, "What country is Africa's tallest mountain in?",
                      "What is the tallest mountain in Africa called?", "Mount Kilimanjaro.", similarity)
    meta = resp.x_routecache
    assert (meta.cache, meta.zone, meta.candidate_conflict) == ("miss", zone, "attribute_mismatch")
    assert world.policy.verifier.calls == 0 and world.large.calls == 1
    assert resp.choices[0].message.content == world.large.text
    assert world.logged[-1]["served_entry_id"] is None
    assert world.logged[-1]["risk_features"]["candidate_conflict"] == "attribute_mismatch"
    assert not getattr(cache, "reused", [])


@pytest.mark.parametrize("query,cached,similarity,reason", [
    ("Doodh se paneer banane ke liye nimbu ka ras kab daalte hain?",
     "Doodh se paneer banane ke liye nimbu ka ras kyun daalte hain?", .98694551, "intent_mismatch"),
    ("Ek kilo mein kitne milligram hote hain?", "Ek kilo mein kitne gram hote hain?",
     .94016218, "unit_mismatch"),
])
@pytest.mark.parametrize("upper", [1., .93])
def test_hinglish_mismatch_bypasses_reuse(world, query, cached, similarity, reason, upper):
    world.monkeypatch.setattr(routes.config.cache, "t_high", upper)
    response, cache = ask(world, query, cached, "wrong for the incoming question", similarity)
    assert response.x_routecache.candidate_conflict == reason
    assert response.x_routecache.cache == "miss"
    assert world.policy.verifier.calls == 0 and world.large.calls == 1
    assert not getattr(cache, "reused", [])
    assert world.logged[-1]["served_entry_id"] is None


@pytest.mark.parametrize("query,answer,score,reason", [
    ("Which country contains Petra?", "Jordan", .89, "source_similarity"),
    ("What is 8 times 7?", "55", 1., "calculation_mismatch"),
    ("Which state hosts the Hornbill Festival?", "Arunachal Pradesh", 1., "reference_mismatch"),
    ("What is today's temperature?", "10 C", 1., "time_sensitive"),
    ("What dose of insulin should I take?", "untrusted", 1., "sensitive_fact"),
])
def test_source_quality_precedes_exact_or_semantic_reuse(world, query, answer, score, reason):
    response, cache = ask(world, query, query, answer, score)
    assert response.x_routecache.candidate_conflict == reason
    assert response.x_routecache.cache == "miss"
    assert not getattr(cache, "reused", [])
    assert world.large.calls == 1 and world.policy.verifier.calls == 0


def test_ascending_vs_descending_is_not_served(world):
    resp, _ = ask(world, "Sort a list in descending order in Python.", "Sort a list in ascending order in Python.", "ASC answer", 0.952)
    assert resp.choices[0].message.content != "ASC answer" and resp.x_routecache.candidate_conflict == "antonym_mismatch"


def test_verify_zone_conflict_never_reaches_the_verifier(world):
    resp, _ = ask(world, "What is the population of Osaka?", "What is the population of Tokyo?", "Tokyo ...", 0.848)
    assert resp.x_routecache.zone == "VERIFY" and resp.x_routecache.candidate_conflict == "entity_mismatch"
    assert world.policy.verifier.calls == 0 and resp.choices[0].message.content == "FRESH ANSWER FROM THE MODEL"


def test_real_paraphrase_is_still_served(world):
    resp, cache = ask(world, "What city is the capital of France?", "What is the capital of France?", "Paris.", 0.961)
    assert resp.choices[0].message.content == "Paris." and resp.x_routecache.cache == "verified_hit"
    assert world.policy.verifier.calls == 1  # semantic match in SERVE still requires verification
    assert resp.x_routecache.candidate_conflict is None and world.large.calls == 0
    assert "candidate_conflict" not in world.logged[-1]["risk_features"]
    assert cache.reused == [7]                       # a served hit counts as one reuse


def test_case_sensitive_candidate_at_similarity_one_is_rejected_before_verifier(world):
    response, cache = ask(
        world, "Is the character q an uppercase letter? Answer yes or no.",
        "Is the character Q an uppercase letter? Answer yes or no.", "Yes.", 1.0)
    assert response.x_routecache.candidate_conflict == "case_mismatch"
    assert response.x_routecache.cache == "miss"
    assert response.choices[0].message.content == "FRESH ANSWER FROM THE MODEL"
    assert world.policy.verifier.calls == 0  # even an always-SAFE model cannot override the guard
    assert getattr(cache, "reused", []) == []


def test_a_candidate_the_guard_rejects_is_not_counted_as_reused(world):
    resp, cache = ask(world, "Is the sky not blue?", "Is the sky blue?", "Yes.", 0.99)
    assert getattr(cache, "reused", []) == [] and world.large.calls == 1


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


@pytest.mark.parametrize("query,cached", [
    (r'What does len("a\"  b") return?', r'What does len("a\" b") return?'),
    ('What does this print?\n```python\ns = """a  \nb"""\nprint(len(s))\n```',
     'What does this print?\n```python\ns = """a\nb"""\nprint(len(s))\n```'),
])
def test_literal_whitespace_differences_cannot_serve_cached_answers(world, query, cached):
    response, cache = ask(world, query, cached, "WRONG ANSWER", 1.0)
    assert cache.looked_up == [query]
    assert response.choices[0].message.content == "FRESH ANSWER FROM THE MODEL"
    assert response.x_routecache.candidate_conflict == "quoted_whitespace_mismatch"
    assert getattr(cache, "reused", []) == []


def test_reuse_counter_failure_does_not_discard_cached_answer(world):
    import sqlite3
    from app.metrics.recorder import MetricsRecorder

    metrics = MetricsRecorder()
    world.monkeypatch.setattr(routes, "metrics_recorder", metrics)

    def fail(_self, _entry_id):
        raise sqlite3.OperationalError("database is locked")

    world.monkeypatch.setattr(FakeCache, "record_reuse", fail)
    response, _ = ask(world, "What is the capital of France?", "What is the capital of France?", "Paris.", 1.0)
    assert response.choices[0].message.content == "Paris."
    assert world.large.calls == 0
    assert metrics.snapshot()["failures"]["cache_reuse"] == 1
    assert world.logged[-1]["served_entry_id"] == 7


def test_fallback_metrics_count_actual_model_and_both_attempts(world):
    from app.errors import ProviderError
    from app.metrics.recorder import MetricsRecorder

    clock = [0.0]
    metrics = MetricsRecorder()
    world.monkeypatch.setattr(routes, "metrics_recorder", metrics)
    world.monkeypatch.setattr(routes, "time", types.SimpleNamespace(
        time=lambda: clock[0], monotonic=lambda: clock[0]))
    from app.adapters import deadline
    world.monkeypatch.setattr(deadline, "time", types.SimpleNamespace(monotonic=lambda: clock[0]))

    class Primary:
        def call(self, *args, **kwargs):
            clock[0] += 2.0
            raise ProviderError("primary unavailable")

    class Fallback:
        def call(self, *args, **kwargs):
            clock[0] += 3.0
            return ProviderResponse("fallback answer", 10, 10, 0.001, 3000.0, "fake")

    world.monkeypatch.setattr(routes, "large_adapter", Primary())
    world.monkeypatch.setattr(routes, "small_adapter", Fallback())
    response, _ = ask(world, "Explain recursion", "Explain recursion", "old", 0.1)
    assert response.x_routecache.decision == "large"  # original routing decision remains observable
    assert response.x_routecache.route == "small-model"
    assert response.x_routecache.latency_ms.model == pytest.approx(5000.0)
    assert world.logged[-1]["latency_model_ms"] == pytest.approx(5000.0)
    snapshot = metrics.snapshot()
    assert snapshot["routes_to_small"] == 1 and snapshot["routes_to_large"] == 0


def test_model_calls_teach_the_policy_real_token_counts_and_cache_hits_do_not(world):
    ask(world, "What city is the capital of France?", "What is the capital of France?", "Paris.", 0.961)       # served from cache
    assert world.policy.tokens.describe() == {}
    ask(world, "What is the population of Osaka?", "What is the population of Tokyo?", "Tokyo ...", 0.848)    # model call (guard)
    assert world.policy.tokens.describe() == {"large": {"n": 1, "mean_in": 10.0, "mean_out": 10.0}}
