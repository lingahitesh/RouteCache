"""Regression checks for concurrent storage, context identity and Gemini completion."""
import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import BackgroundTasks

from app.adapters.adapters import GeminiAdapter, ProviderResponse, ResponseDiskCache, RetryingAdapter
from app.cache.cache_manager import CacheManager
from app.cache.metadata_store import MetadataStore
from app.cache.models import Provenance, RequestContext, generation_namespace
from app.db import connection
from app.db.schema import init_db
from app.errors import IncompleteResponseError


@pytest.fixture
def database(tmp_path, monkeypatch):
    db = init_db(str(tmp_path / "cache.db"))
    monkeypatch.setattr(connection, "_conn", db)
    yield db
    db.close()


def provenance():
    return Provenance("large", "large", False, datetime.now(timezone.utc))


def test_batch_metadata_read_keeps_only_live_neighbors_in_search_order(database):
    store = MetadataStore()
    first, expired, last = [
        store.put(str(i), "answer", RequestContext(), provenance(), ttl)
        for i, ttl in enumerate([3600, -10, 3600])
    ]
    statements = []
    database.set_trace_callback(statements.append)
    try:
        assert store.get_by_ids([]) == {}
        found = store.get_by_ids([last, expired, 9999, first, last])
    finally:
        database.set_trace_callback(None)
    assert list(found) == [last, first]
    assert store.count() == 2
    assert len([s for s in statements if s.startswith("SELECT")]) == 1
    assert list(store.get_by_ids([first] * 900 + [last])) == [first, last]


def test_parallel_cache_writes_and_logging_keep_correct_ids(database, tmp_path, monkeypatch):
    from app.logging_utils import log_request
    from config import config
    monkeypatch.setattr(config, "load_config", lambda: SimpleNamespace(
        logging=SimpleNamespace(json_log_path=str(tmp_path / "requests.jsonl"))))
    store = MetadataStore()

    def write(i):
        query = f"query-{i}"
        entry_id = store.put(query, f"answer-{i}", RequestContext(), provenance(), 3600)
        log_request(request_id=f"request-{i}", query_text=query)
        store.touch(entry_id)
        candidate = store.get(entry_id)
        return entry_id, query, candidate.query, candidate.answer

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(write, range(300)))
    assert len({row[0] for row in results}) == 300
    assert all(query == stored and answer == query.replace("query-", "answer-")
               for _, query, stored, answer in results)
    assert database.execute("SELECT COUNT(*) FROM cache_entries").fetchone()[0] == 300
    assert database.execute("SELECT COUNT(*) FROM request_logs").fetchone()[0] == 300
    assert database.execute("SELECT COUNT(*) FROM cache_entries WHERE access_count != 1").fetchone()[0] == 0


def test_failed_database_operation_rolls_back_before_next_writer(database):
    with pytest.raises(RuntimeError, match="abort"):
        with connection.db_session() as db:
            db.execute("INSERT INTO request_logs(request_id,query_text,query_hash) VALUES ('bad','q','h')")
            raise RuntimeError("abort")
    assert not database.in_transaction
    assert database.execute("SELECT COUNT(*) FROM request_logs").fetchone()[0] == 0
    entry_id = MetadataStore().put("good", "answer", RequestContext(), provenance(), 3600)
    assert MetadataStore().get(entry_id).query == "good"


class Index:
    def __init__(self):
        self.rows = {}

    @property
    def size(self):
        return len(self.rows)

    def add(self, entry_id, vector):
        self.rows[entry_id] = vector

    def remove(self, entry_id):
        self.rows.pop(entry_id, None)

    def search_timed(self, vector, top_k):
        return [(entry_id, 1.) for entry_id in sorted(self.rows, reverse=True)[:top_k]], .1


def manager(config):
    cache = object.__new__(CacheManager)
    cache._lock = threading.RLock()
    cache.config = config
    cache.metadata = MetadataStore()
    cache.index = Index()
    cache.embedder = SimpleNamespace(
        embed=lambda query: np.ones(2, dtype=np.float32),
        embed_timed=lambda query: (np.ones(2, dtype=np.float32), .1))
    return cache


@pytest.mark.parametrize("query,answer", [
    ("What is 11 plus 4?", "14"),
    ("Bharat mein National Science Day kis date ko hota hai?", "28 January."),
    ("How should I change my insulin dose?", "Ask a doctor."),
    ("What is the latest exchange rate?", "82"),
])
def test_rejected_answer_never_enters_either_store(database, query, answer):
    from config.config import load_config
    cache = manager(load_config())
    assert cache.store(query, answer, RequestContext(), provenance()) is None
    assert cache.index.size == cache.metadata.count() == 0


def test_medium_ttl_does_not_lengthen_shorter_expiry(database):
    from config.config import load_config
    cfg = load_config().model_copy(deep=True)
    cache = manager(cfg)
    for question, limit in [("Explain a list", 604800), ("Who designed the tower?", 86400)]:
        entry = cache.store(question, "A designer", RequestContext(), provenance(), review_source=lambda: True)
        age = database.execute("SELECT unixepoch(ttl_expires_at)-unixepoch(created_at) "
                               "FROM cache_entries WHERE id=?", (entry,)).fetchone()[0]
        assert age == limit
    cfg.cache.ttl_seconds = 500
    entry = cache.store("Which country?", "Italy", RequestContext(), provenance(), review_source=lambda: True)
    assert database.execute("SELECT unixepoch(ttl_expires_at)-unixepoch(created_at) "
                            "FROM cache_entries WHERE id=?", (entry,)).fetchone()[0] == 500


@pytest.mark.parametrize("pair,blocked", [("equivalent", True), ("non_equivalent", False)])
@pytest.mark.parametrize("verdict", ["wrong", "insufficient"])
def test_answer_feedback_only_blocks_a_bad_source(database, pair, blocked, verdict):
    from config.config import load_config
    from app.cache.quality import reuse_issue
    cache = manager(load_config())
    ctx = RequestContext()
    def insert(context=ctx, answer="old"):
        return cache.store("Define alloy", answer, context, provenance(), review_source=lambda: True)

    entry = insert()
    duplicate = insert()
    database.execute("INSERT INTO request_logs(request_id,query_text,query_hash,route,served_entry_id) "
                     "VALUES ('req','What is an alloy?', 'hash','cache',?)", (entry,))
    database.execute("INSERT INTO wrong_hit_labels(request_id,served_entry_id,pair_level_label,answer_level_verdict) "
                     "VALUES ('req',?,?,?)", (entry, pair, verdict))
    candidate = cache.metadata.get(entry)
    candidate.similarity = 1.
    assert (reuse_issue("Define alloy", candidate) == "reviewed_wrong") is blocked
    assert (insert() is None) is blocked
    assert cache.metadata.get(duplicate).source_rejected is blocked
    cache.metadata.delete(entry)
    assert cache.metadata.get(duplicate).source_rejected is blocked
    assert (insert() is None) is blocked
    assert insert(answer="corrected")
    assert insert(RequestContext(system_prompt="different"))


def test_rejected_source_does_not_return_after_expiry(database):
    from config.config import load_config
    cache = manager(load_config())
    ctx = RequestContext()
    entry = cache.metadata.put("Explain tides", "bad", ctx, provenance(), -1)
    cache.metadata.update_verification_status(entry, "unsafe")
    assert cache.metadata.get(entry) is None
    assert cache.store("Explain tides", "bad", ctx, provenance()) is None
    assert cache.store("Explain tides", "new", ctx, provenance())
    assert database.execute("SELECT length(fingerprint) FROM rejected_sources").fetchone()[0] == 32


def test_parallel_stores_and_eviction_keep_index_and_metadata_aligned(database):
    cfg = SimpleNamespace(cache=SimpleNamespace(
        ttl_seconds=3600, ttl_seconds_temporal=60, max_entries=5, eviction="lru"))
    cache = manager(cfg)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda i: cache.store(f"q-{i}", "a", RequestContext(), provenance()), range(80)))
    ids = {row[0] for row in database.execute("SELECT id FROM cache_entries")}
    assert len(ids) == 5
    assert set(cache.index.rows) == ids


@pytest.fixture
def api_world(database, monkeypatch):
    from app.api import routes
    from app.api.models import ChatRequest
    from app.decision.base import Action, DecisionTrace
    from app.metrics.recorder import MetricsRecorder
    from config.config import load_config
    cfg = load_config().model_copy(deep=True)
    cache = manager(cfg)
    calls = []

    def generate(messages, temperature=0):
        calls.append(messages)
        return ProviderResponse(f"fresh-{len(calls)}", 10, 10, .01, 1., "fake")

    def decide(candidate, **kwargs):
        return DecisionTrace(action=Action.SERVE if candidate else Action.LARGE,
                             zone=kwargs["zone"], risk_score=kwargs["risk_score"],
                             similarity=candidate.similarity if candidate else None)

    monkeypatch.setattr(routes, "initialize_runtime", lambda: None)
    monkeypatch.setattr(routes, "config", cfg)
    monkeypatch.setattr(routes, "cache_manager", cache)
    monkeypatch.setattr(routes, "tuner", None)
    monkeypatch.setattr(routes, "decision_policy", SimpleNamespace(decide=decide))
    monkeypatch.setattr(routes, "large_adapter", SimpleNamespace(call=generate))
    monkeypatch.setattr(routes, "small_adapter", SimpleNamespace(call=generate))
    monkeypatch.setattr(routes, "log_request", lambda **kwargs: None)
    monkeypatch.setattr(routes, "metrics_recorder", MetricsRecorder())

    def ask(messages=None, temperature=0.):
        request = ChatRequest(messages=messages or [{"role": "user", "content": "Hello"}],
                              temperature=temperature)
        return routes.chat_completions(request, BackgroundTasks()).choices[0].message.content

    return SimpleNamespace(ask=ask, cfg=cfg, cache=cache, calls=calls)


def test_api_distinguishes_interleaved_system_messages(api_world):
    system = {"role": "system", "content": "Use the current language."}
    user = {"role": "user", "content": "French"}
    assistant = {"role": "assistant", "content": "D'accord"}
    last = {"role": "user", "content": "Hello"}
    first = [system, user, assistant, last]
    second = [user, assistant, system, last]
    assert api_world.ask(first) == "fresh-1"
    assert api_world.ask(first) == "fresh-1"
    assert api_world.ask(second) == "fresh-2"
    assert api_world.ask(second) == "fresh-2"
    assert api_world.calls == [first, second]


@pytest.mark.parametrize("verdict,status", [
    ("PASS", "approved"), ("FAIL", "rejected"), ("PASS because...", "invalid"),
    ("", "invalid"), (None, "unavailable"),
])
def test_independent_source_review_in_chat(api_world, monkeypatch, verdict, status):
    from app.api import routes
    from app.api.models import ChatRequest
    from app.decision.base import Action, DecisionTrace
    from app.cost import compute_baseline_cost

    def decide(candidate, **kwargs):
        return DecisionTrace(action=Action.SERVE if candidate else Action.SMALL,
                             zone=kwargs["zone"], risk_score=kwargs["risk_score"],
                             similarity=candidate.similarity if candidate else None)

    checks, logs = [], []

    def check(messages, temperature=0):
        checks.append(messages)
        if verdict is None:
            raise TimeoutError
        return ProviderResponse(verdict, 121, 5, .02, 1., "large")

    monkeypatch.setattr(routes, "decision_policy", SimpleNamespace(decide=decide))
    monkeypatch.setattr(routes, "large_adapter", RetryingAdapter(SimpleNamespace(call=check)))
    monkeypatch.setattr(routes, "log_request", lambda **kwargs: logs.append(kwargs))
    request = ChatRequest(messages=[{"role": "user", "content": "Who wrote The Village by the Sea?"}])
    response = routes.chat_completions(request, BackgroundTasks())
    meta = response.x_routecache
    assert response.choices[0].message.content == "fresh-1"
    assert len(checks) == len(api_world.calls) == 1
    assert json.loads(checks[0][1]["content"]) == {"messages": api_world.calls[0], "answer": "fresh-1"}
    assert meta.source_check == logs[0]["risk_features"]["source_check"] == status
    assert meta.source_check_cost_usd == (.02 if verdict is not None else 0.)
    assert meta.cost_usd == logs[0]["cost_usd"] == .01 + meta.source_check_cost_usd
    assert meta.baseline_cost_usd == compute_baseline_cost(10, 10, api_world.cfg)
    assert api_world.cache.index.size == api_world.cache.metadata.count() == int(status == "approved")
    if status == "approved":
        entry = api_world.cache.metadata.get(1)
        assert entry.provenance.source_verified and entry.generation_tokens_in == 10
        repeat = routes.chat_completions(request, BackgroundTasks())
        assert repeat.x_routecache.cache == "hit" and len(checks) == len(api_world.calls) == 1
        api_world.cache.metadata.refresh(1, "different answer", provenance(), 3600)
        assert not api_world.cache.metadata.get(1).provenance.source_verified


def test_no_self_approval_or_paid_review_when_ineligible(api_world, monkeypatch):
    from app.api import routes
    from app.api.models import ChatRequest
    messages = [{"role": "user", "content": "Which country contains Petra?"}]
    assert api_world.ask(messages) == "fresh-1"
    forced = ChatRequest(messages=messages, x_routecache={"force_model": "small"})
    assert routes.chat_completions(forced, BackgroundTasks()).x_routecache.source_check == "no_independent_model"
    assert len(api_world.calls) == 2 and api_world.cache.index.size == 0
    assert api_world.cache.store(messages[0]["content"], "Jordan", RequestContext(), provenance()) is None
    assert routes._check_source(messages * 2, "Jordan", "small", None, 0) == ("multi_turn", 0.)
    assert routes._check_source(messages, "x" * 12001, "small", None, 0) == ("too_long", 0.)
    assert routes._check_source(messages, "Jordan", "small", None, 0) == ("unavailable", 0.)
    assert len(api_world.calls) == 2
    monkeypatch.setattr(routes.config.models["large"], "name", routes.config.models["small"].name)
    assert routes._check_source(messages, "Jordan", "small", None, 0) == ("no_independent_model", 0.)


@pytest.mark.parametrize("query,answer,accepted", [
    ("Write a greeting", "Welcome!", True),
    ("Who directed DDLJ?", "Aditya Chopra", True),
    ("Who directed DDLJ?", "Karan Johar", False),
    ("What is 7 times 5?", "35", True),
    ("What is 7 times 5?", "30", False),
    ("What is the weather today?", "Sunny", False),
    ("Which medication should I take?", "Consult a doctor", False),
    ("What is a diode?", "A diode is a diode.", False),
])
def test_local_checks_precede_review(api_world, query, answer, accepted):
    def unexpected():
        pytest.fail("local decisions must not invoke the provider")
    entry = api_world.cache.store(query, answer, RequestContext(), provenance(), review_source=unexpected)
    assert bool(entry) == accepted


@pytest.mark.parametrize("tier", ["small", "large"])
@pytest.mark.parametrize("setting,value", [
    ("name", "changed-model"), ("base_url", "https://other.test/v1"),
    ("max_tokens", 123), ("reasoning_effort", "high"),
])
def test_semantic_cache_invalidates_after_generation_change(api_world, tier, setting, value):
    assert api_world.ask() == api_world.ask() == "fresh-1"
    setattr(api_world.cfg.models[tier], setting, value)
    assert api_world.ask() == "fresh-2"
    assert api_world.ask() == "fresh-2"
    assert api_world.cache.metadata.count() == 2  # Old rows are preserved.


def test_generation_identity_uses_effective_defaults_and_excludes_prices_and_judges(api_world):
    from app.adapters.generation import DEFAULT_MAX_OUTPUT_TOKENS
    models = api_world.cfg.models
    models["small"].max_tokens = None
    before = generation_namespace(models)
    models["small"].max_tokens = DEFAULT_MAX_OUTPUT_TOKENS
    models["small"].price_in += .01
    models["small"].api_key_env = "RENAMED_KEY"
    models["large"].base_url += "/"
    models["judge1"].name = "different-judge"
    assert generation_namespace(models) == before


def test_previous_context_version_is_not_served(api_world, database):
    legacy_key = hashlib.sha256(b"v2||0.0|[]").hexdigest()[:16]
    entry_id = api_world.cache.store("Hello", "legacy", RequestContext(), provenance())
    with connection.db_session() as db:
        db.execute("UPDATE cache_entries SET system_context_hash=? WHERE id=?", (legacy_key, entry_id))
    assert api_world.ask() == "fresh-1"
    assert database.execute("SELECT answer FROM cache_entries WHERE id=?", (entry_id,)).fetchone()[0] == "legacy"


def test_close_temperatures_do_not_share_a_cache_entry(api_world):
    assert api_world.ask(temperature=.001) == "fresh-1"
    assert api_world.ask(temperature=.002) == "fresh-2"


def gemini(tmp_path, candidate):
    adapter = object.__new__(GeminiAdapter)
    adapter.model_config = SimpleNamespace(name="judge", base_url="https://provider.test",
                                          price_in=.1, price_out=.1)
    adapter.timeout_ms = 1000
    adapter._headers = lambda: {}
    adapter.disk_cache = ResponseDiskCache(tmp_path)
    calls = []

    def post(*args, **kwargs):
        calls.append(kwargs["json"])
        return SimpleNamespace(raise_for_status=lambda: None,
                               json=lambda: {"candidates": [candidate]})

    adapter.client = SimpleNamespace(post=post)
    return adapter, calls


@pytest.mark.parametrize("reason,text", [
    ("MAX_TOKENS", "A"), ("SAFETY", "partial"), (None, "A"), ("STOP", "  "),
])
def test_incomplete_gemini_answers_are_not_recorded_or_retried(tmp_path, reason, text):
    adapter, calls = gemini(tmp_path, {"finishReason": reason, "content": {"parts": [{"text": text}]}})
    with pytest.raises(IncompleteResponseError):
        RetryingAdapter(adapter).call([{"role": "user", "content": "Judge"}])
    assert len(calls) == 1
    assert not list(tmp_path.glob("*.json"))


def test_complete_gemini_answer_replays_but_old_unvalidated_record_does_not(tmp_path, monkeypatch):
    from dataclasses import asdict
    monkeypatch.setenv("ROUTECACHE_REPLAY", "1")
    adapter, calls = gemini(tmp_path, {"finishReason": "STOP", "content": {"parts": [{"text": "TIE"}]}})
    messages = [{"role": "user", "content": "Judge"}]
    old_identity = {"provider": "gemini", "endpoint": "https://provider.test/models/judge:generateContent",
                    "payload": {"contents": [{"role": "user", "parts": [{"text": "Judge"}]}],
                                "generationConfig": {"temperature": 0.0}}}
    key = adapter.disk_cache._key("judge", messages, 0., request=old_identity)
    old_path = tmp_path / f"{key}.json"
    original = json.dumps(asdict(ProviderResponse("A", 1, 1, .1, 1., "judge")))
    old_path.write_text(original)
    response = adapter.call(messages)
    assert response.text == "TIE" and not response.replayed
    assert adapter.call(messages).replayed
    assert len(calls) == 1
    assert old_path.read_text() == original
