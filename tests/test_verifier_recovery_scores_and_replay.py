import hashlib
import json
import threading
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from packaging.requirements import Requirement

from app.adapters.adapters import GroqAdapter, GeminiAdapter, ProviderResponse, ResponseDiskCache
from app.tuning.finetune import load_score_lookup, save_scores, training_examples
from app.verifier.recovery import VerifierRecovery


def test_recovery_backoff_resets_after_success():
    waits = []
    class Verifier:
        ready = False
        calls = 0
        def warmup(self):
            self.calls += 1
            if self.calls < 3:
                raise RuntimeError("transient")
            self.ready = True
    verifier = Verifier()
    monitor = VerifierRecovery(verifier, initial_delay=1, max_delay=3)
    def wait(delay):
        waits.append(delay)
        return len(waits) == 5
    monitor._stop = SimpleNamespace(wait=wait)
    monitor._run()
    assert waits == [1, 2, 3, 1, 1]
    assert verifier.calls == 3  # Healthy polls do not run inference.


def test_lifespan_recovers_readiness_without_chat_requests(monkeypatch):
    from app import main
    from app.api import routes
    recovered = threading.Event()
    monitors = []
    class Verifier:
        ready = False
        timeout_seconds = .1
        calls = 0
        closed = False
        def warmup(self):
            self.calls += 1
            self.ready = True
            recovered.set()
        def close(self):
            self.closed = True
    verifier = Verifier()
    def monitor(v):
        instance = VerifierRecovery(v, initial_delay=.01, max_delay=.02)
        monitors.append(instance)
        return instance
    monkeypatch.setattr(main, "initialize_runtime", lambda: None)
    monkeypatch.setattr(main, "VerifierRecovery", monitor)
    monkeypatch.setattr(routes, "_runtime_initialized", True)
    monkeypatch.setattr(routes, "_component_errors", {"verifier": "startup_timeout"})
    monkeypatch.setattr(routes, "decision_policy", SimpleNamespace(verifier=verifier))
    monkeypatch.setattr(routes, "cache_manager", SimpleNamespace(index=SimpleNamespace(size=0)))
    with TestClient(main.app) as client:
        assert recovered.wait(2)
        assert client.get("/ready").status_code == 200
    assert verifier.calls == 1 and verifier.closed
    assert not monitors[0]._thread.is_alive()


def test_recovery_detects_a_dead_worker_after_healthy_start():
    recovered = threading.Event()
    class Verifier:
        ready = True
        timeout_seconds = .1
        def warmup(self):
            self.ready = True
            recovered.set()
    verifier = Verifier()
    monitor = VerifierRecovery(verifier, initial_delay=.01, max_delay=.02)
    monitor.start()
    try:
        verifier.ready = False
        assert recovered.wait(2)
    finally:
        monitor.stop()
    assert not monitor._thread.is_alive()


def test_saved_scores_keep_both_directions(tmp_path):
    path = tmp_path / "scores.json"
    path.write_text(json.dumps([
        {"query_a": "a", "query_b": "b", "score": .1},
        {"query_a": "b", "query_b": "a", "score": .9},
    ]))
    lookup = load_score_lookup(path)
    assert lookup("a", "b") == .1 and lookup("b", "a") == .9
    assert lookup("A", "b") is None


def test_conflicting_duplicate_scores_are_rejected(tmp_path):
    path = tmp_path / "scores.json"
    path.write_text(json.dumps([{"query_a": "a", "query_b": "b", "score": s} for s in (.1, .9)]))
    with pytest.raises(ValueError, match="Conflicting"):
        load_score_lookup(path)


@pytest.mark.parametrize("reverse", [True, False])
def test_training_rejects_contradictory_labels(reverse):
    pairs = [
        {"query_a": "a", "query_b": "b", "label": "equivalent"},
        {"query_a": "b" if reverse else "a", "query_b": "a" if reverse else "b", "label": "different"},
    ]
    with pytest.raises(ValueError, match="Conflicting labels"):
        training_examples(pairs)


def test_score_save_cannot_silently_drop_pairs(tmp_path):
    with pytest.raises(ValueError, match="one score"):
        save_scores(tmp_path / "scores.json", [{"query_a": "a", "query_b": "b"}], [])


def test_model_requirement_keeps_official_source_and_hash():
    lock = Path(__file__).resolve().parents[1] / "requirements-lock.txt"
    line = next(line for line in lock.read_text().splitlines() if line.startswith("en_core_web_sm"))
    requirement = Requirement(line)
    assert requirement.url.startswith("https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/")
    digest = requirement.url.split("#sha256=")[1]
    assert len(digest) == 64 and int(digest, 16) >= 0


class FakeClient:
    def __init__(self, gemini=False):
        self.calls = []
        self.gemini = gemini
    def post(self, url, **kwargs):
        self.calls.append((url, kwargs["json"]))
        body = ({"candidates": [{"content": {"parts": [{"text": "answer"}]}, "finishReason": "STOP"}],
                 "usageMetadata": {"promptTokenCount": 2, "candidatesTokenCount": 3}} if self.gemini else
                {"choices": [{"message": {"content": "answer"}, "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": 2, "completion_tokens": 3}})
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: body)


def make_adapter(cache, cls=GroqAdapter):
    adapter = object.__new__(cls)
    adapter.model_config = SimpleNamespace(name="model", base_url="https://provider.test/v1",
        max_tokens=100, reasoning_effort="low", api_key_env=None, price_in=.1, price_out=.1)
    adapter.disk_cache = cache
    adapter.client = FakeClient(gemini=cls is GeminiAdapter)
    adapter.timeout_ms = 1000
    if cls is GeminiAdapter:
        adapter._headers = lambda: {}
    return adapter


@pytest.mark.parametrize("setting,value", [
    ("max_tokens", 200), ("reasoning_effort", "high"), ("base_url", "https://other.test/v1"),
])
def test_changed_generation_settings_cannot_replay_old_response(tmp_path, monkeypatch, setting, value):
    monkeypatch.setenv("ROUTECACHE_REPLAY", "1")
    adapter = make_adapter(ResponseDiskCache(tmp_path))
    messages = [{"role": "user", "content": "Hello"}]
    assert not adapter.call(messages).replayed
    assert adapter.call(messages).replayed
    assert len(adapter.client.calls) == 1
    setattr(adapter.model_config, setting, value)
    assert not adapter.call(messages).replayed
    assert len(adapter.client.calls) == 2
    assert adapter.call(messages).replayed


def test_effective_default_output_limit_has_same_replay_key(tmp_path, monkeypatch):
    from app.adapters.adapters import DEFAULT_MAX_OUTPUT_TOKENS
    monkeypatch.setenv("ROUTECACHE_REPLAY", "1")
    adapter = make_adapter(ResponseDiskCache(tmp_path))
    adapter.model_config.max_tokens = None
    adapter.call([])
    adapter.model_config.max_tokens = DEFAULT_MAX_OUTPUT_TOKENS
    assert adapter.call([]).replayed
    assert len(adapter.client.calls) == 1


def test_gemini_keys_endpoint_and_effective_payload(tmp_path, monkeypatch):
    monkeypatch.setenv("ROUTECACHE_REPLAY", "1")
    adapter = make_adapter(ResponseDiskCache(tmp_path), GeminiAdapter)
    messages = [{"role": "user", "content": "Hello"}]
    adapter.call(messages)
    assert adapter.call(messages).replayed
    adapter.model_config.base_url = "https://other.test/v1"
    assert not adapter.call(messages).replayed
    assert len(adapter.client.calls) == 2


def test_legacy_recordings_are_preserved_but_not_replayed(tmp_path, monkeypatch):
    monkeypatch.setenv("ROUTECACHE_REPLAY", "1")
    messages = [{"role": "user", "content": "Hello"}]
    legacy = json.dumps({"model": "model", "messages": messages, "temperature": 0.}, sort_keys=True)
    path = tmp_path / (hashlib.sha256(legacy.encode()).hexdigest() + ".json")
    original = json.dumps(asdict(ProviderResponse("old", 2, 3, .1, 5., "model")))
    path.write_text(original)
    adapter = make_adapter(ResponseDiskCache(tmp_path))
    assert not adapter.call(messages).replayed
    assert path.read_text() == original
