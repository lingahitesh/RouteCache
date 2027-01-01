import json
import threading
import time
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.adapters.adapters import RetryingAdapter
from app.adapters.deadline import call_provider
from app.errors import ProviderTimeoutError
from app.pair_schema import PAIR_DIRECTION, pair_key, migrate_log_pair
from app.tuning.pairs import pairs_from_groups, dedupe
from scripts.prelabel_pairs import label_pairs
from scripts.migrate_log_pairs import migrate


def test_case_negative_and_literal_whitespace_survive_generation():
    for a, b in [("Is Q uppercase?", "Is q uppercase?"), ('len("a  b")', 'len("a b")')]:
        rows = pairs_from_groups([{"same": [a], "different": [b]}])
        assert len(rows) == 1 and rows[0]["label"] == "different"
        assert pair_key(rows[0]) == (a, b)


def test_directed_and_case_distinct_pairs_are_not_deduplicated():
    rows = [{"query_a": a, "query_b": b, "label": "different"} for a, b in
            [("Q", "q"), ("q", "Q"), ("Q", "other"), ("q", "other")]]
    assert dedupe(rows) == rows


def test_prelabel_case_variants_and_ambiguous_membership():
    a, b, c = "Is Q uppercase?", "Is q uppercase?", "Is the letter Q uppercase?"
    rows = [{"query_a": a, "query_b": c}, {"query_a": a, "query_b": b}]
    label_pairs(rows, [{"seed": a, "same": [c], "different": [b]}])
    assert [r["label"] for r in rows] == ["equivalent", "different"]
    ambiguous = [{"query_a": a, "query_b": c}]
    label_pairs(ambiguous, [{"seed": a, "same": [c], "different": [a]}])
    assert "label" not in ambiguous[0]


def test_migration_has_exact_backup_and_is_idempotent(tmp_path):
    path = tmp_path / "pairs.json"
    old = [{"query_a": "cached", "query_b": "incoming", "source": "log", "label": "different"}]
    raw = json.dumps(old).encode()
    path.write_bytes(raw)
    assert migrate(path) == 1
    new = json.loads(path.read_text())
    assert new[0]["query_a"] == "incoming" and new[0]["query_b"] == "cached"
    assert new[0]["pair_direction"] == PAIR_DIRECTION
    assert next(tmp_path.glob("*.backup")).read_bytes() == raw
    assert migrate(path) == 0
    assert migrate_log_pair(new[0]) == new[0]


def test_unknown_pair_versions_are_rejected():
    with pytest.raises(ValueError):
        migrate_log_pair({"pair_direction": "unknown"})


def test_checker_refuses_unmigrated_log_pairs(tmp_path):
    from scripts.check_config_on_pairs import load_pairs
    path = tmp_path / "p.json"
    path.write_text(json.dumps([{"query_a": "a", "query_b": "b", "source": "log", "label": "different"}]))
    with pytest.raises(ValueError, match="migrate"):
        load_pairs([path])


def test_deadline_returns_while_blocked_transport_is_still_running():
    started, release, finished = threading.Event(), threading.Event(), threading.Event()
    class Inner:
        model_config = SimpleNamespace(name="fake")
        def call(self, *_):
            started.set()
            release.wait(2)
            finished.set()
            return "late"
    adapter = RetryingAdapter(Inner(), timeout_ms=100, max_retries=1)
    try:
        with pytest.raises(ProviderTimeoutError):
            adapter.call([])
        assert started.is_set() and not finished.is_set()
    finally:
        release.set()
        assert finished.wait(2)


def test_retry_backoff_cannot_exceed_budget():
    calls = []
    class Inner:
        model_config = SimpleNamespace(name="fake")
        def call(self, *_):
            calls.append(True)
            raise httpx.ConnectError("offline")
    with pytest.raises(ProviderTimeoutError):
        RetryingAdapter(Inner(), timeout_ms=50).call([])
    assert len(calls) == 1


def test_fallback_cannot_reset_shared_deadline():
    calls = []
    adapter = SimpleNamespace(call=lambda *a, **kw: calls.append(True))
    with pytest.raises(ProviderTimeoutError):
        call_provider(adapter, [], 0., time.monotonic() - 1)
    assert not calls


@pytest.mark.parametrize("ready,status", [(False, 503), (True, 200)])
def test_readiness_tracks_actual_worker_state(monkeypatch, ready, status):
    from app.api import routes
    monkeypatch.setattr(routes, "initialize_runtime", lambda: None)
    monkeypatch.setattr(routes, "cache_manager", SimpleNamespace(index=SimpleNamespace(size=0)))
    monkeypatch.setattr(routes, "decision_policy", SimpleNamespace(verifier=SimpleNamespace(ready=ready)))
    monkeypatch.setattr(routes, "_component_errors", {"verifier": "old_failure"})
    response = routes.readiness()
    assert response.status_code == status
    assert json.loads(response.body)["components"]["verifier"] == ("ready" if ready else "not_ready")


def test_verifier_readiness_requires_success_and_live_process():
    from app.verifier.cross_encoder import CrossEncoderVerifier
    v = object.__new__(CrossEncoderVerifier)
    v._process = SimpleNamespace(is_alive=lambda: True)
    v._ready = False
    assert not v.ready
    v._ready = True
    assert v.ready
    v._process = SimpleNamespace(is_alive=lambda: False)
    assert not v.ready


def test_homepage_and_usage_body_are_valid_without_runtime_startup():
    from app.api.home import router
    from app.api.models import ChatRequest
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as client:
        response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    for target in ('href="/docs"', 'href="/ready"', "/v1/chat/completions", "PowerShell"):
        assert target in response.text
    body = response.text.split("<pre><code>", 1)[1].split("</code>", 1)[0]
    assert ChatRequest.model_validate(json.loads(body)).model == "auto"
