"""Regression tests for startup, cache consistency, provider normalization and backups."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from app.adapters.adapters import RetryingAdapter
from app.cache.cache_manager import CacheManager
from app.errors import ProviderError


class FakeIndex:
    def __init__(self):
        self.removed = []
        self.size = 3

    def remove(self, entry_id):
        self.removed.append(entry_id)
        return True

    def search_timed(self, *_args, **_kwargs):
        return [(1, 0.99), (2, 0.98)], 1.0


class FakeMetadata:
    def ids_by_tier(self, _tier):
        return [1, 2]

    def expired_ids(self):
        return [3]

    def delete_ids(self, ids):
        return len(ids)

    def get_by_ids(self, _ids):
        return {}


class FakeEmbedder:
    def embed_timed(self, _query):
        return np.zeros(2, dtype=np.float32), 0.1


def manager_with_fakes():
    manager = object.__new__(CacheManager)
    manager._lock = __import__("threading").RLock()
    manager.index = FakeIndex()
    manager.metadata = FakeMetadata()
    manager.embedder = FakeEmbedder()
    manager.config = SimpleNamespace(cache=SimpleNamespace(top_k=5))
    return manager


def test_tier_invalidation_and_expiry_remove_faiss_vectors():
    manager = manager_with_fakes()
    assert manager.invalidate_by_tier("small") == 2
    assert manager.sweep_expired() == 1
    assert manager.index.removed == [1, 2, 3]


def test_lookup_self_heals_stale_faiss_ids():
    manager = manager_with_fakes()
    candidate, *_ = manager.lookup("query", SimpleNamespace(system_prompt=None, conversation_history=None, temperature=0.0))
    assert candidate is None
    assert manager.index.removed == [1, 2]


@pytest.mark.parametrize("valid_repeat", [True, False])
def test_near_unit_repeat_beats_case_collision_only_in_matching_context(valid_repeat):
    from app.cache.models import RequestContext, context_hash

    manager = manager_with_fakes()
    ctx = RequestContext(system_prompt="Check case", generation_namespace="current")
    other = RequestContext(system_prompt="Check case", generation_namespace="previous")
    query = "Is Q uppercase?"
    manager.index.search_timed = lambda *_a, **_kw: ([(1, 1.), (2, 1.), (3, .99999988)], .1)
    # The first ID has expired. The second is a different string with a perfect score.
    manager.metadata.get_by_ids = lambda ids: {
        2: SimpleNamespace(query="Is q uppercase?", entry_id=2, system_context_hash=context_hash(ctx)),
        3: SimpleNamespace(query=query, entry_id=3, system_context_hash=context_hash(ctx if valid_repeat else other)),
    }
    candidate, *_ = manager.lookup(query, ctx)
    assert manager.index.removed == [1]
    assert candidate.entry_id == (3 if valid_repeat else 2)
    assert candidate.similarity == (.99999988 if valid_repeat else 1.)


def test_unversioned_cache_context_cannot_reuse_lossy_legacy_answers():
    from app.cache.models import RequestContext

    manager = manager_with_fakes()
    manager.metadata.get_by_ids = lambda ids: {
        eid: SimpleNamespace(system_context_hash=None) for eid in ids
    }
    candidate, *_ = manager.lookup("query", RequestContext())
    assert candidate is None


class MalformedInner:
    model_config = SimpleNamespace(name="malformed")

    def call(self, _messages, _temperature):
        raise KeyError("choices")


class RequestFailureInner:
    model_config = SimpleNamespace(name="network")

    def call(self, _messages, _temperature):
        request = httpx.Request("POST", "https://example.test")
        raise httpx.ReadError("connection broken", request=request)


def test_retrying_adapter_normalizes_malformed_and_transport_failures():
    with pytest.raises(ProviderError):
        RetryingAdapter(MalformedInner(), max_retries=1).call([], 0.0)
    with pytest.raises(ProviderError):
        RetryingAdapter(RequestFailureInner(), max_retries=1).call([], 0.0)


def test_routes_module_import_does_not_construct_heavy_components():
    import app.api.routes as routes

    assert routes.cache_manager is None
    assert routes.decision_policy is None


def test_tuning_trigger_ignores_test_and_legacy_rows(tmp_path):
    from app.tuning.store import TuningStore

    store = TuningStore(str(tmp_path / "tuning.db"))
    store.add_observation(0.9, True, "offline", observation_key="test:1", dataset_split="test")
    store.add_observation(0.9, True, "offline", observation_key="legacy:1", dataset_split="legacy")
    assert store.latest_eligible_id() == 0
    store.add_observation(0.9, True, "offline", observation_key="dev:1", dataset_split="development")
    assert store.latest_eligible_id() > 0
    store.close()


def test_request_model_rejects_unsupported_controls():
    from pydantic import ValidationError
    from app.api.models import ChatRequest

    with pytest.raises(ValidationError):
        ChatRequest.model_validate({"model": "other", "messages": [{"role": "user", "content": "q"}]})
    with pytest.raises(ValidationError):
        ChatRequest.model_validate({"messages": [{"role": "user", "content": "q"}], "x_routecache": {"quality_target": 0.9}})


def test_metrics_latency_samples_are_bounded():
    from app.metrics.recorder import LATENCY_SAMPLE_CAP, MetricsRecorder

    recorder = MetricsRecorder()
    for _ in range(LATENCY_SAMPLE_CAP + 5):
        recorder.record_request("small", "MISS", 0.0, 0.0, None, 1.0)
    assert len(recorder._metrics.latency_totals) == LATENCY_SAMPLE_CAP


def test_request_model_enforces_message_count_and_content_limits():
    from pydantic import ValidationError
    from app.api.models import ChatRequest

    with pytest.raises(ValidationError):
        ChatRequest.model_validate({"messages": [{"role": "user", "content": "x"}] * 101})
    with pytest.raises(ValidationError):
        ChatRequest.model_validate({"messages": [{"role": "user", "content": "x" * 20_001}]})
