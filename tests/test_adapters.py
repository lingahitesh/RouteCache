"""Regression tests for provider-adapter response construction."""

from app.adapters.adapters import ProviderResponse, ResponseDiskCache


def test_provider_response_accepts_reported_token_counts():
    response = ProviderResponse(
        text="answer",
        tokens_in=10,
        tokens_out=4,
        cost_usd=0.001,
        latency_ms=12.0,
        model_name="test-model",
        tokens_estimated=False,
    )
    assert response.tokens_estimated is False


def test_response_disk_cache_replays_token_estimation_flag(monkeypatch, tmp_path):
    cache = ResponseDiskCache(tmp_path)
    messages = [{"role": "user", "content": "hello"}]
    cache.put(
        "test-model",
        messages,
        0.0,
        ProviderResponse(
            text="answer",
            tokens_in=10,
            tokens_out=4,
            cost_usd=0.001,
            latency_ms=12.0,
            model_name="test-model",
            tokens_estimated=True,
        ),
    )
    monkeypatch.setenv("ROUTECACHE_REPLAY", "1")

    response = cache.get("test-model", messages, 0.0)

    assert response is not None
    assert response.tokens_estimated is True
    assert response.replayed is True
