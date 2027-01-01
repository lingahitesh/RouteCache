"""A cut-off or empty model answer is an error: never cached, never returned, never retried, and the API can fall back to the other model."""
import importlib.util
import sys
import types
from types import SimpleNamespace

import pytest


def _stub(name):
    if name not in sys.modules and importlib.util.find_spec(name) is None:
        mod = types.ModuleType(name)
        mod.__getattr__ = lambda item: type(item, (Exception,), {"__init__": lambda self, *a, **k: None})
        sys.modules[name] = mod


_stub("httpx")

from app.adapters import adapters as A  # noqa: E402
from app.errors import IncompleteResponseError, ProviderError  # noqa: E402


class Disk:
    def __init__(self): self.stored = []
    def get(self, *a, **kw): return None
    def put(self, model, messages, temperature, response, **kw): self.stored.append(response)


class Client:
    def __init__(self, choice): self.choice, self.posts = choice, []
    def post(self, url, json=None, headers=None, timeout=None):
        assert timeout is not None and timeout > 0
        self.posts.append(json)
        body = {"choices": [self.choice], "usage": {"prompt_tokens": 10, "completion_tokens": 20}}
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: body)


def adapter(choice, **cfg):
    a = object.__new__(A.GroqAdapter)
    a.model_config = SimpleNamespace(name="m", base_url="https://provider.test/v1", price_in=1e-7, price_out=1e-7, api_key_env=None, **cfg)
    a.disk_cache, a.client = Disk(), Client(choice)
    return a


MSG = [{"role": "user", "content": "hi"}]


def test_complete_answer_is_returned_and_recorded():
    a = adapter({"message": {"content": "fine"}, "finish_reason": "stop"})
    r = a.call(MSG)
    assert r.text == "fine" and len(a.disk_cache.stored) == 1


@pytest.mark.parametrize("choice", [
    {"message": {"content": "partial answer that stops mi"}, "finish_reason": "length"},   # hit the output limit
    {"message": {"content": ""}, "finish_reason": "stop"},                                 # nothing came back
    {"message": {"content": None}, "finish_reason": "length"},                             # reasoning used the whole budget
    {"message": {"content": "   \n"}, "finish_reason": "stop"},
])
def test_incomplete_answers_raise_and_are_not_stored(choice):
    a = adapter(choice)
    with pytest.raises(IncompleteResponseError):
        a.call(MSG)
    assert a.disk_cache.stored == []


def test_incomplete_is_a_provider_error_so_the_api_falls_back_to_the_other_model():
    assert issubclass(IncompleteResponseError, ProviderError)


def test_incomplete_answer_is_not_retried():
    inner = adapter({"message": {"content": "x"}, "finish_reason": "length"})
    wrapped = A.RetryingAdapter(inner, max_retries=3)
    with pytest.raises(IncompleteResponseError):
        wrapped.call(MSG)
    assert len(inner.client.posts) == 1


def test_output_cap_and_reasoning_effort_are_sent():
    a = adapter({"message": {"content": "ok"}, "finish_reason": "stop"})
    a.call(MSG)
    assert a.client.posts[0]["max_completion_tokens"] == A.DEFAULT_MAX_OUTPUT_TOKENS and "reasoning_effort" not in a.client.posts[0]
    b = adapter({"message": {"content": "ok"}, "finish_reason": "stop"}, max_tokens=1234, reasoning_effort="low")
    b.call(MSG)
    assert b.client.posts[0]["max_completion_tokens"] == 1234 and b.client.posts[0]["reasoning_effort"] == "low"


def test_model_config_accepts_the_new_fields_and_rejects_a_bad_effort():
    from config.config import ModelConfig
    m = ModelConfig(name="n", price_in=1, price_out=1, base_url="http://x", max_tokens=2048, reasoning_effort="low")
    assert m.max_tokens == 2048 and m.reasoning_effort == "low"
    assert ModelConfig(name="n", price_in=1, price_out=1, base_url="http://x").max_tokens is None
    with pytest.raises(Exception):
        ModelConfig(name="n", price_in=1, price_out=1, base_url="http://x", reasoning_effort="extreme")
