"""NLI verifier: scoring maths, the shared guard, worker wiring. No model is downloaded: the worker is exercised with a fake model."""
import importlib.util
import queue
import sys
import types

import pytest


def _stub(name):
    if name not in sys.modules and importlib.util.find_spec(name) is None:
        mod = types.ModuleType(name)
        mod.CrossEncoder = type("CrossEncoder", (), {})
        mod.__getattr__ = lambda item: type(item, (Exception,), {"__init__": lambda self, *a, **k: None})
        sys.modules[name] = mod


_stub("sentence_transformers"); _stub("httpx"); _stub("faiss")

from app.verifier import cross_encoder as ce        # noqa: E402
from app.verifier.nli import NLIVerifier            # noqa: E402
from app.verifier.nli_math import bidirectional_entailment, combined_score, entailment_index, to_probabilities   # noqa: E402


def test_entailment_index_reads_the_models_own_label_map():
    assert entailment_index({0: "contradiction", 1: "entailment", 2: "neutral"}) == 1
    assert entailment_index({0: "ENTAILMENT", 1: "NEUTRAL", 2: "CONTRADICTION"}) == 0      # a different order must not flip the meaning
    assert entailment_index({"0": "LABEL_0"}) == 1                                          # unknown labels: the documented default
    assert entailment_index(None) == 1


def test_to_probabilities():
    p = to_probabilities([2.0, 1.0, 0.1])
    assert sum(p) == pytest.approx(1.0) and p[0] > p[1] > p[2]
    assert to_probabilities([0.2, 0.5, 0.3]) == [0.2, 0.5, 0.3]                              # already probabilities: untouched
    assert to_probabilities([1000.0, 0.0, 0.0])[0] == pytest.approx(1.0)                      # no overflow on large logits


def test_both_directions_must_hold():
    fwd, bwd = bidirectional_entailment([0.0, 6.0, 0.0], [5.0, 0.0, 0.0], 1)                  # forward entails, backward contradicts
    assert fwd > 0.9 and bwd < 0.1
    assert combined_score(fwd, bwd) == bwd


class _Config:
    def __init__(self, type_, name): self.verifier = types.SimpleNamespace(type=type_, model_name=name, pass_threshold=0.8, timeout_ms=1000)


def _make(monkeypatch, forward_backward, threshold=0.8):
    v = object.__new__(NLIVerifier)
    v.pass_threshold = threshold
    monkeypatch.setattr(NLIVerifier, "_predict_with_timeout", lambda self, a, b: forward_backward)
    return v


def test_check_uses_the_weaker_direction(monkeypatch):
    r = _make(monkeypatch, (0.99, 0.30)).check("what is a car", "what is a vehicle")
    assert r.verdict == "UNSAFE" and r.score == pytest.approx(0.30) and r.detail == {"source": "model", "forward": 0.99, "backward": 0.30}
    r = _make(monkeypatch, (0.97, 0.91)).check("how do i reverse a python list", "reverse a python list how")
    assert r.verdict == "SAFE" and r.score == pytest.approx(0.91)


def test_check_threshold_is_inclusive(monkeypatch):
    assert _make(monkeypatch, (0.8, 0.9), 0.8).check("a b", "a c").verdict == "SAFE"


def test_guard_runs_before_the_model_and_the_model_is_never_called(monkeypatch):
    v = object.__new__(NLIVerifier)
    v.pass_threshold = 0.1
    monkeypatch.setattr(NLIVerifier, "_predict_with_timeout", lambda self, a, b: pytest.fail("model must not run"))
    r = v.check("Is delhi the capital of india?", "Is delhi not the capital of india?")
    assert r.verdict == "UNSAFE" and r.score is None and r.detail["mismatch_type"] == "negation_mismatch"


def test_decode_and_modes():
    assert NLIVerifier._decode((0.5, 1)) == (0.5, 1.0)
    assert NLIVerifier.worker_mode == "nli" and ce.CrossEncoderVerifier.worker_mode == "score"
    assert ce.CrossEncoderVerifier._decode("0.25") == 0.25


class _FakeModel:
    """Stands in for sentence_transformers.CrossEncoder inside the worker."""
    log = []                      # every list of pairs the worker asked the model to score
    def __init__(self, name, max_length=512):
        self.model = types.SimpleNamespace(config=types.SimpleNamespace(id2label={0: "contradiction", 1: "entailment", 2: "neutral"}))

    def predict(self, pairs):
        _FakeModel.log.append(list(pairs))
        if len(pairs) == 2:      # NLI: one logit row per direction
            return [[0.0, 5.0, 0.0] if pairs[0][0] == "same" else [0.0, 0.0, 5.0], [0.0, 5.0, 0.0]]
        return [0.77]


def _run_worker(monkeypatch, mode, pair):
    monkeypatch.setattr(ce, "STCrossEncoder", _FakeModel)
    req, resp = queue.Queue(), queue.Queue()
    req.put((1, pair)); req.put(None)
    ce._worker_main("fake", req, resp, mode)
    return resp.get_nowait()


def test_worker_nli_mode_sends_both_directions_and_returns_entailment(monkeypatch):
    rid, kind, (fwd, bwd) = _run_worker(monkeypatch, "nli", ("same", "x"))
    assert (rid, kind) == (1, "score") and fwd > 0.98 and bwd > 0.98
    assert _FakeModel.log[-1] == [("same", "x"), ("x", "same")]          # premise/hypothesis swapped for the backward direction
    _, _, (fwd2, bwd2) = _run_worker(monkeypatch, "nli", ("other", "x"))
    assert fwd2 < 0.1 and bwd2 > 0.98


def test_worker_score_mode_is_unchanged(monkeypatch):
    assert _run_worker(monkeypatch, "score", ("a", "b")) == (1, "score", 0.77)


def test_default_model_depends_on_config(monkeypatch):
    seen = {}
    monkeypatch.setattr(ce.CrossEncoderVerifier, "__init__", lambda self, model_name=None, pass_threshold=None, timeout_ms=None: seen.update(model=model_name, thr=pass_threshold))
    import app.verifier.nli as nli
    monkeypatch.setattr(nli, "load_config", lambda: _Config("cross_encoder", "cross-encoder/stsb-TinyBERT-L-4"))
    NLIVerifier()
    assert seen["model"] == nli.DEFAULT_NLI_MODEL                       # a similarity model name must never be loaded as an NLI model
    monkeypatch.setattr(nli, "load_config", lambda: _Config("nli", "my/nli-model"))
    NLIVerifier()
    assert seen["model"] == "my/nli-model"


def test_zero_threshold_is_respected():
    # was `pass_threshold or config...`, which silently replaced an explicit 0.0 with the config value
    v = ce.CrossEncoderVerifier(pass_threshold=0.0)
    assert v.pass_threshold == 0.0
    v.close()
