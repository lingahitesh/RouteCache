import pickle
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from app.errors import RouterUnavailableError, VerifierUnavailableError
from app.router.features import RouterFeatures
from app.router import lightgbm as lgb_router
from app.tuning.tuner import make_canary
from app.verifier.cross_encoder import CrossEncoderVerifier
from app.verifier.nli import NLIVerifier


def worker_result(cls, value):
    verifier = object.__new__(cls)
    verifier.timeout_seconds = 10
    verifier.pass_threshold = .9
    verifier._lock = threading.Lock()
    verifier._process = SimpleNamespace(is_alive=lambda: True)
    verifier._request_id = 0
    verifier._ready = False
    verifier._requests = SimpleNamespace(put=lambda item, timeout: None)
    verifier._responses = SimpleNamespace(get=lambda timeout: (1, "score", value))
    verifier.stopped = False
    def stop():
        verifier._ready = False
        verifier.stopped = True
    verifier._stop_worker = stop
    return verifier


def test_nli_scores_pass_through_shared_worker_and_readiness():
    verifier = worker_result(NLIVerifier, (.98, .91))
    result = verifier.check("what is a car", "what is a vehicle")
    assert result.verdict == "SAFE" and result.score == .91
    assert verifier.ready and not verifier.stopped
    assert verifier._lock.acquire(blocking=False)
    verifier._lock.release()


@pytest.mark.parametrize("value", [(.1,), (.1, .2, .3), (float("nan"), .5), (.9, float("inf")),
                                  (-.1, .8), (.9, 1.1), "01", {"forward": .9, "backward": .9}])
def test_invalid_nli_results_reset_worker_and_fail_closed(value):
    verifier = worker_result(NLIVerifier, value)
    with pytest.raises(VerifierUnavailableError, match="invalid|nonfinite"):
        verifier._predict_with_timeout("a", "b")
    assert verifier.stopped and not verifier.ready
    assert verifier._lock.acquire(blocking=False)
    verifier._lock.release()


def test_scalar_worker_behavior_is_preserved():
    verifier = worker_result(CrossEncoderVerifier, .95)
    assert verifier._predict_with_timeout("a", "b") == .95
    assert verifier.ready
    invalid = worker_result(CrossEncoderVerifier, float("nan"))
    with pytest.raises(VerifierUnavailableError):
        invalid._predict_with_timeout("a", "b")
    assert invalid.stopped


def test_canary_requires_verification_for_nonidentical_similarity_one():
    pairs = [{"query_a": "a", "query_b": "b", "label": "different"}]
    canary = make_canary(pairs, lambda query: [1.0], lambda a, b: False)
    assert canary(.82, 1.0) == {"served": 0, "wrong": 0, "wrong_rate": 0.0}


def test_canary_exact_normalized_repeat_can_skip_verification():
    pairs = [{"query_a": " what is a car? ", "query_b": "what is a car?", "label": "equivalent"}]
    assert make_canary(pairs, lambda query: [1.0], lambda a, b: False)(.82, 1)["served"] == 1


def test_canary_guard_blocks_case_difference_even_if_verifier_would_accept():
    pairs = [{"query_a": "Is q uppercase?", "query_b": "Is Q uppercase?", "label": "different"}]
    canary = make_canary(pairs, lambda query: [1.0], lambda a, b: pytest.fail("Guard should reject first"))
    assert canary(.82, 1)["served"] == 0


def test_canary_rejects_non_boolean_verdicts():
    pairs = [{"query_a": "a", "query_b": "b", "label": "different"}]
    with pytest.raises(ValueError, match="boolean"):
        make_canary(pairs, lambda query: [1.0], lambda a, b: "UNSAFE")


def test_lightgbm_real_training_save_load_roundtrip(tmp_path, monkeypatch):
    pytest.importorskip("lightgbm")
    monkeypatch.setattr(lgb_router, "ROOT", tmp_path)
    rng = np.random.default_rng(42)
    X = rng.normal(size=(120, 7))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    router = lgb_router.LightGBMRouter(model_path="optional.pkl")
    report = router.train(X, y)
    features = RouterFeatures("q", 10, 4, False, False, .1, 0, 1)
    score = router.predict(features)
    assert 0 <= score <= 1 and report["n_features"] == 7
    router.save()
    restored = lgb_router.LightGBMRouter(model_path="optional.pkl")
    restored.load()
    assert restored.predict(features) == pytest.approx(score)
    before = (tmp_path / "optional.pkl").read_bytes()
    with pytest.raises(FileExistsError):
        router.save()
    assert (tmp_path / "optional.pkl").read_bytes() == before


def test_lightgbm_refuses_wrong_artifact_and_external_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(lgb_router, "ROOT", tmp_path)
    (tmp_path / "wrong.pkl").write_bytes(pickle.dumps({"format": "embedding_router_v1"}))
    router = lgb_router.LightGBMRouter(model_path="wrong.pkl")
    with pytest.raises(RouterUnavailableError, match="Unable to load"):
        router.load()
    assert not router._is_trained
    with pytest.raises(RouterUnavailableError, match="project-local"):
        lgb_router.LightGBMRouter(model_path="../outside.pkl").load()


def test_lightgbm_rejects_invalid_training_and_untrained_prediction():
    router = lgb_router.LightGBMRouter()
    with pytest.raises(ValueError, match="seven"):
        router.train(np.ones((10, 6)), np.arange(10) % 2)
    with pytest.raises(ValueError, match="Both binary"):
        router.train(np.ones((10, 7)), np.zeros(10))
    with pytest.raises(RouterUnavailableError, match="not trained"):
        router.predict(None)


def test_lightgbm_factory_is_available_without_changing_selection(tmp_path, monkeypatch):
    import app.router as factory
    config = SimpleNamespace(router=SimpleNamespace(model="lightgbm", model_path="missing.pkl", threshold=.25))
    monkeypatch.setattr(factory, "load_config", lambda: config)
    monkeypatch.setattr(lgb_router, "load_config", lambda: config)
    monkeypatch.setattr(lgb_router, "ROOT", tmp_path)
    router = factory.create_router()
    assert isinstance(router, lgb_router.LightGBMRouter)
    assert not router._is_trained
