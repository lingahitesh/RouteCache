import types

from app.router.health import router_problem


def _router(trained=True, scores=None):
    it = iter(scores or [])
    return types.SimpleNamespace(_is_trained=trained, model_path="data/router_model_v2.pkl", predict=lambda f: next(it))


def test_missing_model_is_reported():
    assert "not loaded" in router_problem(_router(trained=False))
    assert "data/router_model_v2.pkl" in router_problem(_router(trained=False))


def test_constant_router_is_reported():
    msg = router_problem(_router(scores=[0.91, 0.92, 0.91, 0.90, 0.91, 0.92, 0.91, 0.90]))
    assert msg and "same score" in msg


def test_working_router_is_fine():
    assert router_problem(_router(scores=[0.05, 0.1, 0.1, 0.3, 0.5, 0.7, 0.85, 0.95])) is None


def test_crashing_router_is_reported():
    def boom(f): raise ValueError("bad shape")
    assert "self-check" in router_problem(types.SimpleNamespace(_is_trained=True, predict=boom))
