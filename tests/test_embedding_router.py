import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from app.errors import RouterUnavailableError
from app.router import embedding_router as ER
from app.router.health import router_problem
from app.tuning import router_experiment as R

rng = np.random.default_rng(3)
D = 48


def data(n=300):
    y = (np.arange(n) % 3 == 0).astype(int)
    direction = rng.normal(size=D)
    E = rng.normal(size=(n, D)) + np.outer(y * 2 - 1, direction) * 0.5
    return E, y


@pytest.fixture
def router(tmp_path, monkeypatch):
    E, y = data()
    table = {f"q{i}": E[i] for i in range(len(y))}
    r = ER.EmbeddingRouter(embed=lambda q: table[q])
    r.model_path = str(tmp_path / "r.pkl")
    monkeypatch.setattr(ER, "__file__", str(tmp_path / "app" / "router" / "embedding_router.py"))
    r.train(E, y, 0.01)
    return r, E, y


def feat(i):
    return SimpleNamespace(raw_query=f"q{i}")


def test_predicts_higher_for_hard_queries(router):
    r, E, y = router
    p = np.array([r.predict(feat(i)) for i in range(len(y))])
    assert p[y == 1].mean() > p[y == 0].mean() + 0.15 and ((0 <= p) & (p <= 1)).all()


def test_untrained_router_raises_the_typed_error():
    with pytest.raises(RouterUnavailableError):
        ER.EmbeddingRouter(embed=lambda q: np.zeros(D)).predict(feat(0))


def test_embedding_failure_becomes_router_unavailable(router):
    r, *_ = router
    r._embed = lambda q: (_ for _ in ()).throw(RuntimeError("boom"))
    with pytest.raises(RouterUnavailableError):
        r.predict(feat(0))


def test_save_load_roundtrip_and_model_mismatch_is_refused(router):
    r, E, y = router
    r.save()
    loaded = ER.EmbeddingRouter(embed=r._embed)
    loaded.model_path = r.model_path
    loaded.load()
    assert abs(loaded.predict(feat(1)) - r.predict(feat(1))) < 1e-9
    blob = pickle.load(open(r.model_path, "rb")); blob["embedding_model"] = "other-model"
    pickle.dump(blob, open(r.model_path, "wb"))
    with pytest.raises(RouterUnavailableError, match="Retrain"):
        loaded.load()


def test_old_logistic_router_file_is_refused(tmp_path, monkeypatch):
    from sklearn.linear_model import LogisticRegression
    r = ER.EmbeddingRouter(embed=lambda q: np.zeros(D))
    r.model_path = str(tmp_path / "old.pkl")
    pickle.dump(LogisticRegression(), open(r.model_path, "wb"))
    monkeypatch.setattr(ER, "__file__", str(tmp_path / "app" / "router" / "embedding_router.py"))
    with pytest.raises(RouterUnavailableError, match="not an embedding router"):
        r.load()


def test_health_check_works_with_the_embedding_router(router):
    r, E, y = router
    hard, easy = E[y == 1].mean(0), E[y == 0].mean(0)
    r._embed = lambda q: hard if len(q) > 40 else easy      # the probe queries: short = easy, long = hard
    assert router_problem(r) is None
    r._embed = lambda q: easy                                  # a router that sees every query the same is flagged
    assert "nearly the same score" in router_problem(r)


def test_choose_C_returns_the_best_scoring_value_of_the_grid():
    n = 120
    y = (np.arange(n) % 4 == 0).astype(int)
    E = np.random.default_rng(5).normal(size=(n, 200)); E[:, 0] += y * 1.5
    grid = (0.001, 0.01, 1.0)
    C, res = R.choose_C(E, y, grid=grid, repeats=2)
    scores = {c: R.cv_auroc(E, y, c, repeats=2)["auroc"] for c in grid}
    assert C == max(scores, key=scores.get) and res["auroc"] == scores[C] > 0.6


def test_operating_points_are_consistent():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1]); p = np.array([.1, .1, .2, .6, .1, .3, .7, .9])
    rows = {r["threshold"]: r for r in R.operating_points(y, p, thresholds=(0.25, 0.5))}
    assert rows[0.25]["sent_small"] == 4 / 8 and rows[0.25]["large_needed_sent_small"] == 1 / 4 and rows[0.25]["small_ok_sent_small"] == 3 / 4
    assert "threshold" in R.format_operating_points(list(rows.values()))


def test_oof_probabilities_are_honest_on_noise():
    y = (np.arange(200) % 4 == 0).astype(int)
    p = R.oof_probabilities(rng.normal(size=(200, 20)), y, 0.01)
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(y, p) < 0.65


def test_relative_model_path_means_project_root_not_current_directory(tmp_path, monkeypatch):
    r = ER.EmbeddingRouter(embed=lambda q: np.zeros(D))
    r.model_path = "data/some_router_for_test.pkl"
    monkeypatch.chdir(tmp_path)                       # e.g. the script was started from scripts/
    assert r._path() == ER._project_root() / "data" / "some_router_for_test.pkl"
    assert tmp_path not in r._path().parents
