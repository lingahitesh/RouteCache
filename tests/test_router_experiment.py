import json

import numpy as np
import pytest

from app.tuning import router_experiment as R

rng = np.random.default_rng(0)
N = 240


def make_rows(label_fn):
    y = np.array([1 if label_fn(i) else 0 for i in range(N)])
    rows = [{"query": f"q{i}", "label": int(y[i]), "small_chars": 1000, "large_chars": 1000} for i in range(N)]
    return rows, y


def test_embedding_signal_is_found_when_handcrafted_features_are_blind():
    rows, y = make_rows(lambda i: i % 4 == 0)
    direction = rng.normal(size=32)
    E = rng.normal(size=(N, 32)) + np.outer(y * 2 - 1, direction) * 0.8      # the label lives in the embedding
    H = rng.normal(size=(N, 7))                                              # handcrafted features carry nothing
    res = R.compare(rows, lambda qs: E, handcrafted=lambda qs: H, repeats=2)
    by = {r["name"]: r for r in res["results"]}
    assert by["embedding (C=0.1)"]["auroc"] > 0.85
    assert 0.40 < by["handcrafted (7 features, current)"]["auroc"] < 0.62
    assert res["best"]["name"].startswith(("embedding", "handcrafted + embedding")) and res["verdict"] == "good"


def test_a_pure_length_effect_is_found_in_the_handcrafted_features():
    rows, y = make_rows(lambda i: i % 4 == 0)
    H = rng.normal(size=(N, 7)); H[:, 0] = np.where(y == 1, 300, 100) + rng.normal(scale=40, size=N)
    E = rng.normal(size=(N, 16))
    res = R.compare(rows, lambda qs: E, handcrafted=lambda qs: H, repeats=2)
    by = {r["name"]: r for r in res["results"]}
    assert by["length only"]["auroc"] > 0.9 and by["handcrafted (7 features, current)"]["auroc"] > 0.9
    assert by["embedding (C=0.1)"]["auroc"] < 0.62


def test_no_signal_gives_the_no_router_verdict_and_says_so():
    rows, y = make_rows(lambda i: i % 4 == 0)
    res = R.compare(rows, lambda qs: rng.normal(size=(N, 16)), handcrafted=lambda qs: rng.normal(size=(N, 7)), repeats=2)
    assert res["verdict"] == "none" and "Do not deploy a trained router" in R.format_comparison(res)


def test_length_ratio_diagnostic_flags_labels_that_follow_answer_length():
    rows, y = make_rows(lambda i: i % 4 == 0)
    for r in rows:
        r["large_chars"] = 3000 if r["label"] else 1000
    res = R.compare(rows, lambda qs: rng.normal(size=(N, 8)), handcrafted=lambda qs: rng.normal(size=(N, 7)), repeats=1)
    assert res["length_ratio_auroc"] == 1.0 and "rewarding the longer answer" in R.format_comparison(res)


def test_too_few_positives_is_a_clear_error():
    y = np.array([0] * 40 + [1] * 3)
    with pytest.raises(ValueError, match="at least 5"):
        R.cv_auroc(rng.normal(size=(43, 4)), y)


def test_load_labels_keeps_labelled_rows_once(tmp_path):
    p = tmp_path / "l.json"
    p.write_text(json.dumps([{"query": "a", "label": 0}, {"query": "a", "label": 1}, {"query": "b", "label": None}, {"query": "c", "label": 1}]), encoding="utf-8")
    assert {r["query"]: r["label"] for r in R.load_labels(p)} == {"a": 1, "c": 1}


def test_handcrafted_matrix_matches_the_routers_own_features():
    from app.risk.risk import extract
    from app.router.features import extract_router_features
    q = "Explain why this design fails: SELECT * FROM t"
    assert np.allclose(R.handcrafted_matrix([q])[0], extract_router_features(q, extract(q)).to_vector())
