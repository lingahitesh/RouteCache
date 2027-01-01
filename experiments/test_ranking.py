import numpy as np
import pytest

from experiments.ranking import (ENCODERS, fit_metric, matrix, order_features,
                                 pair_indices, prompt_features, query_groups, signature)


def test_query_groups_keep_transitive_neighbours_together():
    texts = ["apples", "bicycles", "copper", "dolphins"]
    vectors = np.array([[1., 0.], [.8, .6], [.28, .96], [-1., 0.]])
    count, groups = query_groups(texts, vectors)
    assert count == 2
    assert groups[0] == groups[1] == groups[2] != groups[3]


def test_metric_learns_from_training_differences_only():
    x = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.], [10., 10.]])
    pairs = (np.array([0, 2, 0, 1]), np.array([1, 3, 2, 3]), np.array([True, True, False, False]))
    w = fit_metric(x, pairs, .1, .5)
    assert np.linalg.norm(w[0]) > np.linalg.norm(w[1])
    x[-1] = [0, -100]
    w2 = fit_metric(x, pairs, .1, .5)
    np.testing.assert_allclose(w @ w.T, w2 @ w2.T)


def test_order_features_symmetric_and_sensitive_to_role_swap():
    first = "The flight goes from Rome to Mumbai ."
    second = "The flight goes from Mumbai to Rome ."
    assert order_features(first, second) == order_features(second, first)
    assert order_features(first, second) != order_features(first, first)


def test_features_do_not_depend_on_other_queries():
    query = "Find the fewest coins to pay 10 rupees."
    features = prompt_features([query, "Completely unrelated."])
    np.testing.assert_allclose(features[0], prompt_features([query])[0])


def test_reject_reordered_vectors(tmp_path):
    texts = ["hello", "hi"]
    np.savez(tmp_path / "router_mini.npz", signature=signature(texts),
             encoder=ENCODERS["mini"], vectors=np.eye(2))
    np.testing.assert_array_equal(matrix(tmp_path, "router", "mini", texts), np.eye(2))
    with pytest.raises(ValueError):
        matrix(tmp_path, "router", "mini", texts[::-1])


def test_direction_and_label_mapping():
    rows = [{"query_a": "Hello", "query_b": "Hi", "label": "equivalent"},
            {"query_a": "Hi", "query_b": "Bye", "label": "different"}]
    a, b, y = pair_indices(rows, {"Hi": 1, "Hello": 2, "Bye": 0})
    assert a.tolist() == [2, 1] and b.tolist() == [1, 0]
    assert y.tolist() == [True, False]
