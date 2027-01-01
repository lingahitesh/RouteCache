import json
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.router_candidate import query_features
from experiments.router_collect import batch_votes, judge_batch, normalized
from experiments.router_refresh import check_label, topic_intervals, training_examples, training_weights


def test_both_orders_are_mapped_back_to_model_identity(tmp_path):
    pairs = [dict(id=k, query=k, small_answer="small", large_answer="large") for k in ("p", "q")]
    calls = []

    def reply(tier, messages, key):
        data = json.loads(messages[0]["content"].split("\n",1)[1])
        calls.append(data)
        # Always prefer the large model, regardless of display position.
        return SimpleNamespace(model_name="test", text=json.dumps(
            {r["id"]:"A" if r["A"]=="large" else "B" for r in data}))

    assert judge_batch(SimpleNamespace(out=tmp_path, call=reply),pairs)
    assert calls[0][0]["A"]!=calls[1][-1]["A"]
    for key in ("p","q"):
        row = json.loads((tmp_path/f"{key}.json").read_text())
        check_label(row)
        assert row["label"] == 1
        assert (row["judge_v1"],row["judge_v2"]) == ("B","A")


@pytest.mark.parametrize("bad", ['{"p":"B"}','{"q":"TIE","p":"C"}','{"p":"A","q":"A","r":"B"}'])
def test_reject_partial_unknown_or_extra_votes(bad):
    with pytest.raises(ValueError):
        batch_votes(bad, ["p","q"])


def test_disputed_training_weight_does_not_relabel():
    rows = [dict(judge_v1="TIE",judge_v2="A", label=1, secondary=v, source="fresh") for v in [0,1,None]]
    np.testing.assert_allclose(training_weights(rows,"agreement"),[.2,1.,.5])
    np.testing.assert_allclose(training_weights(rows,"uniform"),[1.,1.,1.])
    assert all(r["label"]==1 for r in rows)
    with pytest.raises(ValueError):
        check_label(dict(rows[0],label=0))


def test_candidate_features_are_query_only_and_batch_invariant():
    assert normalized(" Hello, World? ")==normalized("hello WORLD")
    q = "When is a Java map faster than a list?"
    for name, single in query_features([q]).items():
        np.testing.assert_allclose(single[0], query_features([q, "Why?"])[name][0])


def test_fractional_votes_never_include_validation_examples():
    rows = [dict(index=i,label=1,secondary=0) for i in range(3)]
    indices, labels, weights = training_examples(rows,[0,2],"soft")
    assert indices.tolist()==[0,2,0,2]
    assert labels.tolist()==[1,1,0,0]
    np.testing.assert_allclose(weights,[.65,.65,.35,.35])


def test_paired_bootstrap_preserves_identical_predictions():
    y = np.array([0,1,0,1])
    scores = dict.fromkeys(["serving","original_only","candidate"], y.astype(float))
    ci = topic_intervals(y, scores, np.array(["a","a","b","b"]), n=10)
    assert ci["candidate"] == [1.,1.]
    assert ci["gain_vs_serving"] == [0.,0.]
