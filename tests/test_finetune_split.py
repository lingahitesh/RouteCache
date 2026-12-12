import json

import pytest

from app.tuning import diagnose as D
from app.tuning import finetune as F


def make_pairs(groups=30):
    pairs = []
    for g in range(groups):
        same = [f"g{g} how do I reverse a list {k}" for k in range(3)]
        diff = [f"g{g} how do I sort a list {k}" for k in range(3)]
        for i in range(3):
            for j in range(i + 1, 3):
                pairs.append({"query_a": same[i], "query_b": same[j], "label": "equivalent", "category": f"g{g}"})
        for s in same:
            for d in diff:
                pairs.append({"query_a": s, "query_b": d, "label": "different", "category": f"g{g}"})
    return pairs


def texts(ps):
    return {q for p in ps for q in (p["query_a"], p["query_b"])}


def test_split_never_shares_a_query_text_and_covers_everything():
    pairs = make_pairs()
    train, test = F.split_by_group(pairs, 0.25, seed=1)
    assert not (texts(train) & texts(test)) and len(train) + len(test) == len(pairs)
    assert 0.2 * len(pairs) <= len(test) <= 0.35 * len(pairs)


def test_split_is_deterministic_and_seed_dependent():
    pairs = make_pairs()
    a = F.split_by_group(pairs, 0.25, seed=1)
    assert a == F.split_by_group(pairs, 0.25, seed=1)
    assert a[1] != F.split_by_group(pairs, 0.25, seed=2)[1]


def test_pairs_linked_by_a_shared_query_stay_together_across_groups():
    pairs = make_pairs(6)
    pairs.append({"query_a": "g0 how do I reverse a list 0", "query_b": "g5 how do I sort a list 1", "label": "different"})   # bridges two groups
    comps = F.components(pairs)
    bridged = [c for c in comps if any(pairs[i]["category"] == "g0" for i in c if "category" in pairs[i]) and any(pairs[i].get("category") == "g5" for i in c)]
    assert len(bridged) == 1


def test_training_examples_are_symmetric_and_deduplicated():
    pairs = [{"query_a": "a", "query_b": "b", "label": "equivalent"}, {"query_a": "b", "query_b": "a", "label": "equivalent"},
             {"query_a": "a", "query_b": "c", "label": "different"}]
    ex = F.training_examples(pairs)
    assert sorted(ex) == sorted([("a", "b", 1.0), ("b", "a", 1.0), ("a", "c", 0.0), ("c", "a", 0.0)])


def test_held_out_set_is_refused(tmp_path):
    p = tmp_path / "eval" / "stress_sets"; p.mkdir(parents=True); f = p / "x.json"; f.write_text("[]")
    with pytest.raises(SystemExit):
        F.load_pairs(f)


def test_load_pairs_keeps_only_labelled_rows(tmp_path):
    f = tmp_path / "p.json"
    f.write_text(json.dumps([{"query_a": "a", "query_b": "b", "label": "equivalent"}, {"query_a": "a", "query_b": "b", "label": "?"},
                             {"query_a": "", "query_b": "b", "label": "different"}]), encoding="utf-8")
    assert len(F.load_pairs(f)) == 1


def test_guard_report_counts_false_blocks_and_misses():
    pairs = [{"query_a": "Is it safe?", "query_b": "Is it not safe?", "label": "different"},
             {"query_a": "first five items", "query_b": "first 5 items", "label": "equivalent"},
             {"query_a": "first 5 items", "query_b": "first 6 items", "label": "equivalent"},        # a false block
             {"query_a": "who beat whom", "query_b": "whom beat who", "label": "different"}]
    rep = D.guard_report(pairs)
    assert rep["stopped_different"] == 1 and len(rep["false_blocks"]["number_mismatch"]) == 1 and len(rep["missed"]) == 1
    assert "wrongly stops 1/2" in D.format_guard_report(rep)


def test_wrong_served_lists_only_guard_passing_different_pairs_above_threshold():
    pairs = [{"query_a": "undo my commit", "query_b": "undo my push", "label": "different", "category": "git"},
             {"query_a": "undo my commit", "query_b": "revert my commit", "label": "equivalent", "category": "git"},
             {"query_a": "is it safe", "query_b": "is it not safe", "label": "different", "category": "neg"}]
    rows = D.wrong_served(pairs, lambda a, b: 0.95, 0.9)
    assert [r["query_b"] for r in rows] == ["undo my push"]            # equivalent and guard-blocked pairs excluded
    assert D.wrong_served(pairs, lambda a, b: 0.5, 0.9) == []
    assert "1 different pairs" in D.format_wrong_served(rows)
