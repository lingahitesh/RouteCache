import json
from collections import Counter
from itertools import combinations

import pytest

from scripts.contrast_study import ROOT, build, norm, operating_point, render


def test_validation_threshold_keeps_ties_and_never_refits_on_test():
    yes = dict(query_a="Where is the lake?", query_b="Locate the lake.", label="equivalent")
    no = dict(yes, label="different")
    assert operating_point([yes] * 132, [.95] * 132) is None
    validation = operating_point([yes] * 134 + [no], [.95] * 133 + [.90, .90])
    assert validation["cutoff"] == .95 and validation["accepted"] == 133
    heldout = operating_point([yes, no], [.9, .95], validation["cutoff"])
    assert heldout["accepted"] == heldout["wrong"] == 1


def test_contrast_splits_and_intent_labels():
    bank = json.loads((ROOT / "data/contrast_sets.json").read_text(encoding="utf8"))
    sets = build(bank)
    intents = {render(t, topic, side): side for f in bank for topic in f["topics"]
               for t in f["templates"] for side in (0, 1)}
    questions, groups, families = {}, {}, {}
    for split, count in [("train", 5376), ("validation", 1152), ("test", 1152)]:
        rows = sets[split]
        assert Counter(r["label"] for r in rows) == {"equivalent": count, "different": count}
        assert len({tuple(sorted([r["query_a"], r["query_b"]])) for r in rows}) == len(rows)
        questions[split] = {norm(r[key]) for r in rows for key in ("query_a", "query_b")}
        groups[split] = {(r["family"], r["topic"]) for r in rows}
        families[split] = {r["family"] for r in rows}
        for r in rows:
            assert (intents[r["query_a"]] == intents[r["query_b"]]) == (r["label"] == "equivalent")
            assert r["dataset_split"] == ("development" if split == "train" else "test")
    for a, b in combinations(sets, 2):
        assert not questions[a] & questions[b]
        assert not groups[a] & groups[b]
    assert len(families["test"] - families["train"] - families["validation"]) == 2
    assert len(families["validation"] - families["train"] - families["test"]) == 2
    with pytest.raises(ValueError, match="Repeated question"):
        build([bank[0], bank[0]])
