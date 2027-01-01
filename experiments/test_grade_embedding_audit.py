import hashlib
import json

import pytest
from experiments.grade_embedding_audit import reconcile, metrics, rate


def test_project_wrong_hit_definition_and_bounds():
    rows = [dict(label="equivalent", source=1000+i, answer_level_verdict=v) for i, v in enumerate(
        ["correct"]*287 + ["insufficient"]*10 + ["wrong"]*3)]
    rows[0]["source"] = 312
    report = metrics(rows)
    assert report["answer_failure"]["errors"] == 13
    assert report["event_sensitivity"]["errors"] == 14
    assert report["mismatch"]["errors"] == 0
    assert report["answer_failure"]["interval95"] == pytest.approx([.025496448, .072717466])
    assert report["answer_failure"]["upper95"] == pytest.approx(.067094487)
    assert rate(0, 300)["upper95"] == pytest.approx(.008939449)


def test_review_matches_export_and_preserves_user_verdicts():
    index = {"M001":dict(source=0, group=0, kind="near")}
    groups = [dict(seed="Seed", near="Probe")]
    blank = dict(review_id="M001", query_a="Probe", query_b="Seed", cached_answer="9\u202fam",
                 label=None, answer_level_verdict=None, notes="")
    expected = hashlib.sha256(json.dumps([blank], indent=2, ensure_ascii=False).encode()).hexdigest()
    row = dict(blank, cached_answer="9 am", label="equivalent", answer_level_verdict="correct", notes="draft")
    args = (index, groups, {0:blank["cached_answer"]}, expected)
    joined, changed = reconcile([row], *args)
    assert changed == ["M001"]
    assert joined["M001"]["notes"] == "draft"
    assert joined["M001"]["answer_level_verdict"] == "correct"
    for bad in ([row, row], [], [dict(row, cached_answer="8 am")], [dict(row, query_b="Another")],
                [dict(row, label=None)], [dict(row, answer_level_verdict="unknown")]):
        with pytest.raises(ValueError):
            reconcile(bad, *args)
