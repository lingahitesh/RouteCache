import hashlib
import json

import pytest

from experiments.grade_historical import run, validate_queue


def export():
    original = [
        dict(id="A001", query="When?", reference="9 am", answer="9\u202fam", correct=None, notes=""),
        dict(id="P001", query_a="Who?", query_b="Why?", human_label=None, notes=""),
        dict(id="K001", seed="a", same="b", different="c", reference_seed="1",
             reference_different="2", human_approved=None, notes=""),
    ]
    text = json.dumps(original, ensure_ascii=False, indent=2).replace("\n", "\r\n")
    rows = [dict(original[0], answer="9 am", correct=True), dict(original[1], human_label="different"),
            dict(original[2], human_approved=False, notes="Check key")]
    return rows, {r["id"]: r for r in original}, hashlib.sha256(text.encode()).hexdigest()


def test_reordered_labels_and_spacing_keep_original_answers():
    rows, blank, digest = export()
    result, spaces = validate_queue(rows[::-1], blank, digest)
    assert result["K001"]["human_approved"] is False
    assert spaces == ["A001"]
    assert blank["A001"]["answer"] == "9\u202fam"


@pytest.mark.parametrize("index,field,value", [
    (0, "correct", 1), (0, "answer", "10 am"), (1, "human_label", None),
    (1, "query_b", "Who?"), (2, "reference_seed", "2"), (2, "human_approved", "true"),
])
def test_reject_changed_prompts_and_invalid_grades(index, field, value):
    rows, blank, digest = export()
    rows[index][field] = value
    with pytest.raises(ValueError):
        validate_queue(rows, blank, digest)


def test_refuse_missing_duplicate_or_unverified_labels():
    rows, blank, digest = export()
    for bad in [rows[1:], rows + rows[:1]]:
        with pytest.raises(ValueError):
            validate_queue(bad, blank, digest)
    with pytest.raises(ValueError):
        validate_queue(rows, blank, "unknown")


def test_existing_outputs_are_protected(tmp_path):
    target = tmp_path / "summary.json"
    target.write_text("original")
    with pytest.raises(ValueError, match="new output"):
        run(tmp_path)
    assert target.read_text() == "original"
