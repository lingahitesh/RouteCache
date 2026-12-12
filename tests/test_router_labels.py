"""The judge prompt, verdict parsing and label rule that decide what the router learns from."""
import pytest

from app.router import labels as L


@pytest.mark.parametrize("raw,expected", [
    ("A", "A"), ("**B**", "B"), ("tie", "TIE"), ("ANSWER A", "A"), ("The answer is A.", "A"), ("A or B", None),
    ("**A** (Answer A is incomplete and cuts off mid-sentence under section 2, making it unusable).", None),   # explanation contradicts the verdict
    ("", None), (None, None),
])
def test_parse_verdict(raw, expected):
    assert L.parse_verdict(raw) == expected


@pytest.mark.parametrize("first,second,expected", [
    ("B", "A", 1),                                    # large wins in both orders: the only evidence it was needed
    ("A", "B", 0), ("TIE", "TIE", 0), ("A", "TIE", 0), ("TIE", "B", 0),
    ("A", "A", 0), ("B", "B", 0),                     # verdict follows the position: indistinguishable -> small is enough
    ("B", "TIE", 1), ("TIE", "A", 1),                 # leans large, never leans small: the mirror of ("A","TIE") -> 0
    (None, "A", None), ("A", None, None),
])
def test_resolve_label(first, second, expected):
    assert L.resolve_label(first, second) == expected


def test_position_bias_on_an_easy_question_no_longer_throws_the_query_away():
    # the real failure: easy questions got position-following verdicts and were skipped, leaving only "large needed" rows
    assert L.resolve_label(L.parse_verdict("A"), L.parse_verdict("A")) == 0


def test_prompt_formats_and_tells_the_judge_what_matters():
    text = L.JUDGE_PROMPT.format(question="Q?", answer_a="one", answer_b="two")
    assert "Q?" in text and "one" in text and "two" in text
    assert "Do NOT prefer an answer because it is longer" in text and "reply TIE" in text and "exactly one token" in text


def test_merge_keeps_current_version_replaces_by_query_and_drops_older_versions():
    old_version = {"query": "old", "label": 1}                                       # no label_version: from the earlier prompt
    keep = {"query": "keep", "label": 0, "label_version": L.LABEL_VERSION}
    redo_old = {"query": "redo", "label": 1, "label_version": L.LABEL_VERSION}
    redo_new = {"query": "redo", "label": 0, "label_version": L.LABEL_VERSION}
    fresh = {"query": "fresh", "label": 1, "label_version": L.LABEL_VERSION}
    merged = L.merge_results([old_version, keep, redo_old], [redo_new, fresh])
    assert {r["query"]: r["label"] for r in merged} == {"keep": 0, "redo": 0, "fresh": 1}
    assert L.merge_results([old_version], []) == []


def test_label_answers_are_asked_to_be_concise_so_hard_queries_are_not_cut_off():
    assert "350 words" in L.ANSWER_STYLE_PROMPT and L.LABEL_VERSION >= 4


def test_trainable_needs_both_kinds_and_says_which_is_missing():
    ok, why = L.trainable(86, 3)
    assert not ok and "only 3 labelled 'large needed'" in why and "was not touched" in why
    ok, why = L.trainable(2, 80)
    assert not ok and "small is enough" in why
    assert L.trainable(40, 12) == (True, "")
    assert not L.trainable(9, 50)[0] and L.trainable(9, 50, min_per_class=5)[0]


def test_unresolved_reason_names_the_cause():
    assert "not a single A, B or TIE" in L.unresolved_reason(None, "A")
    assert "first order A, second order TIE" in L.unresolved_reason("A", "TIE")
