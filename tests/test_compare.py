import pytest

from app.tuning import compare as C


def pairs(n_eq=60, n_diff=60):
    ps = [{"query_a": f"how do i reset password {i}", "query_b": f"steps to reset my password {i}", "label": "equivalent"} for i in range(n_eq)]
    ps += [{"query_a": f"what is the capital of France {i}", "query_b": f"what is the population of France {i}", "label": "different"} for i in range(n_diff)]
    return ps


def oracle(a, b):  return 0.95 if "password" in a else 0.2
def blind(a, b):   return 0.5
def noisy(a, b):                                   # right most of the time, but a few wrong pairs score high -> cannot be certified at 2%
    return 0.95 if "password" in a or int(a.split()[-1]) % 3 == 0 else 0.2


def test_percentile():
    assert C.percentile([1, 2, 3, 4], 0.5) == 2 and C.percentile([1, 2, 3, 4], 0.95) == 4 and C.percentile([], 0.5) is None


def test_parse_spec():
    assert C.parse_spec("nli:foo/bar") == ("nli", "foo/bar")
    assert C.parse_spec("cross_encoder") == ("cross_encoder", None)
    with pytest.raises(ValueError):
        C.parse_spec("bert:x")


def test_ranking_prefers_certifiable_and_better_verifier():
    rows = C.compare(pairs(), {"blind": blind, "oracle": oracle, "noisy": noisy}, ceiling=0.05, min_served=20)
    assert [r["name"] for r in rows][0] == "oracle"
    assert rows[0]["auroc"] == 1.0 and rows[0]["operating_point"]["hit_rate"] == 1.0
    by = {r["name"]: r for r in rows}
    assert by["blind"]["auroc"] == 0.5 and by["blind"]["operating_point"] is None
    assert by["noisy"]["operating_point"] is None and by["noisy"]["auroc"] < 1.0
    assert rows[-1]["operating_point"] is None


def test_guard_blocked_pairs_are_never_scored():
    calls = []
    ps = pairs(30, 30) + [{"query_a": "is it 5 pm", "query_b": "is it 7 pm", "label": "different"}]
    C.compare(ps, {"o": lambda a, b: calls.append((a, b)) or 0.9}, min_served=5)
    assert ("is it 5 pm", "is it 7 pm") not in calls and len(calls) == 60


def test_latency_recorded_and_report_formats():
    rows = C.compare(pairs(), {"oracle": oracle}, ceiling=0.05)
    assert rows[0]["p50_ms"] is not None and rows[0]["p95_ms"] >= rows[0]["p50_ms"]
    text = C.format_comparison(C.compare(pairs(), {"oracle": oracle, "blind": blind}, ceiling=0.05), 0.05)
    assert "Best certifiable: oracle" in text and "none" in text
    assert "No verifier could be certified" in C.format_comparison(C.compare(pairs(), {"blind": blind}, ceiling=0.05), 0.05)
