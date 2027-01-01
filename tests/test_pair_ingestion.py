import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import new_pairs_only as NP  # noqa: E402
import send_batch as SB  # noqa: E402
from app.risk.parity import candidate_conflict  # noqa: E402
from app.tuning.calibrate import PairFeatures, check_deployed  # noqa: E402


def pf(label, sim=0.9, score=None, conflict=None):
    return PairFeatures("a", "b", label, sim, conflict, score, "")


def test_pivot_table_vs_pivot_chart_is_stopped_but_same_noun_is_not():
    assert candidate_conflict("How do I make a pivot table in Excel?", "How do I make a pivot chart in Excel?") == "term_mismatch"
    assert candidate_conflict("How do I make a bar chart in Excel?", "How do I create a chart in Excel?") is None
    assert candidate_conflict("what is a table in SQL", "What is a table in SQL?") is None


def test_check_deployed_pass_fail_and_too_few():
    good = [pf(1, score=0.99999) for _ in range(300)]
    assert check_deployed(good, 0.8, 1.0, 0.9999, ceiling=0.02)["verdict"] == "PASS"
    bad = good + [pf(0, score=0.99999) for _ in range(30)]
    r = check_deployed(bad, 0.8, 1.0, 0.9999, ceiling=0.02)
    assert r["verdict"] == "FAIL" and r["wrong"] == 30 and len(r["wrong_pairs"]) == 30
    assert check_deployed(good[:5], 0.8, 1.0, 0.9999)["verdict"] == "TOO_FEW"


def test_check_deployed_respects_guard_and_pass_threshold():
    pairs = [pf(0, score=0.99999, conflict="number_mismatch")] * 50 + [pf(0, score=0.5)] * 50 + [pf(1, score=0.99999)] * 300
    r = check_deployed(pairs, 0.8, 1.0, 0.9999)
    assert r["served"] == 300 and r["wrong"] == 0 and r["guard_blocked_different"] == 50 and r["verdict"] == "PASS"


def test_new_pairs_only_preserves_case_and_order():
    old = [{"query_a": "What is X?", "query_b": "define  x", "label": "equivalent"}]
    new = [{"query_a": "Define X", "query_b": "what is x?", "label": "equivalent"},
           {"query_a": "fresh", "query_b": "pair", "label": "different"}]
    assert NP.new_only(old, new) == new


def test_batch2_is_well_formed_fresh_and_does_not_overlap_batch1():
    def load(name):
        return json.loads((ROOT / "data" / name).read_text(encoding="utf-8-sig"))
    k = lambda q: " ".join(q.lower().split())  # noqa: E731
    b1, b2 = load("traffic_batch_01.json"), load("traffic_batch_02.json")
    t2 = [q for g in b2 for q in SB.queries_of(g)]
    assert len(b2) == 30 and len(t2) == 210 and len({k(q) for q in t2}) == 210
    assert all(len(g["same"]) == 4 and len(g["different"]) == 2 for g in b2)
    assert not ({k(q) for q in t2} & {k(q) for g in b1 for q in SB.queries_of(g)})
