"""Offline checks for the paired MiniLM experiment."""
import json

import pytest

from experiments.live_embedding import save
from experiments.live_embedding_cases import workload
from experiments.live_embedding_scores import aggregate, candidate_ranking, ci, compatible, correct, key


def test_matched_workload():
    rows = workload()
    assert rows == workload()
    assert len(rows) == len({r["id"] for r in rows}) == 400
    assert len({key(r["query"]) for r in rows}) == 320
    for i in range(1, 81):
        group = {r["phase"]: r for r in rows if r["group"] == i}
        seed = group["seed"]
        assert seed["query"] == group["repeat"]["query"]
        for phase in ("near", "free", "repeat"):
            assert group[phase]["reference"] == seed["reference"]
            assert compatible(group[phase], seed)
            assert not compatible(group[phase], group["changed"])
        assert group["changed"]["reference"] != seed["reference"]
        assert not compatible(seed, dict(seed, group=i + 1))


@pytest.mark.parametrize("category,reference,answer,expected", [
    ("arithmetic", "2150", "2,150.00", True),
    ("arithmetic", "2150", "2150.5", False),
    ("python", "i", "'I'", False),
    ("spelling", "LAMP", "lamp", False),
    ("science", "He", "HE", False),
    ("geography", "Brasilia", "Bras\u00edlia", True),
    ("books", "JRR Tolkien", "J. R. R. Tolkien", True),
])
def test_reference_score(category, reference, answer, expected):
    assert correct(dict(category=category, reference=reference, answer=answer)) == expected


def test_answer_errors_distinct_from_bad_reuse():
    row = dict(hit=True, verified=True, correct=False, mismatch=False, guard=None,
               wall=10, cost=0)
    result = aggregate([row, dict(row, mismatch=True, correct=True),
                        dict(row, hit=False, verified=False, guard="blocked")])
    assert result["hits"] == result["verified_hits"] == 2
    assert result["wrong_answers_on_hits"] == result["mismatches"] == 1
    assert result["candidate_conflicts"] == 1
    assert ci([0.0] * 20) == [0.0, 0.0]


def test_existing_results_are_protected(tmp_path):
    target = tmp_path / "comparison.json"
    save(target, {"runs": 2})
    with pytest.raises(FileExistsError):
        save(target, {"runs": 0})
    assert json.loads(target.read_text()) == {"runs": 2}


def test_candidate_ranking_counts_ties_and_excludes_different_sources():
    original = workload()
    for r in original:
        r.update(source=f"seed_{r['group']:02}", sim=0.5)
    retrained = [dict(r, sim=0.1 if r["phase"] == "changed" else 0.9) for r in original]
    next(r for r in retrained if r["id"] == "near_01")["source"] = "seed_02"
    runs = dict(original=original, retrained=retrained)
    overall = candidate_ranking(runs)
    assert overall["n"] == 240
    assert overall["original"] == dict(compatible=160, auroc=0.5)
    assert overall["retrained"]["compatible"] == 159
    assert overall["retrained"]["auroc"] == pytest.approx(80.5 / 81)
    shared = candidate_ranking(runs, shared_only=True)
    assert shared["n"] == 239
    assert shared["retrained"]["auroc"] == 1
    assert shared["delta95"] == [0.5, 0.5]
