import json
import random

import pytest

from app.tuning import pairs as P


def row(a, b, label): return {"question1": a, "question2": b, "is_duplicate": label}


def test_qqp_parsing_cleans_and_skips_junk():
    out = P.qqp_pairs([row("  How do I  learn Python? ", "How can I learn Python?", "1"), row("a", "A", "1"), row("x", "", "0"),
                       row("p", "q", "maybe"), row("What is AI?", "Define AI", "0")])
    assert [(p["query_a"], p["label"]) for p in out] == [("How do I learn Python?", "equivalent"), ("a", "equivalent"), ("What is AI?", "different")]
    assert all(p["source"] == "qqp" for p in out)


def test_paws_parsing():
    out = P.paws_pairs([{"sentence1": "A beats B.", "sentence2": "B beats A.", "label": "0"}, {"sentence1": "s", "sentence2": "t", "label": "1"}])
    assert [p["label"] for p in out] == ["different", "equivalent"] and out[0]["source"] == "paws"


def test_read_table_tsv_with_quotes_and_json(tmp_path):
    f = tmp_path / "q.tsv"
    f.write_text('id\tquestion1\tquestion2\tis_duplicate\n1\tWhat is "AI"?\tDefine "AI"\t1\n', encoding="utf-8")
    assert P.read_table(f)[0]["question1"] == 'What is "AI"?'                     # quotes in the data must survive (GLUE tsv is unquoted)
    j = tmp_path / "q.json"; j.write_text(json.dumps([{"a": 1}]), encoding="utf-8")
    assert P.read_table(j) == [{"a": 1}]


def test_dedupe_drops_repeats_and_contradictory_labels():
    ps = [{"query_a": "a", "query_b": "b", "label": "equivalent"}, {"query_a": "a", "query_b": "b", "label": "equivalent"},
          {"query_a": "c", "query_b": "d", "label": "equivalent"}, {"query_a": "c", "query_b": "d", "label": "different"}]
    out = P.dedupe(ps)
    assert len(out) == 1 and {out[0]["query_a"], out[0]["query_b"]} == {"a", "b"}


def _chain_pairs(n_chains=40, length=4, seed=1):
    rng = random.Random(seed)
    out = []
    for c in range(n_chains):                      # texts shared inside a chain, never across chains
        for i in range(length):
            out.append({"query_a": f"chain{c} q{i}", "query_b": f"chain{c} q{i+1}", "label": rng.choice(["equivalent", "different"])})
    return out


def test_split_never_shares_a_text_across_parts_and_keeps_every_pair():
    ps = _chain_pairs()
    parts = P.split_disjoint(ps, {"dev": 0.5, "test": 0.5}, seed=3)
    P.assert_disjoint(parts)
    assert sum(len(v) for v in parts.values()) == len(ps)
    assert 0.35 < len(parts["dev"]) / len(ps) < 0.65
    # Splitting individual rows would leak shared queries across the two sets.
    naive = {"dev": ps[::2], "test": ps[1::2]}
    with pytest.raises(AssertionError):
        P.assert_disjoint(naive)


def test_split_is_deterministic_and_seed_dependent():
    ps = _chain_pairs()
    a, b = P.split_disjoint(ps, {"dev": 0.5, "test": 0.5}, 7), P.split_disjoint(ps, {"dev": 0.5, "test": 0.5}, 7)
    assert a == b
    assert P.split_disjoint(ps, {"dev": 0.5, "test": 0.5}, 8) != a


def test_split_validates_fractions():
    with pytest.raises(ValueError):
        P.split_disjoint(_chain_pairs(), {"dev": 0.5, "test": 0.4})


def test_balanced_sample():
    ps = [{"query_a": f"p{i}", "query_b": f"q{i}", "label": "equivalent" if i % 10 == 0 else "different"} for i in range(500)]
    s = P.balanced_sample(ps, 40, 0.5, seed=1)
    assert len(s) == 40 and sum(p["label"] == "equivalent" for p in s) == 20
    short = P.balanced_sample(ps, 200, 0.5, seed=1)                          # only 50 positives exist: the rest is filled with negatives
    assert len(short) == 200 and sum(p["label"] == "equivalent" for p in short) == 50


def test_summarize():
    assert P.summarize([{"label": "equivalent", "source": "qqp"}, {"label": "different", "source": "qqp"}, {"label": "different", "source": "paws"}]) == {
        "total": 3, "by_source": {"qqp": {"equivalent": 1, "different": 1}, "paws": {"equivalent": 0, "different": 1}}}


def test_pairs_from_groups_counts_and_labels():
    g = [{"topic": "t", "same": ["a one", "a two", "a three"], "different": ["b one", "b two"]}]
    out = P.pairs_from_groups(g)
    assert len(out) == 3 + 6
    eq = [p for p in out if p["label"] == "equivalent"]
    assert len(eq) == 3 and all(p["query_a"].startswith("a") and p["query_b"].startswith("a") for p in eq)
    assert all(p["query_b"].startswith("b") for p in out if p["label"] == "different")        # "different" queries are never paired together
    assert {p["category"] for p in out} == {"t"}


def test_pairs_from_groups_ignores_blanks_and_identical_text():
    out = P.pairs_from_groups([{"same": ["x y", "X Y", " "], "different": ["z", ""]}])
    assert [(p["query_a"], p["query_b"], p["label"]) for p in out] == [
        ("x y", "X Y", "equivalent"), ("x y", "z", "different"), ("X Y", "z", "different")]
