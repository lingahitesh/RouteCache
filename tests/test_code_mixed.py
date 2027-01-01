import ast
from collections import Counter, defaultdict
import json
import re
import subprocess
import sys

import pytest

from eval.stress_sets.code_mixed import build_code_mixed_set, generate_code_mixed_pairs


def english_side(row):
    suffix = "a" if row["language_direction"] == "en-hi_en" else "b"
    return row[f"query_{suffix}"], row[f"reference_{suffix}"]


def test_coverage_labels_directions_and_unique_pairs():
    pairs = generate_code_mixed_pairs()
    assert len(pairs) == 240
    assert Counter(p["label"] for p in pairs) == {"equivalent": 120, "non_equivalent": 120}
    assert len({p["family"] for p in pairs}) == 24
    assert len({p["domain"] for p in pairs}) >= 10
    assert set(Counter(p["family"] for p in pairs).values()) == {10}
    assert len({p["id"] for p in pairs}) == len(pairs)
    assert len({tuple(sorted((p["query_a"], p["query_b"]))) for p in pairs}) == len(pairs)
    assert Counter(p["difficulty"] for p in pairs)["hard"] == 10
    for label in ("equivalent", "non_equivalent"):
        assert Counter(p["language_direction"] for p in pairs if p["label"] == label) == {
            "hi_en-en": 60, "en-hi_en": 60}


def test_groups_references_and_review_status_are_explicit():
    groups = defaultdict(list)
    for row in generate_code_mixed_pairs():
        groups[row["group_id"]].append(row)
        assert row["review_status"] == "human_review_pending"
        assert row["source"] == "synthetic_hinglish_templates"
        assert row["query_a"].strip() and row["query_b"].strip()
        assert row["reference_a"].strip() and row["reference_b"].strip()
        equivalent = row["label"] == "equivalent"
        assert (row["reference_a"] == row["reference_b"]) == equivalent
        assert row["expected_answer_differs"] is not equivalent
    assert len(groups) == 120
    for pair in groups.values():
        assert len(pair) == 2
        assert len({row["family"] for row in pair}) == 1
        suffix = "a" if pair[0]["language_direction"] == "hi_en-en" else "b"
        assert pair[0][f"query_{suffix}"] == pair[1][f"query_{suffix}"]


def test_seeds_change_order_only_and_calls_return_fresh_records():
    first = generate_code_mixed_pairs(42)
    assert first == generate_code_mixed_pairs(42)
    second = generate_code_mixed_pairs(7)
    assert first != second
    assert sorted(first, key=lambda p: p["id"]) == sorted(second, key=lambda p: p["id"])
    first[0]["label"] = "changed"
    assert all(p["label"] != "changed" for p in generate_code_mixed_pairs())


@pytest.mark.parametrize("seed", [True, "42", None, 1.5])
def test_invalid_seed_rejected(seed):
    with pytest.raises(ValueError, match="integer"):
        generate_code_mixed_pairs(seed)


def test_references_match_arithmetic_and_literal_tasks():
    checked = Counter()
    for row in generate_code_mixed_pairs():
        query, answer = english_side(row)
        family = row["family"]
        if family == "shopping_total":
            count, price = map(int, re.search(r"buys (\d+) notebooks at Rs (\d+)", query).groups())
            assert int(answer) == count * price
        elif family == "discount":
            price, percent = map(int, re.search(r"costs Rs (\d+) before a (\d+) percent", query).groups())
            assert int(answer) == price - price * percent // 100
        elif family == "python_index":
            values = ast.literal_eval(re.search(r"xs = (\[.*?\])", query).group(1))
            index = int(re.search(r"xs\[(\d+)\]", query).group(1))
            assert int(answer) == values[index]
        elif family == "python_slice":
            values = ast.literal_eval(re.search(r"xs = (\[.*?\])", query).group(1))
            lo, hi = map(int, re.search(r"xs\[(\d+):(\d+)\]", query).groups())
            assert ast.literal_eval(answer) == values[lo:hi]
        elif family == "string_length":
            assert int(answer) == len(re.search(r"literal text '([^']*)'", query).group(1))
        elif family == "literal_case":
            letter = re.search(r"character '(.)'", query).group(1)
            assert answer == ("yes" if letter.isupper() else "no")
        else:
            continue
        checked[family] += 1
    assert len(checked) == 6 and set(checked.values()) == {10}


def test_semantic_edge_cases_have_correct_references():
    rows = {p["id"]: p for p in generate_code_mixed_pairs()}
    expected = {
        "hinglish-weekday_offset-05-non_equivalent": "Tuesday",
        "hinglish-departure_time-01-non_equivalent": "10:30",
        "hinglish-directions-02-non_equivalent": "north",
        "hinglish-support_rules-04-non_equivalent": "no",
        "hinglish-eligibility_logic-02-non_equivalent": "yes",
        "hinglish-computing_concepts-03-equivalent": "False",
        "hinglish-vocabulary-05-non_equivalent": "tomorrow",
    }
    for key, answer in expected.items():
        assert english_side(rows[key])[1] == answer


def test_utf8_output_is_reproducible_and_never_overwrites(tmp_path):
    first, second = tmp_path / "nested" / "first.json", tmp_path / "second.json"
    build_code_mixed_set(first)
    build_code_mixed_set(second)
    original = first.read_bytes()
    assert original == second.read_bytes()
    assert json.loads(original.decode("utf-8")) == generate_code_mixed_pairs()
    with pytest.raises(FileExistsError):
        build_code_mixed_set(first, seed=7)
    assert first.read_bytes() == original


def test_default_output_preserves_an_existing_dataset(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "eval/stress_sets/code_mixed_pairs.json"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"existing dataset; preserve exactly\r\n")
    with pytest.raises(FileExistsError):
        build_code_mixed_set()
    assert target.read_bytes() == b"existing dataset; preserve exactly\r\n"


def test_cli_writes_new_dataset_and_rejects_repeated_path(tmp_path):
    path = tmp_path / "pairs.json"
    command = [sys.executable, "-m", "eval.stress_sets", "--output", str(path), "--seed", "17"]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "240" in result.stdout and "Human review" in result.stdout
    original = path.read_bytes()
    assert json.loads(original) == generate_code_mixed_pairs(17)
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode != 0
    assert path.read_bytes() == original
