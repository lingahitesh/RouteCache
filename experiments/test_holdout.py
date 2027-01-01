"""Pre-scoring checks. None of these tests submits or saves a human review."""
import sqlite3
from datetime import datetime, timedelta
from math import ceil, trunc
from collections import Counter

import pytest

from experiments.holdout import DATA, audit, cards, identity, load_groups, validate_review


def test_reference_calculations():
    groups = load_groups(DATA)
    assert Counter(g["category"] for g in groups).most_common() == [
        (name, 6) for name in ("Everyday reasoning", "Language and roles", "Software and data",
                               "Precision and boundaries", "Hinglish")]
    keys = {g["id"]: (g["reference_seed"], g["reference_different"]) for g in groups}

    def clock(minutes):
        return (datetime(2000, 1, 1, 17, 40) + timedelta(minutes=minutes)).strftime("%H:%M")

    with sqlite3.connect(":memory:") as db:
        db.execute("CREATE TABLE votes(town TEXT)")
        db.executemany("INSERT INTO votes VALUES (?)", [(x,) for x in ["Pune", "Pune", "Kochi", "Surat"]])
        votes = db.execute("SELECT COUNT(DISTINCT town), COUNT(town) FROM votes").fetchone()
    db.close()
    phrase = "silver leaves under silver skies"
    beads = ["amber", "blue", "green"]
    a, b = {2, 4, 7}, {4, 6, 7}
    seats = {"seats": 0}
    expected = [
        (f"{ceil(53/8)} trays", f"{53//8} trays"),
        (f"₹{35+12*4}", f"₹{12*4}"),
        (f"{38-9+14} litres", f"{38+9-14} litres"),
        (f"{25+60+10} minutes", f"{60-35} minutes"),
        (beads[19 % 3], beads[20 % 3]),
        (f"{90//18 + 90//30} banners", f"{90//18 - 90//30} banners"),
        ("Yusuf", "Isha"), ("Maple", "Cedar"), ("NW", "SE"),
        ("No, other aircraft could also be yellow.", "Yes, every club glider is yellow."),
        ("Sunday", "Wednesday"),
        (phrase.replace("silver", "gold", 1), "gold".join(phrase.rsplit("silver", 1))),
        ("north-east-west".partition("-")[0], "north-east-west".rpartition("-")[0]),
        (seats.get("seats", 7), seats.get("seats") or 7),
        votes, (a-b, b-a),
        (f"{chr(ord('C')+2)}{7-3}", f"{chr(ord('C')+2)}{7+3}"),
        ("1, 3, 4", "1"), ("yes", "no"), ("no", "yes"),
        (6*250/1000, 6*250), (f"{9-(-4):+}", -4-9),
        (round(8.46, 1), trunc(8.46*10)/10),
        (f"{len(range(12,20))} days", f"{len(range(13,19))} days"),
        (f"₹{156//3}", f"₹{156//2}"), ("Neel", "Gulab"),
        (f"{len('ABCDE'[2:4])} stations", f"{len('ABCDE'[1:5])} stations"),
        (clock(25), clock(-25)), ("comic", "novel"),
        (f"{5+3*2} tokens", f"{5*2+3} tokens"),
    ]
    assert len(expected) == len(groups) == 30
    for i, pair in enumerate(expected, 1):
        assert keys[f"H{i:02}"] == tuple(map(str, pair))


def test_case_contrast_and_leakage_checks():
    groups = load_groups(DATA)
    prior = [groups[0]["same"].upper(), groups[1]["different"].replace("35", "90")]
    result = audit(groups, [("prior", prior, "fixture")])
    assert result["within_group_case_contrast"] == [["H20:seed", "H20:different"]]
    assert result["sources"]["prior"]["exact"] == ["H01:same"]
    assert result["sources"]["prior"]["template_groups"] == ["H01", "H02"]
    groups[1]["same"] = groups[0]["seed"].lower()
    with pytest.raises(ValueError, match="duplicates"):
        audit(groups, [])


def test_review_bound_to_exact_questions():
    groups = load_groups(DATA)
    deck = cards(groups)
    assert deck == cards(groups)
    for item, group in zip(deck, groups, strict=True):
        assert item["questions"][item["odd"]] == group["different"]
    # Exercise the validator on an in-memory fixture only.
    rows = [dict(id=item["id"], choice=item["odd"], status="accepted", note="") for item in deck]
    review = {"dataset": identity(groups), "decisions": rows}
    assert validate_review(groups, review) == []
    with pytest.raises(ValueError):
        validate_review(groups, {**review, "decisions": rows[:-1]})
    with pytest.raises(ValueError):
        validate_review(groups, {**review, "dataset": "changed"})
    for invalid in (None, False, (deck[0]["odd"]+1) % 3):
        rows[0]["choice"] = invalid
        with pytest.raises(ValueError):
            validate_review(groups, review)
    rows[0].update(status="flagged", note="Ambiguous")
    assert validate_review(groups, review) == ["H01"]
    rows[0]["note"] = ""
    with pytest.raises(ValueError):
        validate_review(groups, review)
