from datetime import datetime, timedelta, timezone

import pytest

from app.cache.models import CacheCandidate, Provenance
from app.cache.quality import assess, reuse_issue


@pytest.mark.parametrize("question,correct,wrong", [
    ("What is 14 plus 12?", "26.", "27"),
    ("What is the difference of 2 and 11?", "-9", "9"),
    ("Compute 9*8", "72", "seven"),
    ("What is 6 divided by 8?", "0.75", "0.8"),
    ("3/7", "3/7", "3/0"),
    ("What is 18 percent of 350?", "63", "63 or 64"),
    ("How many millilitres are in 2.75 litres?", "2750 mL", "2750 litres"),
    ("1 kg to mg", "1000000 mg", "1000 mg"),
    ("Ek kilo mein kitne gram hote hain?", "1000 gram", "1000 milligram"),
    ("Ek kilo mein kitne gram hote hain?", "Ek kilo mein 1000 gram hote hain.", "Ek kilo mein 10 gram hote hain."),
    ("Convert 2 hours to minutes", "120", "120 seconds"),
    ("Find the cube root of 343.", "7", "49"),
    ("What is the greatest common divisor of 91 and 77?", "7", "11"),
    ("Simplify fraction 45/60.", "3/4", "0.7"),
    ("How many centimetres is 2.5 metres equal to?", "250 cm", "250 mm"),
])
def test_calculations_require_an_exact_value_and_compatible_unit(question, correct, wrong):
    assert assess(question, correct).level == "calculation"
    assert assess(question, correct).rejection is None
    assert assess(question, wrong).rejection == "calculation_mismatch"


@pytest.mark.parametrize("question", [
    "What is 1 divided by 0?", "Solve 3x - 5 = 10", "Calculate 2+2 and explain",
    "Find the area of a circle with radius 10 cm", "Convert 10 kg to minutes",
    "Compute 2 ** 1000000", "What is 25 plus 3 in binary?",
])
def test_unsupported_math_is_uncacheable(question):
    assert assess(question, "4").rejection == "unsupported_calculation"


@pytest.mark.parametrize("question,bad,good", [
    ("When is National Science Day in India?", "28 January", "28 February"),
    ("Which state hosts the Hornbill Festival?", "Arunachal Pradesh", "Nagaland"),
    ("Which mountain pass links Srinagar and Dras?", "NH 1A", "Zoji La"),
    ("Litti ki stuffing kya hai?", "Sattu (भुना हुआ गेहूँ का आटा)", "Sattu, roasted gram flour"),
    ("Which instrument tunes the orchestra?", "Tuning fork", "Oboe"),
    ("What are the floating islands of Loktak called?", "Mongchou", "Phumdis"),
])
def test_reviewed_source_facts(question, bad, good):
    assert assess(question, bad).rejection == "reference_mismatch"
    assert assess(question, good).rejection is None


def test_hinglish_fractional_hour():
    question = "Pauna ghanta kitne minute ka hota hai?"
    assert assess(question, "15 मिनट").rejection == "calculation_mismatch"
    assert assess(question, "45 minutes").rejection is None


def test_older_entries_and_incoming_risk_cannot_bypass_admission():
    now = datetime.now(timezone.utc)
    entry = CacheCandidate(1, "Explain a river", "A watercourse", .89,
                           Provenance("small", "small", False, now))
    assert reuse_issue("Explain a river", entry) is None
    assert reuse_issue("Which river?", entry) == "source_similarity"
    assert reuse_issue("Current river level?", entry) == "time_sensitive"
    assert reuse_issue("Is river water safe for my medication?", entry) == "sensitive_fact"
    entry.similarity = .9
    assert reuse_issue("Which river?", entry) == "source_unverified"
    entry.provenance.source_verified = True
    assert reuse_issue("Which river?", entry) is None
    entry.provenance.created_at = now - timedelta(days=2)
    assert reuse_issue("Which river?", entry) == "source_expired"
    entry.source_rejected = True
    assert reuse_issue("Explain a river", entry) == "reviewed_wrong"
