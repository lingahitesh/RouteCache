from datetime import datetime, timezone
import json

import pytest

from app.cache.models import CacheCandidate, Provenance, RequestContext
from app.cache.quality import assess, reuse_issue
from app.pair_schema import development_pairs, pair_key
from app.risk.parity import candidate_conflict
from scripts.check_development_canary import DEFAULT


@pytest.mark.parametrize("question,bad,good", [
    ("Kya dahi se makkhan bana sakte hain?", "Nahi, ye nahi ban sakta.", "Haan, dahi ko math kar."),
    ("Who directed Chak De! India?", "Rajkumar Santoshi", "Shimit Amin"),
    ("Who commissioned the Grand Trunk Road in the 16th century?", "Akbar", "Sher Shah Suri"),
    ("What is the main ingredient in dhokla?", "Maida", "Rice and dal batter"),
    ("Who wrote The Shadow Lines?", "Rabindranath Tagore", "Amitav Ghosh"),
    ("Odisha ki rajdhani kya hai?", "बिहुनेश्वर", "भुवनेश्वर"),
    ("In which state are Dhuandhar Falls?", "Rajasthan", "Madhya Pradesh"),
    ("Who was the director of DDLJ?", "Karan Johar", "Aditya Chopra"),
    ("Where is the mouth of the Orange River?", "Cape Agulhas", "Near Alexander Bay"),
    ("Which city is Patwon Ki Haveli in?", "Jodhpur", "Jaisalmer"),
    ("Gond ke laddu ka main ingredient kya hai?", "Groundnut flour", "Gond (edible gum)"),
    ("Who authored The Blue Umbrella?", "William Steig", "Ruskin Bond"),
    ("Nati dance kis rajya se hai?", "Uttarakhand", "Himachal Pradesh"),
    ("What river is the Tehri Dam on?", "Ganga", "Bhagirathi"),
    ("What does offside mean in football?", "Being in an offside position.",
     "It involves being nearer the goal line than the ball and second-last opponent when a teammate plays the ball."),
    ("What does the emperor penguin eat?", "Fish, especially Antarctic krill", "Fish, squid and krill"),
])
def test_reviewed_evidence_applies_before_storage_and_to_old_hits(question, bad, good):
    assert assess(question, good).rejection is None
    assert assess(question, bad).rejection == "reference_mismatch"
    entry = CacheCandidate(1, question, bad, 1., Provenance("large", "large", False, datetime.now(timezone.utc)))
    assert reuse_issue(question, entry) == "reference_mismatch"


@pytest.mark.parametrize("a,b", [
    ("What is SMTP used for?", "What does SMTP stand for?"),
    ("What is the full form of NIC?", "What is the function of NIC?"),
    ("How do I use NFC?", "What does NFC stand for?"),
    ("What is a canoe made of?", "What is a canoe used for?"),
    ("What was the former capital of Brazil?", "What is the capital of Brazil?"),
    ("Tripura ki purani rajdhani kya thi?", "Tripura ki rajdhani kya hai?"),
    ("Gujarat ki pehli rajdhani kya thi?", "Gujarat ki capital kaunsi hai?"),
    ("How can I demonstrate why a lens bends light?", "Can you explain why a lens bends light?"),
    ("How can I demonstrate why sand and salt form layers?", "Explain why sand and salt form layers."),
    ("What is the symbol for the SI unit of power?", "What is the SI unit of power?"),
])
def test_distinct_requests_are_symmetric(a, b):
    assert candidate_conflict(a, b) == candidate_conflict(b, a) == "intent_mismatch"


@pytest.mark.parametrize("a,b", [
    ("What is SMTP used for?", "What is the purpose of SMTP?"),
    ("What is the full form of RAM?", "What does RAM stand for?"),
    ("What does KPI stand for and mean?", "Describe the purpose of a KPI."),
    ("What does GDPR stand for and cover?", "What is the basic purpose of GDPR?"),
    ("What is a canoe made of?", "What material is a canoe made from?"),
    ("What was the former capital of Brazil?", "What was the old capital of Brazil?"),
    ("Can you explain why objects fall?", "Why do objects fall?"),
    ("Odisha ki rajdhani kya hai?", "Odisha ki capital kya hai?"),
])
def test_equivalent_intents_reach_the_verifier(a, b):
    assert candidate_conflict(a, b) is None


GERMAN = "Ein Barometer misst den Luftdruck, um Wetterveränderungen vorherzusagen."


@pytest.mark.parametrize("q,a", [
    ("What is a barometer used for?", GERMAN),
    ("What is the purpose of a soldering iron?", "Ein Lötkolben dient dazu, Drähte durch Erhitzen zu verbinden."),
    ("Can two dictionaries share keys?", "Ja. Zwei Dictionaries können dieselben Schlüssel besitzen."),
    ("What is a barometer?", "Un baromètre est un appareil qui mesure la pression."),
    ("What is a barometer?", "El barómetro es un instrumento que mide la presión."),
    ("What is the capital of Germany?", "Berlin ist die Hauptstadt Deutschlands."),
    ("What is a barometer?", "Барометр измеряет атмосферное давление."),
])
def test_unrequested_language_blocked_on_both_paths(q, a):
    assert assess(q, a).rejection == "language_mismatch"
    candidate = CacheCandidate(1, q, a, 1., Provenance("large", "large", False, datetime.now(timezone.utc)))
    assert reuse_issue(q, candidate) == "language_mismatch"


def test_store_checks_answer_before_embedding():
    from app.cache.cache_manager import CacheManager
    manager = object.__new__(CacheManager)
    for answer in (GERMAN, "I'm not sure what that means."):
        assert manager.store("What is a barometer?", answer, RequestContext(),
                             Provenance("small", "small", False, datetime.now(timezone.utc))) is None


def test_language_exceptions_and_reference_scope():
    assert assess("Explain a barometer in German", GERMAN).rejection is None
    assert assess("What is a barometer?", GERMAN, json.dumps(["Always answer in German."])).rejection is None
    assert assess("Translate this passage into German", GERMAN).rejection is None
    assert assess("Explain air pressure in Russian", "Это давление атмосферного воздуха.").rejection is None
    assert assess("What does this code print?", f'```python\nprint("{GERMAN}")\n```').rejection is None
    assert assess("Who wrote the poem?", "Johann Wolfgang von Goethe").rejection is None
    assert assess("Barometer kya karta hai?", "यह हवा का दबाव मापता है।").rejection is None
    assert assess("Who produced DDLJ?", "Yash Chopra").rejection is None
    assert assess("What was the former capital of Odisha?", "Cuttack").rejection is None
    assert assess("Who directed DDLJ?", "It wasn't Aditya Chopra but Karan Johar.").rejection
    assert assess("Who invented it?", "I can't verify this.").rejection == "uncertain_answer"


def test_development_canary_is_distinct_and_uses_service_loader():
    from types import SimpleNamespace
    from app.tuning.wiring import _development_canary
    rows = development_pairs(DEFAULT)
    texts = [s for r in rows for s in pair_key(r)]
    assert all(r["dataset_split"] == "development" for r in rows)
    assert len(texts) == len(set(texts))
    assert {r["label"] for r in rows} == {"equivalent", "different"}
    assert sum(r["label"] == "equivalent" for r in rows) >= 133
    verifier = SimpleNamespace(check=lambda **kw: SimpleNamespace(verdict="UNSAFE"))
    check = _development_canary(str(DEFAULT), lambda q: [1.0], verifier)
    assert check(.82, 1.)["served"] == 0
