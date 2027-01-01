"""Development cases for the reviewed source and task failures."""
from datetime import datetime, timezone

import pytest

from app.cache.models import CacheCandidate, Provenance
from app.cache.quality import assess, reuse_issue
from app.risk.parity import candidate_conflict


@pytest.mark.parametrize("a,b", [
    ("Give an example of a sonnet.", "What is a sonnet?"),
    ("Can you give an example of a birdie in golf?", "What is meant by a birdie in golf?"),
    ("Give an example of a break point in tennis.", "What does a break point in tennis mean?"),
    ("What is a drum pad made of?", "What do people use a drum pad for?"),
    ("What type of energy does a fan give out?", "What form of energy does a fan take in?"),
    ("How does a tape measure work?", "Describe how a tape measure is manufactured."),
    ("Bharat ka pehla reactor ka naam kya tha?", "Bharat ka pehla reactor kaun se saal aaya tha?"),
    ("Use an antonym for timid in a sentence.", "Give an antonym for timid."),
    ("Give an English synonym for fierce.", "Give an English antonym for fierce."),
    ("List synonyms of 'polite'.", "List antonyms of 'polite'."),
    ("Give a synonym for calm.", "What is the opposite word for calm?"),
    ("Use a synonym for calm in a sentence.", "Use an antonym for calm in a sentence."),
    ("What is a spark plug made from?", "What is the job of a spark plug?"),
    ("What is the role of a gasket?", "What is a gasket composed of?"),
    ("What does a glass fuse do?", "What is a glass fuse made of?"),
    ("How can I recover blank pages?", "How do I remove blank pages?"),
])
def test_different_tasks_do_not_share_answers(a, b):
    for left, right in [(a, b), (b, a)]:
        assert candidate_conflict(left, right) in {"antonym_mismatch", "intent_mismatch"}


@pytest.mark.parametrize("a,b", [
    ("Give an example of a sonnet.", "Name an example of a sonnet."),
    ("How does a fan work?", "Explain how a fan works."),
    ("What is a sonnet?", "What does sonnet mean?"),
    ("What is a drum pad made of?", "Which materials are used for making a drum pad?"),
    ("What are some examples of desert animals?", "What are the types of desert animals?"),
    ("Give one English synonym for the adjective polite.", "Give an English synonym for the adjective polite."),
    ("Give an antonym for fierce.", "Give the opposite word for fierce."),
    ("What is the job of a spark plug?", "What is the function of a spark plug?"),
    ("What is a spark plug made from?", "Which materials are used to make a spark plug?"),
    ("List synonyms and antonyms for calm.", "List antonyms and synonyms for calm."),
    ('Give a synonym for "antonym".', 'Suggest a synonym for the word "antonym".'),
])
def test_matching_tasks_remain_eligible(a, b):
    assert candidate_conflict(a, b) is None


@pytest.mark.parametrize("q,a", [
    ("Is it possible for a tuple to contain a list?", "Ja, ein Tuple kann eine Liste enthalten."),
    ("What energy does a fan take in?", "Elektrische Energie."),
    ("What country is the park in?", "नेपाल"),
    ("Who invented it?", "Nein."),
    ("Is that correct?", "Oui."),
    ("What type of energy is this?", "Energía eléctrica."),
    ("What is the object?", "È un libro."),
])
def test_short_language_mismatches(q, a):
    assert assess(q, a).rejection == "language_mismatch"


@pytest.mark.parametrize("q,a", [
    ("What is a sonnet?", "A sonnet is a type of sonnet."),
    ("What does empathy mean?", "Empathy."),
    ("What unit expresses the size of a shoe in the UK?", "UK shoe size."),
    ("How does a pump work?", "It works by..."),
    ("What is a transistor?", "TBD"),
])
def test_incomplete_answers_are_blocked_even_after_approval(q, a):
    assert assess(q, a).rejection == "incomplete_answer"
    source = Provenance("small", "small", False, datetime.now(timezone.utc), source_verified=True)
    assert reuse_issue(q, CacheCandidate(1, q, a, 1., source)) == "incomplete_answer"


@pytest.mark.parametrize("q,a", [
    ("Who wrote the novel?", "Jane Austen"),
    ("What country is the park in? Answer in Hindi", "नेपाल"),
    ("What energy does a fan take in? Answer in German", "Elektrische Energie."),
    ("Who wrote the novel?", "Johann Wolfgang von Goethe"),
    ("How does a wet grinder work?", "The rotating stones crush the soaked grains."),
    ("ghar par dahi jamana kyu faydemand hai?", "Fresh dahi milta hai."),
])
def test_unchecked_facts_require_independent_review(q, a):
    policy = assess(q, a)
    assert policy.requires_review and not policy.rejection
    source = Provenance("small", "small", False, datetime.now(timezone.utc))
    entry = CacheCandidate(1, q, a, 1., source)
    assert reuse_issue(q, entry) == "source_unverified"
    source.source_verified = True
    assert reuse_issue(q, entry) is None
