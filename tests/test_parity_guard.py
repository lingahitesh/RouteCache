"""The parity guard: queries that embeddings confuse but whose answers differ. Cases marked REAL came out of your own request log."""
import pytest

from app.risk.parity import candidate_conflict, normalize_query

# (new query, cached query, expected reason)
MUST_BLOCK = [
    ("delhi is the capital of india?", "Is delhi not the capital of india?", "negation_mismatch"),         # REAL, 2026-12-06
    ("Is delhi not the capital of india?", "delhi is the capital of india?", "negation_mismatch"),         # either direction
    ("Sort a list in descending order in Python.", "Sort a list in ascending order in Python.", "antonym_mismatch"),   # REAL
    ("What is the population of Osaka?", "What is the population of Tokyo?", "entity_mismatch"),           # REAL
    ("What is the capital of France?", "What is the capital of Germany?", "entity_mismatch"),
    ("price of product 123", "price of product 124", "number_mismatch"),                                  # README example
    ("Tokyo in 2021", "Tokyo in 2020", "number_mismatch"),
    ("Enable logging in Django", "Disable logging in Django", "antonym_mismatch"),
    ("What happened before the war?", "What happened after the war?", "antonym_mismatch"),
    ("Explain Python decorators", "Explain Python decorators with Flask", "entity_mismatch"),
    ("I do not agree", "I agree", "negation_mismatch"),
    ("How do I do this without pandas?", "How do I do this with pandas?", "negation_mismatch"),
]

MUST_ALLOW = [
    ("What city is the capital of France?", "What is the capital of France?"),                            # REAL paraphrases
    ("France's capital is what?", "What is the capital of France?"),                                      # possessive is not a new word
    ("What's the capital of France?", "What is the capital of France?"),
    ("How can I reverse a Python list?", "How do I reverse a list in Python?"),
    ("Reverse a list in Python how?", "How do I reverse a list in Python?"),
    ("What is machine learning, explained simply?", "Explain machine learning simply."),
    ("calculate two values", "compute two values"),
    ("what is the capital of france", "What is the capital of France?"),                                  # lower-case typing
    ("delhi is the capital of india?", "Is delhi the capital of india"),
    ("What is the capital of India", "What is the capital of India"),
    ("", ""),
]


@pytest.mark.parametrize("new,cached,reason", MUST_BLOCK)
def test_blocks_different_questions(new, cached, reason):
    assert candidate_conflict(new, cached) == reason


@pytest.mark.parametrize("new,cached", MUST_ALLOW)
def test_allows_paraphrases(new, cached):
    assert candidate_conflict(new, cached) is None


def test_symmetric():
    for new, cached, _ in MUST_BLOCK:
        assert candidate_conflict(cached, new) is not None, (new, cached)
    for new, cached in MUST_ALLOW:
        assert candidate_conflict(cached, new) is None, (new, cached)


def test_normalize_query():
    assert normalize_query("  delhi is the capital of india?\n") == "delhi is the capital of india?"
    assert normalize_query("a \t b\r\n\n c") == "a b c"
    assert normalize_query("") == "" and normalize_query(None) == ""
    # same text after normalising => the guard sees no difference
    assert candidate_conflict(normalize_query("x is y?\n"), normalize_query("x is y? ")) is None


def test_verifier_uses_the_same_rule():
    pytest.importorskip("sentence_transformers")   # the verifier module imports it; present on your machine
    from app.verifier.cross_encoder import CrossEncoderVerifier
    for new, cached, reason in MUST_BLOCK:
        assert CrossEncoderVerifier._deterministic_mismatch(new, cached) == reason


# ---- Part 9: fewer false blocks, same protection against real differences ----
import pytest as _pytest
from app.risk.parity import candidate_conflict as _cc


@_pytest.mark.parametrize("a,b", [
    ("Python: slice the first five items of a list", "What's the syntax to take the first 5 items from a list in Python?"),
    ("How do I undo my last git commit?", "Git: undo the most recent commit"),
    ("What command takes back the latest commit I made in git?", "How do I undo my last git commit?"),
    ("== vs === in JS: what's the difference?", "Explain loose versus strict equality in JavaScript. What is the difference between == and ===?"),
    ("Does the CEO report to the board?", "Do the CEOs report to the board?"),
    ("Can I have a drink if I'm on ibuprofen?", "Is it okay to mix ibuprofen and alcohol?"),
    ("Monthly payment on a $300k loan at 6% for 30 years", "Monthly payment on a $300,000 loan at 6% for 30 years"),
    ("What is 9 AM in London in Tokyo?", "What is 9:00 AM in London in Tokyo?"),
])
def test_same_thing_written_differently_is_not_blocked(a, b):
    assert _cc(a, b) is None


@_pytest.mark.parametrize("a,b,reason", [
    ("first 5 items of a list in Python", "first six items of a list in Python", "number_mismatch"),
    ("first 5 items of a list in Python", "first 50 items of a list in Python", "number_mismatch"),
    ("a $300k loan at 6%", "a $350k loan at 6%", "number_mismatch"),
    ("meeting at 9:00", "meeting at 9:30", "number_mismatch"),
    ("sales last year", "sales this year", "temporal_mismatch"),
    ("price in 2019", "price in 2020", "number_mismatch"),
    ("how to undo the latest commit", "how to undo a commit", "temporal_mismatch"),
    ("What is X in JavaScript?", "What is X in Java?", "entity_mismatch"),
    ("What is the capital of France?", "What is the capital of Germany?", "entity_mismatch"),
    ("Is the Earth flat?", "Is the Earth not flat?", "negation_mismatch"),
])
def test_real_differences_are_still_blocked(a, b, reason):
    assert _cc(a, b) == reason


def test_one_is_not_treated_as_a_number_and_i_am_is_not_a_named_thing():
    assert _cc("Which one is faster?", "Which is faster?") is None
    assert _cc("Is it safe if I'm on ibuprofen?", "Is it safe on ibuprofen?") is None
