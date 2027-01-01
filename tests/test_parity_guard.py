"""Parity checks for similar queries with different answers. REAL cases come from request logs."""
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
    pytest.importorskip("sentence_transformers")
    from app.verifier.cross_encoder import CrossEncoderVerifier
    for new, cached, reason in MUST_BLOCK:
        assert CrossEncoderVerifier._deterministic_mismatch(new, cached) == reason


# fewer false blocks, same protection against real differences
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


# unit swaps, same-family terms, swapped roles
@pytest.mark.parametrize("a,b,reason", [
    ("Paneer mein nimbu kab daalte hain?", "Paneer mein nimbu kyun daalte hain?", "intent_mismatch"),
    ("Form kahan bharna hai?", "Form kaise bharna hai?", "intent_mismatch"),
    ("Train kyu rukti hai?", "Train kahaan rukti hai?", "intent_mismatch"),
    ("Meeting kab hai?", "Meeting kidhar hai?", "intent_mismatch"),
    ("Ek kilo mein kitne milligram hote hain?", "Ek kilo mein kitne gram hote hain?", "unit_mismatch"),
    ("1 kg mein kitne g?", "1 kg mein kitne mg?", "unit_mismatch"),
    ("How many millimetres in a metre?", "How many centimetres in a metre?", "unit_mismatch"),
    ("Convert grams to milligrams", "Convert mg to g", "unit_mismatch"),
    ("How many grams in a kilogram?", "How many kilograms in a gram?", "unit_mismatch"),
    ("Lowest level 12 m, highest level 9 m", "Highest level 12 metres, lowest level 9 metres", "term_mismatch"),
    ("How many minutes in an hour?", "How many seconds in an hour?", "unit_mismatch"),
    ("How many ml are in 1 litre?", "How many ml are in 1 gallon?", "unit_mismatch"),
])
def test_question_intent_or_unit_changes_in_both_directions(a, b, reason):
    assert _cc(a, b) == _cc(b, a) == reason


@pytest.mark.parametrize("a,b", [
    ("Paneer mein nimbu kyon daalte hain?", "Paneer mein nimbu kyun daalte hain?"),
    ("Train kidhar rukti hai?", "Train kahan rukti hai?"),
    ("Doodh kab aur kyun ubalta hai?", "Doodh kyun aur kab ubalta hai?"),
    ("Ek kilo mein kitne gram hote hain?", "Ek kilogram mein kitne grams hain?"),
    ("How many mg in a kg?", "Convert kilograms to milligrams"),
    ("Convert 1 liter to ml", "How many millilitres in 1 litre?"),
    ("How many cm in one metre?", "How many centimeters are in a meter?"),
    ("A 6-by-8-centimetre rectangle", "A rectangle with sides 6 cm and 8 cm"),
])
def test_compatible_question_intents_and_unit_spellings(a, b):
    assert _cc(a, b) is None and _cc(b, a) is None


@_pytest.mark.parametrize("a,b,reason", [
    ("What is 4 days in hours?", "How many days are there in 4 hours?", "unit_mismatch"),
    ("Convert 5 km to miles", "Convert 5 miles to km", "unit_mismatch"),
    ("Find the area of a circle whose radius is 5.", "What is the area of a circle with diameter 5?", "term_mismatch"),
    ("How do I undo my last git commit?", "How do I undo my last git push?", "term_mismatch"),
    ("Explain recursion.", "What is iteration?", "term_mismatch"),
    ("How do I reverse a list in Python?", "How do I reverse a string in Python?", "term_mismatch"),
    ("Is Delhi the capital city of India?", "Is India the capital of Delhi?", "entity_order_mismatch"),
])
def test_swapped_units_terms_and_roles_are_blocked(a, b, reason):
    assert _cc(a, b) == reason


@_pytest.mark.parametrize("a,b", [
    ("How many hours are in 4 days?", "Convert 4 days to hours."),
    ("how many hours in four days", "What is 4 days in hours?"),
    ("Convert 1 mile to kilometers", "1 mi = how many km?"),
    ("How do I undo my last git commit?", "How can I take back my last commit?"),
    ("What is the area of a circle with radius 5?", "area of a circle radius 5"),
    ("Explain recursion in programming.", "What is recursion?"),
    ("Is Delhi the capital of India?", "Is Delhi the capital city of India?"),
    ("a 30-year loan at 6%", "a loan over 30 years at 6%"),
])
def test_same_quantity_term_and_order_written_differently_is_not_blocked(a, b):
    assert _cc(a, b) is None


# order only matters when the words say so
@_pytest.mark.parametrize("a,b", [
    ("Convert 100 degrees Celsius to Fahrenheit.", "How many degrees Fahrenheit is 100 degrees Celsius?"),
    ("What time is it in Tokyo when it's 9 AM in London?", "If it's 9 AM in London, what's the time in Tokyo?"),
    ("Do I need a visa to visit Japan as a US citizen?", "Does a US passport holder need a visa to go to Japan?"),
    ("Is Delhi the capital of India?", "India's capital is Delhi, right?"),
])
def test_reordered_names_without_a_direction_word_are_not_blocked(a, b):
    assert _cc(a, b) is None


@_pytest.mark.parametrize("a,b", [
    ("Mumbai to Pune train", "Pune to Mumbai train"),
    ("How do I get from Mumbai to Delhi?", "How do I get from Delhi to Mumbai?"),
    ("Is Delhi the capital city of India?", "Is India the capital of Delhi?"),
])
def test_reversed_direction_is_blocked(a, b):
    assert _cc(a, b) == "entity_order_mismatch"


@pytest.mark.parametrize("a,b", [
    ("What country is Africa's tallest mountain in?", "What is the tallest mountain in Africa called?"),
    ("In which country is the highest peak in Asia?", "What is the name of the highest peak in Asia?"),
    ("Which nation contains the tallest tower in Asia?", "Name the tallest tower in Asia."),
    ("Where is the world's longest bridge located?", "What's the world's longest bridge called?"),
    ("What is the highest mountain in Africa?", "Which country is the highest mountain in Africa located in?"),
    ("Which city is the oldest museum in?", "Which country is the oldest museum in?"),
    ("How high is the tallest waterfall?", "Where is the tallest waterfall?"),
    ("What country is the painting in?", "What is the painting named?"),
    ("In which country can the ancient fort be found?", "What is the ancient fort called?"),
    ("What is the height of the tallest building?", "What is the tallest building called?"),
])
def test_requested_attribute_conflicts_are_symmetric(a, b):
    assert candidate_conflict(a, b) == candidate_conflict(b, a) == "attribute_mismatch"


@pytest.mark.parametrize("a,b", [
    ("Name the tallest mountain in Africa.", "What is Africa's tallest mountain called?"),
    ("Which nation contains the tallest mountain?", "In what country is the tallest mountain?"),
    ("What country is the tallest mountain in?", "Where is the tallest mountain located?"),
    ("How tall is the tower?", "What is the height of the tower?"),
    ("What is the name of the country containing the tallest peak?", "Which country contains the tallest peak?"),
    ("What is the capital city of France called?", "Which city is the capital of France?"),
    ("Which country is called the land of the rising sun?", "What nation is known as the land of the rising sun?"),
    ("Which country is the highest mountain in?", "What country is home to the highest mountain?"),
    ("What is the tallest mountain in this country called?", "Name the tallest mountain in this country."),
    ("What is the tallest mountain called?", "What is the tallest mountain called?"),
    ("How tall is the highest mountain?", "What is the highest mountain's height?"),
    ("Where is the tower and what is it called?", "What is the tower called and where is it?"),
    ("Which country is the tower in?", "What is the country where the tower stands called?"),
])
def test_matching_attributes_still_reach_normal_verification(a, b):
    assert candidate_conflict(a, b) is None
    assert candidate_conflict(b, a) is None
