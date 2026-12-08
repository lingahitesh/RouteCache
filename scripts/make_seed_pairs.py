"""
Writes data/calibration_seed_pairs.json: a small, hand-written DEVELOPMENT set of query pairs for smoke-testing the guard,
the verifier and the thresholds. It is a starting point, not a benchmark: grow it from your own logs (see TRAINING_AND_TUNING_GUIDE.md).

    python scripts/make_seed_pairs.py
"""
import json
from pathlib import Path

EQ = "equivalent"
DIFF = "different"

PAIRS = [
    # ── same question, different words (should be reused) ─────────────
    ("paraphrase", EQ, "What is the capital of France?", "Which city is the capital of France?"),
    ("paraphrase", EQ, "What is the capital of France?", "France's capital is what?"),
    ("paraphrase", EQ, "What is the capital of India?", "what's the capital of india"),
    ("paraphrase", EQ, "Is Delhi the capital of India?", "delhi is the capital of india?"),
    ("paraphrase", EQ, "How do I reverse a list in Python?", "How can I reverse a Python list?"),
    ("paraphrase", EQ, "How do I reverse a list in Python?", "Reverse a list in Python, how?"),
    ("paraphrase", EQ, "Explain machine learning simply.", "What is machine learning, explained simply?"),
    ("paraphrase", EQ, "What is the difference between a list and a tuple in Python?", "How do lists and tuples differ in Python?"),
    ("paraphrase", EQ, "How do I read a CSV file in Python?", "What is the way to load a CSV file with Python?"),
    ("paraphrase", EQ, "How does garbage collection work in Java?", "Explain how Java garbage collection works."),
    ("paraphrase", EQ, "What does the SQL JOIN keyword do?", "Explain the SQL JOIN keyword."),
    ("paraphrase", EQ, "How do I center a div in CSS?", "What is the way to center a div using CSS?"),
    ("paraphrase", EQ, "What is an API?", "Can you explain what an API is?"),
    ("paraphrase", EQ, "How do I undo the last git commit?", "What is the way to undo my last commit in git?"),
    ("paraphrase", EQ, "Why is the sky blue?", "What makes the sky look blue?"),
    ("paraphrase", EQ, "How do I install numpy?", "What is the way to install numpy?"),
    ("paraphrase", EQ, "What is a binary search tree?", "Explain binary search trees."),
    ("paraphrase", EQ, "How many days are there in a leap year?", "How many days does a leap year have?"),
    ("paraphrase", EQ, "Translate 'good morning' to Spanish.", "How do you say 'good morning' in Spanish?"),
    ("paraphrase", EQ, "What is the speed of light?", "How fast does light travel?"),
    ("paraphrase", EQ, "Convert 10 km to miles.", "How many miles is 10 km?"),
    ("paraphrase", EQ, "What is photosynthesis?", "Explain photosynthesis."),
    ("paraphrase", EQ, "How do I make a virtual environment in Python?", "What is the way to create a Python virtual environment?"),
    ("paraphrase", EQ, "What are Python decorators?", "Explain Python decorators."),
    # ── opposite answer (negation) ────────────────────────────────────
    ("negation", DIFF, "Is Delhi the capital of India?", "Is Delhi not the capital of India?"),
    ("negation", DIFF, "Is Python a compiled language?", "Is Python not a compiled language?"),
    ("negation", DIFF, "Can I use pandas for this?", "Can I do this without pandas?"),
    ("negation", DIFF, "Does the function return a value?", "Doesn't the function return a value?"),
    ("negation", DIFF, "Should I use recursion here?", "Shouldn't I use recursion here?"),
    ("negation", DIFF, "Is the Earth flat?", "Is the Earth not flat?"),
    ("negation", DIFF, "Which of these is correct?", "Which of these is not correct?"),
    ("negation", DIFF, "List the countries in the EU.", "List the countries not in the EU."),
    # ── different number ──────────────────────────────────────────────
    ("number", DIFF, "What is the price of product 123?", "What is the price of product 124?"),
    ("number", DIFF, "What is 12 times 8?", "What is 12 times 9?"),
    ("number", DIFF, "How many days are in 3 weeks?", "How many days are in 4 weeks?"),
    ("number", DIFF, "Show the top 5 customers by revenue.", "Show the top 10 customers by revenue."),
    ("number", DIFF, "Explain the 2nd normal form.", "Explain the 3rd normal form."),
    ("number", DIFF, "What is the status of ticket 4821?", "What is the status of ticket 4812?"),
    ("number", DIFF, "Summarise chapter 3.", "Summarise chapter 4."),
    ("number", DIFF, "What is 15% of 200?", "What is 25% of 200?"),
    # ── different date / time ─────────────────────────────────────────
    ("temporal", DIFF, "Who won the World Cup in 2018?", "Who won the World Cup in 2022?"),
    ("temporal", DIFF, "What happened on 5/12/2020?", "What happened on 6/12/2020?"),
    ("temporal", DIFF, "What was the GDP of India in 2019?", "What was the GDP of India in 2021?"),
    ("temporal", DIFF, "What is the weather today?", "What is the weather tomorrow?"),
    ("temporal", DIFF, "Latest news about AI this week", "Latest news about AI last week"),
    # ── different thing (entity swapped) ──────────────────────────────
    ("entity", DIFF, "What is the capital of France?", "What is the capital of Germany?"),
    ("entity", DIFF, "What is the population of Tokyo?", "What is the population of Osaka?"),
    ("entity", DIFF, "How do I install Django?", "How do I install Flask?"),
    ("entity", DIFF, "Who founded Microsoft?", "Who founded Apple?"),
    ("entity", DIFF, "What is the boiling point of Water?", "What is the boiling point of Ethanol?"),
    ("entity", DIFF, "Explain the French Revolution.", "Explain the Russian Revolution."),
    ("entity", DIFF, "What is the height of Mount Everest?", "What is the height of Mount Kilimanjaro?"),
    ("entity", DIFF, "How do I connect to MySQL from Python?", "How do I connect to Postgres from Python?"),
    ("entity", DIFF, "Who wrote Hamlet?", "Who wrote Macbeth?"),
    # ── opposite word ─────────────────────────────────────────────────
    ("antonym", DIFF, "Sort a list in ascending order in Python.", "Sort a list in descending order in Python."),
    ("antonym", DIFF, "How do I enable dark mode?", "How do I disable dark mode?"),
    ("antonym", DIFF, "What happened before the war?", "What happened after the war?"),
    ("antonym", DIFF, "How do I encrypt a file in Python?", "How do I decrypt a file in Python?"),
    ("antonym", DIFF, "How do I add a user in Linux?", "How do I remove a user in Linux?"),
    ("antonym", DIFF, "How do I increase the font size?", "How do I decrease the font size?"),
    ("antonym", DIFF, "Find the maximum value in a list.", "Find the minimum value in a list."),
    ("antonym", DIFF, "How do I import data from Excel?", "How do I export data to Excel?"),
    ("antonym", DIFF, "Find the first element of a list.", "Find the last element of a list."),
    # ── same words, different meaning: NOT catchable by regex (the verifier's job) ──
    ("role_swap", DIFF, "Is a cat bigger than a dog?", "Is a dog bigger than a cat?"),
    ("role_swap", DIFF, "How do I convert a string to a list?", "How do I convert a list to a string?"),
    ("role_swap", DIFF, "How do I convert Celsius to Fahrenheit?", "How do I convert Fahrenheit to Celsius?"),
    ("role_swap", DIFF, "Does Python inherit from C?", "Does C inherit from Python?"),
    ("role_swap", DIFF, "Why did Rome conquer Greece?", "Why did Greece conquer Rome?"),
    ("role_swap", DIFF, "How do I convert JSON to YAML?", "How do I convert YAML to JSON?"),
    # ── related but a different question (scope / intent) ─────────────
    ("intent", DIFF, "What is machine learning?", "How do I learn machine learning?"),
    ("intent", DIFF, "What is a Python decorator?", "How do I write a Python decorator with arguments?"),
    ("intent", DIFF, "How do I read a file in Python?", "How do I write a file in Python?"),
    ("intent", DIFF, "How do I reverse a list in Python?", "How do I reverse a string in Python?"),
    ("intent", DIFF, "What is SQL?", "What is the difference between SQL and NoSQL?"),
    ("intent", DIFF, "How do I deploy a Flask app?", "How do I test a Flask app?"),
    ("intent", DIFF, "Explain recursion.", "Give an example of recursion in Python."),
    ("intent", DIFF, "What is Docker?", "How do I install Docker?"),
]


def main() -> None:
    out = [{"query_a": a, "query_b": b, "label": label, "category": cat} for cat, label, a, b in PAIRS]
    path = Path(__file__).resolve().parents[1] / "data" / "calibration_seed_pairs.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    n_eq = sum(p["label"] == EQ for p in out)
    print(f"wrote {len(out)} pairs ({n_eq} equivalent, {len(out) - n_eq} different) to {path}")


if __name__ == "__main__":
    main()
