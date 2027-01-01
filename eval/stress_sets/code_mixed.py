"""Reproducible synthetic Hinglish pairs with references for human review.

This controlled stress set is not an independently validated benchmark. Families
share templates: keep whole families together when splitting data, and do not
use evaluation pairs for training or tuning. No model or provider is called.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import random
from pathlib import Path

from eval.io import write_json

GENERATOR_VERSION = "hinglish_v2"


def generate_code_mixed_pairs(seed: int = 42) -> list[dict]:
    """Build 120 groups / 240 pairs, balanced by label and language direction."""
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    rows = []
    family_counts: dict[str, int] = {}

    def add(family, domain, difficulty, change, hinglish, english, different, answer, other):
        number = family_counts.get(family, 0) + 1
        family_counts[family] = number
        group = f"hinglish-{family}-{number:02d}"
        # Alternate orientation within each family without making it label-specific.
        reverse = (len(rows) // 2) % 2 == 1
        for label, candidate, reference in (("equivalent", english, answer),
                                             ("non_equivalent", different, other)):
            qa, qb, ra, rb = hinglish, candidate, str(answer), str(reference)
            if reverse:
                qa, qb, ra, rb = qb, qa, rb, ra
            rows.append({"id": f"{group}-{label}", "group_id": group,
                         "family": family, "domain": domain, "difficulty": difficulty,
                         "category": "paraphrase" if label == "equivalent" else change,
                         "query_a": qa, "query_b": qb, "label": label,
                         "reference_a": ra, "reference_b": rb,
                         "expected_answer_differs": label == "non_equivalent",
                         "language_direction": "en-hi_en" if reverse else "hi_en-en",
                         "source": "synthetic_hinglish_templates",
                         "generator_version": GENERATOR_VERSION,
                         "review_status": "human_review_pending"})

    for i, name in enumerate(("Asha", "Kabir", "Meera", "Imran", "Tara"), start=1):
        n, price = i + 2, 10 * i + 5
        add("shopping_total", "everyday_money", "easy", "number_swap",
            f"{name} ne {n} notebooks li, har ek Rs {price} ki. Total bill kitne rupees hua?",
            f"{name} buys {n} notebooks at Rs {price} each. What is the total bill in rupees?",
            f"{name} buys {n + 1} notebooks at Rs {price} each. What is the total bill in rupees?",
            n * price, (n + 1) * price)
        paid, bill = 500, 100 + 35 * i
        add("cash_change", "everyday_money", "easy", "number_swap",
            f"Rs {bill} ka bill hai aur maine Rs {paid} diye. Kitne rupees wapas milenge?",
            f"My bill is Rs {bill} and I pay Rs {paid}. How much change should I receive in rupees?",
            f"My bill is Rs {bill + 20} and I pay Rs {paid}. How much change should I receive in rupees?",
            paid - bill, paid - bill - 20)
        original = 200 * i
        add("discount", "everyday_money", "medium", "number_swap",
            f"Rs {original} ke bag par 10 percent discount hai, koi extra charge nahi. Final price rupees mein batao.",
            f"A bag costs Rs {original} before a 10 percent discount, with no extra charges. Give the final price in rupees.",
            f"A bag costs Rs {original} before a 20 percent discount, with no extra charges. Give the final price in rupees.",
            original * 9 // 10, original * 8 // 10)
        total = 120 * i
        add("bill_split", "everyday_money", "easy", "number_swap",
            f"Rs {total} ka cafe bill 3 dost equally share karenge. Har dost kitne rupees dega?",
            f"Three friends split a Rs {total} cafe bill equally. How many rupees does each pay?",
            f"Four friends split a Rs {total} cafe bill equally. How many rupees does each pay?",
            total // 3, total // 4)
        grams = 60 * i
        add("recipe_scale", "cooking", "medium", "number_swap",
            f"2 servings ke liye {grams} gram rice chahiye. Same ratio se 6 servings ke liye kitne gram lagenge?",
            f"Two servings require {grams} grams of rice. At the same ratio, how many grams are needed for six servings?",
            f"Two servings require {grams} grams of rice. At the same ratio, how many grams are needed for four servings?",
            grams * 3, grams * 2)
        add("length_units", "measurement", "easy", "unit_swap",
            f"{n} metre ribbon ko centimetres mein convert karke batao.",
            f"Convert {n} metres of ribbon to centimetres.",
            f"Convert {n} metres of ribbon to millimetres.", n * 100, n * 1000)
        add("volume_units", "measurement", "easy", "number_swap",
            f"{n} bottles hain, har bottle mein 250 mL juice. Total kitne mL juice hai?",
            f"There are {n} bottles with 250 mL of juice in each. How many mL are there in total?",
            f"There are {n} bottles with 500 mL of juice in each. How many mL are there in total?",
            n * 250, n * 500)
        add("duration", "time", "easy", "number_swap",
            f"Workshop {i} ghante aur 20 minutes ka hai. Total duration minutes mein kya hai?",
            f"A workshop lasts {i} hours and 20 minutes. What is its total duration in minutes?",
            f"A workshop lasts {i} hours and 40 minutes. What is its total duration in minutes?",
            i * 60 + 20, i * 60 + 40)
        start = datetime(2000, 1, 1, 8 + i, 10)
        clock = start.strftime("%H:%M")
        add("departure_time", "travel", "medium", "number_swap",
            f"Bus aaj {clock} par nikli aur 50 minutes chali. Same time zone mein arrival time 24-hour format mein batao.",
            f"A bus leaves today at {clock} and travels for 50 minutes in the same time zone. Give its arrival time in 24-hour format.",
            f"A bus leaves today at {clock} and travels for 80 minutes in the same time zone. Give its arrival time in 24-hour format.",
            (start + timedelta(minutes=50)).strftime("%H:%M"), (start + timedelta(minutes=80)).strftime("%H:%M"))
        weekdays = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
        day = weekdays[i - 1]
        add("weekday_offset", "time", "medium", "number_swap",
            f"Aaj {day} hai. Aaj se 3 din baad ka weekday English mein likho.",
            f"Today is {day}. Write the weekday three days from today in English.",
            f"Today is {day}. Write the weekday four days from today in English.",
            weekdays[(i + 2) % 7], weekdays[(i + 3) % 7])
        stock = 50 + i * 10
        add("inventory", "everyday_math", "medium", "operation_swap",
            f"Dukaan mein {stock} pens the. {n} pens bike aur 10 naye aaye. Ab kitne pens hain?",
            f"A shop had {stock} pens, sold {n}, then received 10 more. How many pens does it have now?",
            f"A shop had {stock} pens, sold {n}, then sold 10 more. How many pens does it have now?",
            stock - n + 10, stock - n - 10)
        add("ranking", "reading", "easy", "order_reversal",
            f"Scores: Asha {70 + i}, Kabir {80 + i}, Meera {60 + i}. Sabse zyada score kis ka hai? Sirf naam do.",
            f"Scores: Asha {70 + i}, Kabir {80 + i}, Meera {60 + i}. Who has the highest score? Give only the name.",
            f"Scores: Asha {70 + i}, Kabir {80 + i}, Meera {60 + i}. Who has the lowest score? Give only the name.",
            "Kabir", "Meera")
        add("eligibility_logic", "logic", "hard", "negation",
            f"Rule: entry tabhi milegi jab pass valid ho AND ban active na ho. {name} ka pass valid hai, ban active hai. Entry allowed? Sirf yes/no.",
            f"Rule: entry requires a valid pass AND no active ban. {name} has a valid pass and an active ban. Is entry allowed? Answer yes/no only.",
            f"Rule: entry requires a valid pass AND no active ban. {name} has a valid pass and no active ban. Is entry allowed? Answer yes/no only.",
            "no", "yes")
        directions = ("north", "east", "south", "west")
        facing = directions[(i - 1) % 4]
        add("directions", "spatial", "medium", "direction_swap",
            f"{name} {facing} face kar raha hai. 90 degrees right turn ke baad kis direction mein face karega? English direction do.",
            f"{name} faces {facing} and turns right by 90 degrees. Give the new compass direction in English.",
            f"{name} faces {facing} and turns left by 90 degrees. Give the new compass direction in English.",
            directions[i % 4], directions[(i - 2) % 4])
        values = [i, i + 10, i + 20, i + 30]
        add("python_index", "programming", "easy", "index_swap",
            f"Python mein xs = {values} hai. xs[1] ki value kya hogi?",
            f"In Python, xs = {values}. What is the value of xs[1]?",
            f"In Python, xs = {values}. What is the value of xs[2]?", values[1], values[2])
        add("python_slice", "programming", "medium", "slice_boundary",
            f"Python list xs = {values} ke liye xs[1:3] ka result batao.",
            f"Given the Python list xs = {values}, give the result of xs[1:3].",
            f"Given the Python list xs = {values}, give the result of xs[1:4].", values[1:3], values[1:4])
        unsorted = [i + 8, i, i + 4]
        add("sort_order", "programming", "easy", "order_reversal",
            f"Numbers {unsorted} ko ascending order mein list bana kar do.",
            f"Return {unsorted} as a list sorted in ascending order.",
            f"Return {unsorted} as a list sorted in descending order.", sorted(unsorted), sorted(unsorted, reverse=True))
        mapping = {"red": i + 2, "blue": i + 8}
        add("dictionary_key", "programming", "easy", "key_swap",
            f"Python mein d = {mapping} hai. d['red'] kya return karega?",
            f"In Python, d = {mapping}. What does d['red'] return?",
            f"In Python, d = {mapping}. What does d['blue'] return?", mapping["red"], mapping["blue"])
        letter = "QRTKM"[i - 1]
        add("literal_case", "text", "easy", "case_change",
            f"Literal character '{letter}' uppercase hai kya? Sirf yes ya no bolo.",
            f"Is the literal character '{letter}' uppercase? Answer only yes or no.",
            f"Is the literal character '{letter.lower()}' uppercase? Answer only yes or no.", "yes", "no")
        word = ("chai", "namaste", "metro", "school", "ticket")[i - 1]
        add("string_length", "text", "easy", "literal_change",
            f"Literal text '{word}' mein kitne characters hain? Quote marks count mat karo.",
            f"How many characters are in the literal text '{word}'? Exclude the quote marks.",
            f"How many characters are in the literal text '{word}!'? Exclude the quote marks.", len(word), len(word) + 1)

    for place, other_place, platform, other_platform in (
        ("Pune", "Nashik", 2, 4), ("Jaipur", "Ajmer", 1, 3),
        ("Kochi", "Kollam", 5, 2), ("Patna", "Gaya", 3, 6), ("Surat", "Vadodara", 4, 1),
    ):
        info = f"Fictional board: {place} train = platform {platform}; {other_place} train = platform {other_platform}."
        add("travel_board", "travel", "easy", "entity_swap",
            f"{info} {place} wali train ka platform number kya hai?",
            f"{info} What is the platform number for the train to {place}?",
            f"{info} What is the platform number for the train to {other_place}?", platform, other_platform)

    for item, days in (("bag", 7), ("book", 10), ("lamp", 14), ("mug", 5), ("chair", 21)):
        policy = f"Fictional shop rule: a {item} can be returned only within {days} days and only with a receipt."
        add("support_rules", "customer_support", "medium", "negation",
            f"{policy} Maine {item} 2 din pehle liya, receipt hai. Return allowed hai? Sirf yes/no.",
            f"{policy} I bought the {item} two days ago and have the receipt. Is a return allowed? Answer yes/no only.",
            f"{policy} I bought the {item} two days ago but have no receipt. Is a return allowed? Answer yes/no only.", "yes", "no")

    for hindi, english, other_hindi, other_english in (
        ("paani", "water", "doodh", "milk"), ("kitaab", "book", "kursi", "chair"),
        ("laal", "red", "neela", "blue"), ("billi", "cat", "kutta", "dog"),
        ("aaj", "today", "kal (aane wala din)", "tomorrow"),
    ):
        add("vocabulary", "language", "easy", "word_swap",
            f"Hindi word '{hindi}' ka English translation do, bas ek word.",
            f"Translate the Hindi word '{hindi}' into English. Give one word only.",
            f"Translate the Hindi word '{other_hindi}' into English. Give one word only.", english, other_english)

    for hinglish, english, different, answer, other in (
        ("Stack ka removal order LIFO hai ya FIFO? Sirf acronym batao.",
         "Is a stack's removal order LIFO or FIFO? Give only the acronym.",
         "Is a queue's removal order LIFO or FIFO? Give only the acronym.", "LIFO", "FIFO"),
        ("Python list mutable hai kya? Sirf yes/no batao.",
         "Is a Python list mutable? Answer yes/no only.",
         "Is a Python tuple mutable? Answer yes/no only.", "yes", "no"),
        ("Python mein bool([]) ka result kya hai? Sirf True ya False do.",
         "What is bool([]) in Python? Give only True or False.",
         "What is bool([0]) in Python? Give only True or False.", "False", "True"),
        ("SQL mein sirf rows read karne ka statement SELECT hai ya DELETE? Ek keyword do.",
         "Which SQL statement reads rows: SELECT or DELETE? Give one keyword.",
         "Which SQL statement removes rows: SELECT or DELETE? Give one keyword.", "SELECT", "DELETE"),
        ("Python mein 7 // 2 integer division ka result batao.",
         "Give the result of integer division 7 // 2 in Python.",
         "Give the result of remainder operation 7 % 2 in Python.", "3", "1"),
    ):
        add("computing_concepts", "programming", "medium", "concept_swap", hinglish, english, different, answer, other)

    random.Random(seed).shuffle(rows)
    return rows


def build_code_mixed_set(
    output_path: str | Path = "eval/stress_sets/code_mixed_pairs.json", *, seed: int = 42,
) -> None:
    """Write a new UTF-8 JSON dataset; refuse to overwrite any existing path."""
    pairs = generate_code_mixed_pairs(seed=seed)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, pairs)
    print(f"Saved {len(pairs)} synthetic code-mixed pairs to {path}")
    print("Human review of language, labels and references is required before evaluation.")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New JSON file; existing files are never replaced")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic pair-order seed (default: 42)")
    args = parser.parse_args(argv)
    build_code_mixed_set(args.output, seed=args.seed)


if __name__ == "__main__":
    main()
