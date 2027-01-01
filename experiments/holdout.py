"""Prepare an offline question review. No answering, scoring or provider calls."""
import argparse
import csv
import hashlib
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.finalization import (audit_key, fingerprint, historical_queries, load_groups,
                               read_json, workload)
from eval.io import write_json
from eval.stress_sets.code_mixed import generate_code_mixed_pairs

DATA = ROOT / "eval/holdout_v1.json"
SEED = 42
FIELDS = ("seed", "same", "different")


def identity(groups):
    encoded = json.dumps(groups, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def template(text):
    return " ".join(re.findall(r"[^\W\d_]+|#", re.sub(r"\d+", "#", audit_key(text))))


def prior_sources():
    paths = [
        *sorted((ROOT / "data").glob("*.json")),
        *sorted((ROOT / "data/pairs").glob("*.json")),
        ROOT / "eval/final_acceptance_pilot.json",
        ROOT / "eval/stress_sets/adversarial_pairs.json",
        ROOT / "experiments/results/api_03/workload.json",
    ]
    for path in paths:
        if path.is_file():
            value = read_json(path)
            texts = list(historical_queries(value))
            if isinstance(value, list):
                texts.extend(s for s in value if isinstance(s, str))
            yield path.relative_to(ROOT).as_posix(), texts, fingerprint(path)
    mixed = generate_code_mixed_pairs(seed=SEED)
    yield "Hinglish generator, seed 42", list(historical_queries(mixed)), identity(mixed)
    for path in sorted((ROOT / "data/paws").glob("*.tsv")):
        with path.open(encoding="utf-8-sig", newline="") as f:
            texts = [row[field] for row in csv.DictReader(f, delimiter="\t")
                     for field in ("sentence1", "sentence2")]
        yield path.relative_to(ROOT).as_posix(), texts, fingerprint(path)


def audit(groups, sources):
    queries = workload(groups)
    by_text = defaultdict(list)
    by_shape = defaultdict(set)
    for item in queries:
        by_text[audit_key(item["query"])].append(item["id"])
        by_shape[template(item["query"])].add(item["group"])
    collisions = [ids for ids in by_text.values() if len(ids) > 1]
    if collisions != [["H20:seed", "H20:different"]]:
        raise ValueError(f"Unexpected normalized duplicates or missing case test: {collisions}")
    if any(len(owners) > 1 for owners in by_shape.values()):
        raise ValueError("Two groups share a number-masked template")
    report = {"dataset": identity(groups), "groups": len(groups), "questions": len(queries),
              "within_group_case_contrast": collisions, "sources": {}}
    for name, texts, digest in sources:
        normalized = {audit_key(q) for q in texts}
        hits = set(by_text).intersection(normalized)
        shapes = set(by_shape).intersection(map(template, normalized))
        report["sources"][name] = {
            "sha256": digest, "unique_questions": len(normalized),
            "exact": sorted(i for q in hits for i in by_text[q]),
            "template_groups": sorted({g for q in shapes for g in by_shape[q]}),
        }
    return report


def cards(groups):
    rng = random.Random(SEED)
    result = []
    for group in groups:
        order = list(FIELDS)
        rng.shuffle(order)
        result.append({
            "id": group["id"], "category": group["category"], "topic": group["topic"],
            "questions": [group[k] for k in order], "odd": order.index("different"),
            "common": group["reference_seed"], "other": group["reference_different"],
        })
    return result


def validate_review(groups, review):
    if review.get("dataset") != identity(groups):
        raise ValueError("The review belongs to a different question set")
    rows = review.get("decisions")
    expected = cards(groups)
    if not isinstance(rows, list) or len(rows) != len(expected):
        raise ValueError("Missing review decisions")
    flagged = []
    for card, row in zip(expected, rows):
        if not isinstance(row, dict) or row.get("id") != card["id"]:
            raise ValueError("Review IDs or order changed")
        state = row.get("status")
        choice = row.get("choice")
        if state == "flagged" and isinstance(row.get("note"), str) and row["note"].strip():
            flagged.append(card["id"])
        elif (state != "accepted" or type(choice) is not int or choice != card["odd"]
              or row.get("note") != ""):
            raise ValueError(f"Missing or inconsistent review for {card['id']}")
    return flagged


def prepare_review(groups, output):
    report = audit(groups, prior_sources())
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "audit.json", report)
    if any(s["exact"] or s["template_groups"] for s in report["sources"].values()):
        raise ValueError("Historical overlaps found. Inspect audit.json before proceeding.")
    template_path = Path(__file__).with_name("review_template.html")
    contents = {"dataset": identity(groups), "items": cards(groups)}
    payload = json.dumps(contents, ensure_ascii=False).replace("<", r"\u003c")
    html = template_path.read_text(encoding="utf8").replace("__QUESTIONS__", payload)
    with (output / "review.html").open("x", encoding="utf8") as f:
        f.write(html)
    print(f"Checked {len(report['sources'])} sources. Review {len(groups)} groups in {output / 'review.html'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    action = ap.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path, help="New review directory")
    action.add_argument("--check", type=Path, help="Validate exported reviewer decisions")
    args = ap.parse_args()
    groups = load_groups(DATA)
    if args.output:
        prepare_review(groups, args.output)
    else:
        flagged = validate_review(groups, read_json(args.check))
        if flagged:
            raise SystemExit("Revise flagged items before scoring: " + ", ".join(flagged))
        print("All groups accepted in this review. No benchmark has been started.")


if __name__ == "__main__":
    main()
