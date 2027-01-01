"""Apply the historical closeout queue to archived decisions, entirely offline."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from eval.finalization import fingerprint, read_json
from eval.judge.grading import apply_review, summarize_answers

ROOT = Path("eval/results")
QUEUE = ROOT / "review_closeout_01"
PILOT = ROOT / "final_pilot_03"
LIVE = ROOT / "live_comparison_01/complete"
KEYS = ("seed", "same", "different", "reference_seed", "reference_different")


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def unique(rows, field="id"):
    by_id = {r[field]: r for r in rows}
    check(len(by_id) == len(rows), f"Duplicate {field}")
    return by_id


def answer_key(row):
    return tuple(row[k] for k in ("query", "reference", "answer"))


def validate_queue(rows, original, expected_hash):
    supplied = unique(rows)
    check(set(supplied) == set(original), "Queue IDs changed")
    # The original export placed answer judgments first, then pairs, then reference keys.
    ordered = [original[k] for k in sorted(original, key=lambda t: ("APK".index(t[0]), t))]
    text = json.dumps(ordered, ensure_ascii=False, indent=2)
    check(any(hashlib.sha256(text.replace("\n", nl).encode()).hexdigest() == expected_hash
              for nl in ("\n", "\r\n")), "Reconstructed questions do not match original export")
    spacing = []
    for template in ordered:
        tag = template["id"]
        row = supplied[tag]
        field = {"A": "correct", "K": "human_approved", "P": "human_label"}[tag[0]]
        check(set(row) == set(template) and isinstance(row["notes"], str), tag)
        if field == "human_label":
            check(row[field] in ("equivalent", "different"), tag)
        else:
            check(type(row[field]) is bool, tag)
        for key in row.keys() - {field, "notes"}:
            if row[key] != template[key]:
                check(key == "answer" and row[key] == template[key].replace("\u202f", " "), tag)
                spacing.append(tag)
    return supplied, spacing


def templates(archive, links):
    blank = {}
    for r in archive:
        tag = r["pending_id"]
        if tag:
            candidate = dict(id=tag, query=r["query"], reference=r["reference"],
                             answer=r["answer"], correct=None, notes="")
            check(blank.setdefault(tag, candidate) == candidate, tag)
    sections = {s: unique(read_json(PILOT / "review" / f"{s}_review.json"))
                for s in ("adversarial", "hinglish", "reference")}
    for tag, link in links.items():
        row = sections[link["section"]][link["id"]]
        if link["section"] == "reference":
            blank[tag] = dict(id=tag, **{k: row[k] for k in KEYS}, human_approved=None, notes="")
        else:
            blank[tag] = dict(id=tag, query_a=row["query_a"], query_b=row["query_b"],
                              human_label=None, notes="")
    check(Counter(t[0] for t in blank) == {"A": 13, "P": 265, "K": 24}, "Incomplete queue")
    return blank, sections


def score_live(archive, labels):
    prior = {}
    for version, folder in (("02", "live_comparison_02_human_grading_01"),
                            ("03", "live_comparison_03/human_grading_01")):
        prior[version] = unique(read_json(ROOT / folder / "review.json"), "review_id")
    review = []
    for row in archive:
        tag = row["pending_id"]
        matches = row["matched_grade_ids"]
        if tag:
            check(not matches and row["correct"] is None, tag)
            grade = labels[tag]
        else:
            check(matches and type(row["correct"]) is bool, row["review_id"])
            for version, key in matches:
                ref = prior[version][key]
                check(answer_key(row) == answer_key(ref) and row["correct"] is ref["correct"], key)
            grade = row
        review.append(dict(review_id=row["review_id"], query=row["query"], reference=row["reference"],
                           answer=row["answer"], correct=grade["correct"], notes=grade["notes"]))
    raw = [json.loads(line) for line in (LIVE / "live_rows.jsonl").read_text(encoding="utf8").splitlines()]
    scored = apply_review(raw, review, require_complete=True)
    results = summarize_answers(scored)
    baseline = results["modes"]["always_large"]["quality_accuracy"]
    check(baseline and len(results["modes"]) == 9 and len(scored) == 180, "Incomplete live study")
    comparison = []
    for mode in dict.fromkeys(r["mode"] for r in scored):
        items = [r for r in scored if r["mode"] == mode]
        stats = results["modes"][mode]
        check(stats["quality_graded"] == 20 and Counter(r["kind"] for r in items) ==
              dict(seed=5, same=5, different=5, repeat=5), mode)
        comparison.append(dict(mode=mode, correct=sum(r["correct"] for r in items), graded=len(items),
            accuracy_pct=100*stats["quality_accuracy"],
            retention_vs_always_large_pct=100*stats["quality_accuracy"]/baseline,
            distinct_correct_of_15=sum(r["correct"] for r in items if r["kind"] != "repeat"),
            repeats_correct_of_5=sum(r["correct"] for r in items if r["kind"] == "repeat"),
            changed_correct_of_5=sum(r["correct"] for r in items if r["kind"] == "different"),
            incorrect_cache_hits=stats["wrong_answer_hits_observed"], total_cache_hits=stats["cache_hits"]))
    return scored, review, results, comparison


def score_pairs(labels, sections, links):
    mapped = {}
    for tag, link in links.items():
        record = sections[link["section"]][link["id"]]
        field = "human_approved" if tag.startswith("K") else "human_label"
        record.update(review_id=tag, notes=labels[tag]["notes"], **{field: labels[tag][field]})
        mapped[link["section"], link["id"]] = record
    for group in read_json(PILOT / "groups.json"):
        ref = mapped["reference", group["id"]]
        check(all(ref[k] == group[k] for k in KEYS), group["id"])
    scored = read_json(PILOT / "study/scored.json")
    check(len(unique(scored)) == 313, "Missing pair scores")
    for r in scored:
        dataset = r["dataset"]
        if dataset == "pilot":
            ref = mapped["reference", r["group"]]
            kind = r["id"].split(":")[1]
            check(r["query_a"] == ref[kind] and r["query_b"] == ref["seed"], r["id"])
            label = ("equivalent" if kind == "same" else "different") if ref["human_approved"] else None
        else:
            ref = mapped[dataset, r["id"]]
            check(all(r[k] == ref[k] for k in ("query_a", "query_b")), r["id"])
            label = ref["human_label"]
        r.update(human_label=label, review_id=ref["review_id"])
    summary = {}
    for name in ("pilot", "hinglish", "adversarial"):
        rows = [r for r in scored if r["dataset"] == name and r["human_label"] is not None]
        positive = sum(r["human_label"] == "equivalent" for r in rows)
        hits = [r for r in rows if r["served"]]
        false_hits = sum(r["human_label"] == "different" for r in hits)
        summary[name] = dict(graded=len(rows), equivalent=positive, different=len(rows)-positive,
            disagreements=sum(r["human_label"] != r["label"] for r in rows),
            hits=len(hits), false_hits=false_hits, missed_equivalents=positive-len(hits)+false_hits,
            recall=(len(hits)-false_hits)/positive if positive else None)
    return scored, summary


def run(out):
    check(not out.exists(), "Choose a new output directory")
    index = read_json(QUEUE / "index.json")
    archive = read_json(QUEUE / "archived_live_01.json")
    blank, sections = templates(archive, index["pilot"])
    labels, spaces = validate_queue(read_json(QUEUE / "review.json"), blank, index["review_sha256"])
    rows, review, quality, passes = score_live(archive, labels)
    pairs, outcome = score_pairs(labels, sections, index["pilot"])
    summary = dict(reviewed=len(labels), pending=0, original_sha256=index["review_sha256"],
        labelled_sha256=fingerprint(QUEUE / "review.json"), spacing_only=spaces,
        new_answer_grades=Counter(str(r["correct"]) for r in labels.values() if "correct" in r),
        responses_mapped=sum(bool(r["pending_id"]) for r in archive),
        prior_exact_matches=sum(not r["pending_id"] for r in archive),
        correct_responses=sum(r["correct"] for r in rows), responses=len(rows),
        distinct_answer_triples=len({answer_key(r) for r in rows}),
        reference_groups_approved=sum(r["human_approved"] for r in sections["reference"].values()),
        pair_results=outcome, passes=passes)
    out.mkdir(parents=True, exist_ok=False)
    files = dict(summary=summary, live_graded=rows, review=review, quality_summary=quality,
                 pair_decisions=pairs)
    for section, values in sections.items():
        files[section+"_review"] = list(values.values())
    for name, data in files.items():
        with (out / f"{name}.json").open("x", encoding="utf8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
    with (out / "comparison.csv").open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=passes[0])
        writer.writeheader()
        writer.writerows(passes)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    print(json.dumps(run(parser.parse_args().out), indent=2))
