"""Prepare or apply human grades to saved live evaluation results."""
import argparse
import json
from pathlib import Path

from eval.io import read_records, write_json
from .grading import apply_review, prepare_review, summarize_answers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--input", required=True, type=Path)
    prepare.add_argument("--output", required=True, type=Path, help="New review JSON file")
    prepare.add_argument("--seed", type=int, default=42)
    apply = commands.add_parser("apply")
    apply.add_argument("--input", required=True, type=Path)
    apply.add_argument("--review", required=True, type=Path)
    apply.add_argument("--output", required=True, type=Path, help="New output directory")
    apply.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    rows = read_records(args.input)
    if args.action == "prepare":
        review = prepare_review(rows, seed=args.seed)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, review)
        print(f"Prepared {len(review)} answers. Edit only correct and notes in {args.output}.")
    else:
        graded = apply_review(rows, read_records(args.review), require_complete=args.require_complete)
        summary = summarize_answers(graded)
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(args.output / "answer_review.json", graded)
        write_json(args.output / "quality_summary.json", summary)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
