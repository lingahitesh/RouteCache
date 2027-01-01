"""Probe raw model scores and guarded verifier verdicts without provider calls."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    from app.verifier import create_verifier
    from app.risk.parity import candidate_conflict

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    pairs = [
        ("uppercase_question", "Is the character q an uppercase letter? Answer yes or no.",
         "Is the character Q an uppercase letter? Answer yes or no.", False),
        ("uppercase_question_reverse", "Is the character Q an uppercase letter? Answer yes or no.",
         "Is the character q an uppercase letter? Answer yes or no.", False),
        ("quoted_code", 'What does "a".islower() return?', 'What does "A".islower() return?', False),
        ("ordinary_capitalization", "What is a UUID?", "what is a uuid?", True),
        ("identical", "Is the character Q an uppercase letter? Answer yes or no.",
         "Is the character Q an uppercase letter? Answer yes or no.", True),
    ]
    verifier = create_verifier()
    rows = []
    with args.out.open("x", encoding="utf-8") as stream:
        try:
            for name, query, cached, equivalent in pairs:
                # Deliberately score BEFORE the deterministic guard, so the test
                # distinguishes model capability from a rule-based rejection.
                score = verifier._predict_with_timeout(query, cached)
                result = verifier.check(query, cached)
                row = {
                    "name": name, "query": query, "cached_query": cached,
                    "equivalent": equivalent, "raw_model_score": score,
                    "threshold": verifier.pass_threshold,
                    "raw_model_verdict": "SAFE" if score >= verifier.pass_threshold else "UNSAFE",
                    "guard_reason": candidate_conflict(query, cached),
                    "guarded_verdict": result.verdict, "guarded_detail": result.detail,
                }
                rows.append(row)
                print(json.dumps(row), flush=True)
            json.dump(rows, stream, indent=2)
            stream.write("\n")
        finally:
            verifier.close()


if __name__ == "__main__":
    main()
