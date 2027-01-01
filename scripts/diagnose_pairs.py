"""
See where the errors come from.

    python scripts/diagnose_pairs.py data/pairs/from_groups.json
        guard report only (no model): which equivalent pairs it wrongly stops, and why
    python scripts/diagnose_pairs.py data/pairs/from_groups.json --verifier nli:cross-encoder/nli-MiniLM2-L6-H768 --threshold 0.9
        also lists the different pairs that pass the guard and score at or above the threshold (the wrong hits)
    python scripts/diagnose_pairs.py data/pairs/from_groups.json --scores data/pairs/ft_oof_scores.json --threshold 0.99
        the same, using the honest out-of-fold scores of the fine-tuned verifier (no model needed)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.tuning.compare import parse_spec  # noqa: E402
from app.tuning.diagnose import format_guard_report, format_wrong_served, guard_report, wrong_served  # noqa: E402
from app.tuning.finetune import load_pairs  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs")
    ap.add_argument("--verifier", help="cross_encoder:<model or folder> or nli:<model>")
    ap.add_argument("--scores", help="saved scores (data/pairs/ft_oof_scores.json) instead of running a verifier")
    ap.add_argument("--threshold", type=float, default=0.9)
    ap.add_argument("--limit", type=int, default=40)
    a = ap.parse_args()
    pairs = load_pairs(a.pairs)
    print(format_guard_report(guard_report(pairs)))
    if a.scores:
        from app.tuning.finetune import load_score_lookup
        print("\n" + format_wrong_served(wrong_served(pairs, load_score_lookup(a.scores), a.threshold), a.limit))
    elif a.verifier:
        kind, model = parse_spec(a.verifier)
        if kind == "nli":
            from app.verifier.nli import DEFAULT_NLI_MODEL, NLIVerifier
            v = NLIVerifier(model_name=model or DEFAULT_NLI_MODEL, pass_threshold=0.0)
        else:
            from app.verifier.cross_encoder import CrossEncoderVerifier
            v = CrossEncoderVerifier(model_name=model, pass_threshold=0.0)
        try:
            rows = wrong_served(pairs, lambda x, y: v.check(new_query=x, cached_query=y).score, a.threshold)
        finally:
            v.close()
        print("\n" + format_wrong_served(rows, a.limit))
    return 0


if __name__ == "__main__":
    sys.exit(main())