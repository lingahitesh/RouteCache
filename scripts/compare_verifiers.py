"""
Compare verifiers on labelled pairs and pick one by evidence, not by guess. Run from the project root.

    python scripts/compare_verifiers.py data/pairs/dev.json \
        cross_encoder:cross-encoder/stsb-TinyBERT-L-4 \
        cross_encoder:cross-encoder/quora-distilroberta-base \
        nli:cross-encoder/nli-MiniLM2-L6-H768

Models download on first use (needs internet; they are cached afterwards). Use dev pairs, never eval/stress_sets.
Use --limit while testing the setup; use the full dev set for a decision (at least a few hundred guard-passing pairs).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.pair_schema import development_pairs
from app.tuning.compare import compare, format_comparison, parse_spec  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs")
    ap.add_argument("specs", nargs="+", help="cross_encoder:<model> or nli:<model>")
    ap.add_argument("--ceiling", type=float, default=None)
    ap.add_argument("--min-served", type=int, default=20)
    ap.add_argument("--limit", type=int, default=None, help="use only the first N pairs")
    ap.add_argument("--report", help="write the rows as JSON")
    a = ap.parse_args()

    pairs = development_pairs(a.pairs)
    if a.report and Path(a.report).exists():
        ap.error("Choose a new report file")
    if a.limit:
        pairs = pairs[: a.limit]

    from config.config import load_config
    ceiling = a.ceiling if a.ceiling is not None else load_config().decision.wrong_hit_ceiling

    verifiers, scorers = [], {}
    try:
        for spec in a.specs:
            kind, model = parse_spec(spec)
            if kind == "nli":
                from app.verifier.nli import NLIVerifier, DEFAULT_NLI_MODEL
                v = NLIVerifier(model_name=model or DEFAULT_NLI_MODEL, pass_threshold=0.0)
            else:
                from app.verifier.cross_encoder import CrossEncoderVerifier
                v = CrossEncoderVerifier(model_name=model, pass_threshold=0.0)
            verifiers.append(v)
            scorers[f"{kind}:{v.model_name}"] = (lambda v: lambda x, y: v.check(new_query=x, cached_query=y).score)(v)
        rows = compare(pairs, scorers, ceiling, a.min_served)
    finally:
        for v in verifiers:
            v.close()
    print(format_comparison(rows, ceiling))
    if a.report:
        with Path(a.report).open("x", encoding="utf-8") as stream:
            json.dump(rows, stream, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
