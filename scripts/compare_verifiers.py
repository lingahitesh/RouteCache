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

    path = Path(a.pairs)
    if "eval/stress_sets" in path.resolve().as_posix():
        print("Refusing to compare verifiers on the held-out evaluation set.")
        return 2
    pairs = json.loads(path.read_text(encoding="utf-8"))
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
        Path(a.report).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
