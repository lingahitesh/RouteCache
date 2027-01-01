"""
Calibrate t_low / t_high / the verifier pass-threshold from labelled pairs. Run from the project root.

    python scripts/calibrate.py                                   # the starter set data/calibration_seed_pairs.json
    python scripts/calibrate.py data/my_pairs.json --ceiling 0.02 --report data/calibration_report.json
    python scripts/calibrate.py data/my_pairs.json --no-verifier  # similarity thresholds only (faster)

Pairs file: [{"query_a": "...", "query_b": "...", "label": "equivalent" | "different", "category": "optional"}]
Never point this at your held-out evaluation set (eval/stress_sets): tuning on it makes the final numbers meaningless.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.pair_schema import check_development_path, development_pairs
from app.tuning.calibrate import calibration_report, format_report  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs", nargs="?", default="data/calibration_seed_pairs.json")
    ap.add_argument("--ceiling", type=float, default=None, help="max wrong-answer rate (default: decision.wrong_hit_ceiling)")
    ap.add_argument("--min-served", type=int, default=20)
    ap.add_argument("--no-verifier", action="store_true")
    ap.add_argument("--scores", help="saved verifier scores (e.g. data/pairs/ft_oof_scores.json from finetune_verifier.py --cv) instead of running a verifier")
    ap.add_argument("--no-guard", action="store_true", help="measure without the parity guard (to see what the guard costs and saves; do not deploy on this)")
    ap.add_argument("--report", help="write the full report as JSON")
    a = ap.parse_args()

    pairs = development_pairs(a.pairs)
    if a.scores:
        check_development_path(a.scores)
    if a.report and Path(a.report).exists():
        ap.error("Choose a new report file")

    from config.config import load_config
    from app.embeddings.embedder import Embedder
    cfg = load_config()
    emb = Embedder()
    verify = None
    if a.scores:
        from app.tuning.finetune import load_score_lookup
        verify = load_score_lookup(a.scores)
        print(f"Using saved verifier scores from {a.scores}")
    elif not a.no_verifier:
        from app.verifier import create_verifier
        ver = create_verifier()
        verify = lambda x, y: ver.check(new_query=x, cached_query=y).score        # noqa: E731
    if a.no_guard and verify is not None:
        from app.tuning.calibrate import unscored_guard_pairs
        missing = unscored_guard_pairs(pairs, verify)
        if missing:
            print(f"--no-guard cannot be judged: {missing} pairs the guard stops have no verifier score (saved scores skip them).\n"
                  "Re-run finetune_verifier.py with --cv K --score-all to score every pair, then calibrate again.")
            return 2
    report = calibration_report(pairs, emb.embed, verify, a.ceiling if a.ceiling is not None else cfg.decision.wrong_hit_ceiling, a.min_served,
                                use_guard=not a.no_guard)
    if a.no_guard:
        print("NOTE: parity guard switched OFF for this measurement.")
    print(format_report(report))
    print(f"\nCurrent config: t_low={cfg.cache.t_low} t_high={cfg.cache.t_high} verifier.pass_threshold={cfg.verifier.pass_threshold}")
    if a.report:
        with Path(a.report).open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
