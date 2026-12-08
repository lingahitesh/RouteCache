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

from app.tuning.calibrate import calibration_report, format_report  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs", nargs="?", default="data/calibration_seed_pairs.json")
    ap.add_argument("--ceiling", type=float, default=None, help="max wrong-answer rate (default: decision.wrong_hit_ceiling)")
    ap.add_argument("--min-served", type=int, default=20)
    ap.add_argument("--no-verifier", action="store_true")
    ap.add_argument("--report", help="write the full report as JSON")
    a = ap.parse_args()

    path = Path(a.pairs)
    if "eval/stress_sets" in path.resolve().as_posix():
        print("Refusing to calibrate on the held-out evaluation set.")
        return 2
    pairs = json.loads(path.read_text(encoding="utf-8"))

    from config.config import load_config
    from app.embeddings.embedder import Embedder
    cfg = load_config()
    emb = Embedder()
    verify = None
    if not a.no_verifier:
        from app.verifier import create_verifier
        ver = create_verifier()
        verify = lambda x, y: ver.check(new_query=x, cached_query=y).score        # noqa: E731
    report = calibration_report(pairs, emb.embed, verify, a.ceiling if a.ceiling is not None else cfg.decision.wrong_hit_ceiling, a.min_served)
    print(format_report(report))
    print(f"\nCurrent config: t_low={cfg.cache.t_low} t_high={cfg.cache.t_high} verifier.pass_threshold={cfg.verifier.pass_threshold}")
    if a.report:
        Path(a.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
