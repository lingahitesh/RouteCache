"""Score a development-only query-pair canary offline, without starting a tuner."""
import argparse
from collections import Counter
from dataclasses import fields
import hashlib
import json
import os
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[1] / "data/canary/semantic_dev.json"


def evaluate(path):
    from app.pair_schema import development_pairs, pair_key
    from app.embeddings.embedder import Embedder
    from app.verifier.cross_encoder import CrossEncoderVerifier
    from app.tuning.optimizer import TuneParams
    from app.tuning.safety import AutoGuard
    from app.tuning.wiring import _development_canary
    from config.config import load_config

    cfg = load_config()
    pairs = development_pairs(path)
    questions = [q for pair in pairs for q in pair_key(pair)]
    if any(p.get("dataset_split") != "development" for p in pairs):
        raise ValueError("Each pair must explicitly belong to development")
    if len(set(questions)) != len(questions):
        raise ValueError("Use distinct questions for every canary case")
    counts = Counter(p["label"] for p in pairs)
    if set(counts) != {"equivalent", "different"}:
        raise ValueError("Canary needs positive and negative examples")
    base = cfg.cache.t_low, cfg.cache.t_high
    keys = {f.name for f in fields(TuneParams)}
    params = TuneParams(ceiling=cfg.decision.wrong_hit_ceiling,
                        **{k: v for k, v in cfg.tuning.model_dump().items() if k in keys})
    embedder = Embedder()
    verifier = CrossEncoderVerifier()
    try:
        verifier.warmup()
        canary = _development_canary(str(path.resolve()), embedder.embed, verifier)
        status, stats = AutoGuard(base, params, canary).check(base)
    finally:
        verifier.close()
    return dict(scope="offline fixed-threshold pair check only", thresholds=base,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(), pairs=dict(counts),
                ceiling=params.ceiling, status=status, **stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, default=DEFAULT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("Choose a new output file")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    result = json.dumps(evaluate(args.pairs), indent=2)
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            f.write(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
