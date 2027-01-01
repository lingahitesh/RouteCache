"""Local model diagnostics for a prepared RouteCache pilot. No generation calls."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"


def save(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--hinglish", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    from eval.finalization import read_json, verify_frozen, fingerprint
    verify_frozen(args.run)
    inputs = {"pilot": args.run / "pairs.json", "hinglish": args.hinglish,
              "adversarial": ROOT / "eval/stress_sets/adversarial_pairs.json"}
    rows = []
    for name, path in inputs.items():
        for i, item in enumerate(read_json(path)):
            rows.append({**item, "dataset": name, "id": item.get("id", f"{name}-{i+1:02}")})
    if len(set(r["id"] for r in rows)) != len(rows):
        raise ValueError("Duplicate pair ID")
    args.output.mkdir(parents=True, exist_ok=False)
    from app.decision import create_decision_policy
    from app.embeddings.embedder import Embedder
    from app.risk.risk import extract
    from app.router.features import extract_router_features
    from app.verifier.nli import DEFAULT_NLI_MODEL
    from app.verifier.nli_math import bidirectional_entailment, entailment_index
    from app.verifier.cross_encoder import STCrossEncoder, _id2label
    from config.config import load_config
    from scripts.check_config_on_pairs import check_pairs
    from huggingface_hub import snapshot_download
    cfg = load_config()
    embedder = Embedder()
    policy = create_decision_policy()
    try:
        report = check_pairs(rows, embedder.embed, policy, cfg,
                             progress=lambda i,n: print(i,n,flush=True) if i%50==0 else None)
        actual = report.pop("rows")
        for item, scored in zip(rows, actual, strict=True):
            item.update(scored)
        pilot = [json.loads(s) for s in (args.run / "offline_rows.jsonl").read_text(encoding="utf8").splitlines()]
        assert [(r["id"], r["action"]) for r in rows if r["dataset"]=="pilot"] == [
            (r["id"], r["action"]) for r in pilot]
        save(args.output / "policy.json", rows)
        queries = read_json(args.run / "workload.json")
        for q in queries:
            text = q["query"]
            risk = extract(text, cfg.risk.features)
            q["p_large"] = policy.router.predict(extract_router_features(text, risk))
        save(args.output / "routes.json", queries)
        # Score even blocked pairs to isolate discrimination from eligibility rules.
        for i, row in enumerate(rows):
            row["raw_cross_encoder"] = policy.verifier._predict_with_timeout(row["query_a"], row["query_b"])
            if i%50==0:
                print("DeBERTa", i, flush=True)
        save(args.output / "cross_encoder.json", [r["raw_cross_encoder"] for r in rows])
    finally:
        policy.verifier.close()
    local = Path(snapshot_download(DEFAULT_NLI_MODEL, local_files_only=True))
    nli = STCrossEncoder(str(local), max_length=512)
    ent = entailment_index(_id2label(nli))
    directed = [(r[a], r[b]) for r in rows for a,b in
                (("query_a", "query_b"), ("query_b", "query_a"))]
    scores = nli.predict(directed, batch_size=12, show_progress_bar=False)
    for row, fwd, back in zip(rows, scores[::2], scores[1::2], strict=True):
        row["raw_nli"] = min(bidirectional_entailment(fwd, back, ent))
    save(args.output / "scored.json", rows)
    save(args.output / "sources.json", {
        "inputs": {k: fingerprint(v) for k,v in inputs.items()},
        "manifest": fingerprint(args.run / "manifest.json"),
        "script": fingerprint(Path(__file__)), "nli": DEFAULT_NLI_MODEL,
        "nli_snapshot": local.name, "entailment_index": ent,
        "nli_weights": fingerprint(local / "model.safetensors"),
        "scope": "Supplied large-tier candidates. Raw scores bypass the guard. No answers generated."})
    print("Scored", len(rows), "pairs")


if __name__ == "__main__":
    main()
