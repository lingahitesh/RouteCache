"""
Compare router features by cross-validation without saving a model or calling a provider.

    python scripts/router_experiment.py                      # uses data/router_labels_v2.json
    python scripts/router_experiment.py path/to/labels.json

Uses the configured cache embedding model.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.tuning.router_experiment import compare, format_comparison, load_labels  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("labels", nargs="?", default=str(Path(__file__).resolve().parents[1] / "data" / "router_labels_v2.json"))
    a = ap.parse_args()
    rows = load_labels(a.labels)
    print(f"Loaded {len(rows)} labelled queries from {a.labels}")
    from app.embeddings.embedder import Embedder
    emb = Embedder()
    print(format_comparison(compare(rows, emb.embed_batch)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
