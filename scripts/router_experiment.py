"""
Find out, from your own labels, what a router can learn from. Offline: no API calls, no training run, nothing is saved.

    python scripts/router_experiment.py                      # uses data/router_labels_v2.json
    python scripts/router_experiment.py path/to/labels.json

Needs the embedding model (the same one the cache uses). Takes about a minute for a few hundred queries.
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
