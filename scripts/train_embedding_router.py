"""
Train the embedding router from data/router_labels_v2.json and save it where config.router.model_path points.

    python scripts/train_embedding_router.py [labels.json]

No API calls. It picks the regularisation strength by cross-validation, reports what the router can and cannot do at several
thresholds (read these before choosing router.threshold), and saves the model only if the cross-validated AUROC is >= 0.65.
Afterwards set  router.model: "embedding_logistic"  in config/config.yaml and restart the server.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.tuning.router_experiment import choose_C, format_operating_points, load_labels, oof_probabilities, operating_points  # noqa: E402
from config.config import load_config  # noqa: E402

MIN_AUROC = 0.65


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    path = sys.argv[1] if len(sys.argv) > 1 else str(root / "data" / "router_labels_v2.json")
    rows = load_labels(path)
    y = np.array([r["label"] for r in rows])
    print(f"{len(rows)} labelled queries ({int(y.sum())} 'large needed', {int((1 - y).sum())} 'small ok')")
    from app.embeddings.embedder import Embedder
    from app.router.embedding_router import EmbeddingRouter
    E = Embedder().embed_batch([r["query"] for r in rows]).astype(np.float64)

    C, cv = choose_C(E, y)
    print(f"\nBest regularisation C={C}: cross-validated AUROC {cv['auroc']:.3f} (+/-{cv['auroc_sd']:.3f})")
    print("\nWhat the router does at each threshold (out-of-fold, so honest):")
    print(format_operating_points(operating_points(y, oof_probabilities(E, y, C))))
    print("\nPick the row whose 'hard queries wrongly to small' you can live with; that threshold goes in config router.threshold.")

    config = load_config()
    if cv["auroc"] < MIN_AUROC:
        print(f"\nNOT saved: AUROC {cv['auroc']:.3f} < {MIN_AUROC}. {config.router.model_path} was left untouched.")
        return 1
    router = EmbeddingRouter()
    router.train(E, y, C)
    router.save()
    print(f"\nSaved to {config.router.model_path}. Next: set router.model to \"embedding_logistic\" in config/config.yaml and restart.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
