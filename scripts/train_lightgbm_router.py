"""Train a separate optional router artifact without changing serving settings."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.router.features import extract_router_features
from app.router.lightgbm import LightGBMRouter
from app.tuning.router_experiment import load_labels
from config.config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New project-local artifact path")
    args = parser.parse_args()
    destination = args.output.resolve()
    active = Path(load_config().router.model_path)
    active = (active if active.is_absolute() else ROOT / active).resolve()
    if destination == active or destination.exists() or not destination.is_relative_to(ROOT):
        parser.error("Choose a new project-local path different from the active router artifact.")
    rows = load_labels(str(args.labels))
    features = np.array([extract_router_features(row["query"]).to_vector() for row in rows])
    router = LightGBMRouter(model_path=str(destination))
    summary = router.train(features, np.array([row["label"] for row in rows]))
    router.save()
    print(json.dumps({**summary, "artifact": str(destination), "enabled": False}, indent=2))


if __name__ == "__main__":
    main()
