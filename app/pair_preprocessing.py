"""Shared token-length settings for pair training, calibration and serving."""

import json
from pathlib import Path


# Existing RouteCache fine-tunes and OOF scores used this pair length.
DEFAULT_PAIR_MAX_LENGTH = 96
SETTINGS_FILE = "routecache_preprocessing.json"


def validate_max_length(value: int) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError("Pair max_length must be a positive integer.")
    return value


def load_pair_max_length(model_dir: str | Path) -> int:
    path = Path(model_dir) / SETTINGS_FILE
    if not path.is_file():
        return DEFAULT_PAIR_MAX_LENGTH
    settings = json.loads(path.read_text(encoding="utf-8"))
    return validate_max_length(settings["max_length"])


def save_pair_max_length(model_dir: str | Path, max_length: int) -> None:
    path = Path(model_dir) / SETTINGS_FILE
    path.write_text(
        json.dumps({"max_length": validate_max_length(max_length)}, indent=2) + "\n",
        encoding="utf-8",
    )
