"""Read evaluation records without accepting non-standard JSON values."""
from __future__ import annotations

import json
from pathlib import Path


def _invalid_constant(value):
    raise ValueError(f"Non-finite JSON value: {value}")


def read_records(path: str | Path) -> list[dict]:
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".jsonl":
        rows = [json.loads(line, parse_constant=_invalid_constant)
                for line in text.splitlines() if line.strip()]
    else:
        rows = json.loads(text, parse_constant=_invalid_constant)
    if not isinstance(rows, list) or not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError("Expected a nonempty JSON array or JSONL file of objects.")
    return rows


def write_json(path: str | Path, value) -> None:
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
