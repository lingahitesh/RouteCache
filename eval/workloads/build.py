"""Build query sequences without rewriting case, literals or reference answers."""
from __future__ import annotations

import hashlib
import random
from collections import Counter
from pathlib import Path

from eval.finalization import load_groups, workload
from eval.io import write_json


def build_workload(groups: list[dict], *, seed: int = 42, shuffle: bool = False,
                   repeats: int = 0) -> list[dict]:
    """Keep each group's seed before its paraphrase, different query and repeats."""
    if type(repeats) is not int or repeats < 0:
        raise ValueError("repeats must be a nonnegative integer")
    if type(seed) is not int or type(shuffle) is not bool:
        raise ValueError("seed must be an integer and shuffle a boolean")
    if not isinstance(groups, list) or not groups:
        raise ValueError("Expected nonempty labelled groups")
    ids, queries = set(), set()
    for group in groups:
        for field in ("id", "topic", "seed", "same", "different", "reference_seed", "reference_different"):
            if not isinstance(group, dict) or not isinstance(group.get(field), str) or not group[field].strip():
                raise ValueError(f"Missing nonempty group field: {field}")
        if group["id"] in ids:
            raise ValueError("Repeated group ID")
        ids.add(group["id"])
        for field in ("seed", "same", "different"):
            if group[field] in queries:
                raise ValueError("Repeated exact query across evaluation groups")
            queries.add(group[field])
    ordered = list(groups)
    if shuffle:
        random.Random(seed).shuffle(ordered)
    rows = []
    for group in ordered:
        block = workload([group])
        seed_id = block[0]["id"]
        for item in block:
            rows.append({**item, "parent_id": None if item["kind"] == "seed" else seed_id})
        for index in range(repeats):
            rows.append({**block[0], "id": f"{group['id']}:repeat:{index + 1}",
                         "kind": "repeat", "parent_id": seed_id})
    return rows


def save_workload_bundle(dataset: str | Path, output: str | Path, *, seed: int = 42,
                         shuffle: bool = False, repeats: int = 0) -> dict:
    dataset, output = Path(dataset), Path(output)
    source = dataset.read_bytes()
    groups = load_groups(dataset)
    rows = build_workload(groups, seed=seed, shuffle=shuffle, repeats=repeats)
    manifest = {
        "dataset_name": dataset.name, "dataset_sha256": hashlib.sha256(source).hexdigest(),
        "seed": seed, "shuffle_groups": shuffle, "repeats_per_group": repeats,
        "groups": len(groups), "requests": len(rows),
        "kinds": dict(Counter(row["kind"] for row in rows)),
        "scope": "Sequence generation only; source labels and references require independent review.",
    }
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "workload.json", rows)
    manifest["workload_sha256"] = hashlib.sha256((output / "workload.json").read_bytes()).hexdigest()
    write_json(output / "manifest.json", manifest)
    return manifest
