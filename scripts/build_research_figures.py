"""Rebuild report figures and tables from curated historical evidence, offline."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "release/research_evidence"
OUTPUT = EVIDENCE / "figures"


def main():
    sources = json.loads((EVIDENCE / "sources.json").read_text(encoding="utf-8"))
    for name, expected in sources["files"].items():
        data = (EVIDENCE / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected["sha256"]:
            raise ValueError(f"Evidence checksum mismatch: {name}")
    before = json.loads((EVIDENCE / "pilot_before.json").read_text())
    after = json.loads((EVIDENCE / "pilot_after.json").read_text())
    rows = [json.loads(line) for line in (EVIDENCE / "pilot_after_rows.jsonl").read_text().splitlines()]
    assert len(rows) == after["n_pairs"] == before["n_pairs"] == 48
    assert sum(row["served"] for row in rows) == after["served"]
    assert sum(row["served"] and row["label"] == "different" for row in rows) == after["wrong"]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "svg.hashsalt": "routecache-pilot"})

    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    x = np.arange(2)
    correct = [run["served"] - run["wrong"] for run in (before, after)]
    wrong = [run["wrong"] for run in (before, after)]
    bars = ax.bar(x - .18, correct, .36, label="Correct reuse", color="#177e89")
    ax.bar_label(bars, padding=3)
    bars = ax.bar(x + .18, wrong, .36, label="Wrong reuse", color="#c14543")
    ax.bar_label(bars, padding=3)
    ax.set(xticks=x, xticklabels=["Original pilot", "After case repair"], ylabel="Accepted candidate pairs", ylim=(0, 8.5), title="Case repair: correct reuse retained; observed wrong reuse removed")
    ax.legend(loc="upper right", frameon=False)
    ax.text(.5, -.18, "Same 48 synthetic pairs (24 equivalent, 24 different). Development regression, not a holdout.", transform=ax.transAxes, ha="center", fontsize=9)
    for suffix in ("png", "svg"):
        fig.savefig(OUTPUT / f"pilot_reuse.{suffix}", dpi=180, metadata={"Date": None} if suffix == "svg" else {})
    plt.close(fig)

    table = []
    for label in ("equivalent", "different"):
        subset = [row for row in rows if row["label"] == label]
        assert len(subset) == 24
        assert all(not row["served"] for row in subset if row["conflict"])
        table.append({"label": label, "pairs": len(subset), "served": sum(row["served"] for row in subset), "guard_blocked": sum(bool(row["conflict"]) for row in subset), "other_not_served": sum(not row["served"] and not row["conflict"] for row in subset)})
    with (EVIDENCE / "pilot_outcomes.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
    left = np.zeros(2)
    for field, label, color in [("served", "Reused", "#177e89"), ("guard_blocked", "Guard blocked", "#d69b34"), ("other_not_served", "Other rejection", "#a0acb8")]:
        values = np.array([row[field] for row in table])
        bars = ax.barh(["Equivalent", "Different"], values, left=left, label=label, color=color)
        ax.bar_label(bars, labels=[str(value) if value else "" for value in values], label_type="center")
        left += values
    ax.set(xlim=(0, 24), xlabel="Candidate pairs (24 per label)", title="Repaired pilot: conservative reuse leaves valid paraphrases unused")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.16), ncol=3, frameon=False)
    for suffix in ("png", "svg"):
        fig.savefig(OUTPUT / f"pilot_outcomes.{suffix}", dpi=180, metadata={"Date": None} if suffix == "svg" else {})
    plt.close(fig)

    reasons = sorted({row["conflict"] for row in rows if row["conflict"]})
    with (EVIDENCE / "guard_reasons.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["reason", "equivalent_blocked", "different_blocked"])
        for reason in reasons:
            writer.writerow([reason, *[sum(row["conflict"] == reason and row["label"] == label for row in rows) for label in ("equivalent", "different")]])
    print("Verified six evidence files; rebuilt two PNG/SVG figures and two CSV tables. No model or provider calls.")


if __name__ == "__main__":
    main()
