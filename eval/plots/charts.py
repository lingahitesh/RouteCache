"""Plot observed candidate outcomes and matched live comparisons."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from eval.io import write_json
from eval.judge import summarize_answers, validate_rows


def _pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _save(figure, directory, name):
    for extension in ("png", "svg"):
        figure.savefig(directory / f"{name}.{extension}", dpi=180,
                       metadata={"Date": None} if extension == "svg" else {})


def _digest(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


def plot_pairs(rows: list[dict], output: str | Path) -> dict:
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected nonempty candidate-pair results")
    counts = {label: {"served": 0, "guard_blocked": 0, "other_rejection": 0, "errors": 0}
              for label in ("equivalent", "different")}
    ids = set()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("label"), str) or row["label"] not in counts or type(row.get("served")) is not bool:
            raise ValueError("Pair rows require an equivalent/different label and boolean served")
        identity = row.get("id")
        if not isinstance(identity, str) or not identity or identity in ids:
            raise ValueError("Pair IDs must be nonempty and unique")
        ids.add(identity)
        if row["served"] and (row.get("error") or row.get("conflict")):
            raise ValueError("A failed or guard-blocked pair cannot also be served")
        bucket = ("errors" if row.get("error") else "served" if row["served"] else
                  "guard_blocked" if row.get("conflict") else "other_rejection")
        counts[row["label"]][bucket] += 1
    accepted = sum(item["served"] for item in counts.values())
    equivalent = sum(counts["equivalent"].values())
    summary = {"scope": "Supplied candidate pairs; not retrieval or generated-answer grading.",
               "input_sha256": _digest(rows), "n_pairs": len(rows), "outcomes": counts,
               "served": accepted, "wrong": counts["different"]["served"],
               "wrong_pair_rate_per_hit": counts["different"]["served"] / accepted if accepted else None,
               "reusable_pair_recall": counts["equivalent"]["served"] / equivalent if equivalent else None}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    left = [0, 0]
    for field, label, color in [("served", "Reused", "#177e89"), ("guard_blocked", "Guard blocked", "#d69b34"),
                                ("other_rejection", "Other rejection", "#a0acb8"), ("errors", "Errors", "#c14543")]:
        values = [counts[key][field] for key in counts]
        bars = ax.barh(["Equivalent", "Different"], values, left=left, label=label, color=color)
        ax.bar_label(bars, labels=[str(value) if value else "" for value in values], label_type="center")
        left = [previous + value for previous, value in zip(left, values)]
    ax.set(xlabel="Recorded candidate pairs", title="Candidate-pair outcomes")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.16), ncol=4, frameon=False)
    _save(fig, output, "pair_outcomes")
    plt.close(fig)
    write_json(output / "summary.json", summary)
    return summary


def _matched_modes(rows):
    identities = {}
    for row in rows:
        identities.setdefault(row["mode"], {})[row["id"]] = tuple(row.get(key) for key in ("query", "reference", "group"))
    reference = list(next(iter(identities.values())).items())
    if any(list(items.items()) != reference for items in identities.values()):
        raise ValueError("Comparison modes must contain the same ordered request IDs, queries, references and groups")


def plot_live(rows: list[dict], output: str | Path) -> dict:
    validate_rows(rows)
    _matched_modes(rows)
    summary = summarize_answers(rows)
    summary["input_sha256"] = _digest(rows)
    modes = list(summary["modes"])
    metrics = [summary["modes"][mode] for mode in modes]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    plt = _pyplot()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    panels = [("reported_cost_usd", 1, "Configured-price cost (completed requests)", "USD"),
              ("client_p95_ms", 1, "Client latency p95 (completed requests)", "Milliseconds"),
              ("quality_accuracy", 100, "Accuracy of graded answers", "%"),
              ("wrong_answer_rate_per_hit", 100, "Wrong answers per cache hit", "%")]
    labels = [f"{mode}\nn={item['completed']}; errors={item['errors']}" for mode, item in zip(modes, metrics)]
    for ax, (field, scale, title, unit) in zip(axes.flat, panels):
        for index, item in enumerate(metrics):
            value = item[field]
            if value is None:
                ax.text(index, .05, "not measured", rotation=90, ha="center", va="bottom",
                        transform=ax.get_xaxis_transform(), color="#666666")
            else:
                ax.bar(index, value * scale, color="#177e89")
                if value == 0:
                    ax.annotate("0", (index, 0), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9)
                if field == "quality_accuracy" and item["quality_status"] != "complete":
                    ax.annotate(f"partial: {item['quality_graded']}/{item['completed']}", (index, value * scale),
                                xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8)
        ax.set(xticks=range(len(modes)), xticklabels=labels, title=title, ylabel=unit)
        ax.set_xlim(-.6, len(modes) - .4)
        ax.tick_params(axis="x", labelrotation=25, labelsize=8)
        if scale == 100:
            ax.set_ylim(0, 110)
    fig.suptitle("Recorded evaluation modes; missing grades remain unmeasured")
    _save(fig, output, "comparison")
    plt.close(fig)

    complete = len(modes) >= 2 and all(item["errors"] == 0 and item["quality_status"] == "complete" for item in metrics)
    if complete:
        points = [(item["reported_cost_usd"], item["wrong_answer_rate_per_request"] * 100, mode)
                  for mode, item in zip(modes, metrics)]
        frontier = [point for point in points if not any(
            other[0] <= point[0] and other[1] <= point[1] and (other[0] < point[0] or other[1] < point[1])
            for other in points)]
        frontier.sort()
        fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
        ax.scatter([p[0] for p in points], [p[1] for p in points], color="#177e89")
        for index, (cost, wrong, name) in enumerate(points):
            ax.annotate(name, (cost, wrong), xytext=(6, 6 + 10 * (index % 2)), textcoords="offset points", fontsize=9)
        ax.plot([p[0] for p in frontier], [p[1] for p in frontier], color="#d69b34", linestyle="--",
                label="Non-dominated recorded modes")
        ax.set(xlabel="Total configured-price cost (USD)", ylabel="Wrong cached answers / attempted requests (%)",
               title="Observed cost–wrong-hit trade-off")
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False)
        _save(fig, output, "cost_wrong_hit")
        plt.close(fig)
        summary["frontier"] = {"status": "plotted", "modes": [p[2] for p in frontier],
                               "scope": "Only recorded modes; no global optimality or confidence guarantee."}
    else:
        summary["frontier"] = {"status": "not_measured", "reason": "Needs at least two matched modes, complete answer grades and no failed requests."}
    write_json(output / "summary.json", summary)
    return summary
