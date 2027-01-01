"""Check both live load runs and draw the comparison without contacting providers."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter, StrMethodFormatter


HERE = Path(__file__).resolve().parent
RUNS = (HERE.parent / "load_01", HERE)
LABELS = {"cold_50": "Cold · 50", "serial": "Serial · 5", "warm_10": "Warm · 10",
          "warm_50": "Warm · 50", "mixed_15": "Mixed · 15"}
INK, MUTED, GRID = "#102B42", "#435B70", "#DBE5EC"
COLORS = ("#536E9C", "#007666")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load():
    comparison = read_csv(HERE / "comparison.csv")
    if [r["phase"] for r in comparison] != list(LABELS):
        raise ValueError("Unexpected phase order")
    groups = []
    for folder, prefix in zip(RUNS, ("before_", "after_")):
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        rows = read_csv(folder / "requests.csv")
        attempts = json.loads((folder / "attempts.json").read_text(encoding="utf-8"))
        if len(rows) != 130 or len(attempts) != summary["provider_attempts"]:
            raise ValueError(f"Unexpected sample size in {folder}")
        if any(r["status"] != "200" or r["answer"].strip().casefold() != r["expected"].casefold()
               for r in rows):
            raise ValueError(f"Unexpected response in {folder}")
        phases = {k: [r for r in rows if r["phase"] == k] for k in LABELS}
        for line in comparison:
            name = line["phase"]
            phase = summary["phases"][name]
            batch = phases[name]
            times = sorted(float(r["client_ms"]) for r in batch)
            n = len(batch)
            if n != phase["requests"] or n != int(line["requests"]) or not n:
                raise ValueError(f"Wrong sample count for {name}")
            if Counter(r["cache"] for r in batch) != phase["cache"]:
                raise ValueError(f"Cache outcomes disagree in {name}")
            values = {"p50_ms": times[math.ceil(n * .5) - 1],
                      "p95_ms": times[math.ceil(n * .95) - 1],
                      "success_per_second": n / phase["seconds"],
                      "provider_attempts": sum(a["phase"] == name for a in attempts)}
            for key, value in values.items():
                if not (math.isclose(value, phase[key]) and math.isclose(value, float(line[prefix + key]))):
                    raise ValueError(f"Inconsistent {folder.name} {name} {key}")
        groups.append(phases)
    for name in LABELS:
        for a, b in zip(groups[0][name], groups[1][name], strict=True):
            if any(a[k] != b[k] for k in ("key", "kind", "system", "query", "expected")):
                raise ValueError(f"Workloads differ in {name}")
    return comparison, groups


def page(title, caption, height):
    fig = plt.figure(figsize=(12, height), facecolor="white")
    fig.add_artist(Rectangle((.028, .862), .004, .097, transform=fig.transFigure, color=COLORS[1]))
    fig.text(.047, .915, title, fontsize=18, weight="bold", color=INK)
    fig.text(.047, .858, caption, fontsize=11, color=MUTED)
    handles = [Line2D([], [], color=c, lw=6, solid_capstyle="round") for c in COLORS]
    fig.legend(handles, ["Original", "Rerun"], ncol=2, frameon=False, labelcolor=INK,
               loc="upper right", bbox_to_anchor=(.978, .97), handlelength=1.2, columnspacing=1.6)
    return fig


def style(ax, title):
    ax.set_title(title, loc="left", pad=14, fontsize=12, color=INK, weight="bold")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8, labelcolor=MUTED)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, lw=.8)
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))


def overview(data):
    warm = next(row for row in data if row["phase"] == "warm_50")
    ratio = float(warm["after_success_per_second"]) / float(warm["before_success_per_second"])
    fig = page(f"Warm throughput reached {ratio:.2f}× its original rate",
               "Same 130 requests in each run. Each phase ran once on a single local worker.", 6.1)
    for left, field, title, limit, ticks in [
        (.135, "success_per_second", "Throughput  ·  successful requests/s", 72, range(0, 61, 15)),
        (.595, "p95_ms", "Client p95 latency  ·  milliseconds", 3650, range(0, 3001, 750)),
    ]:
        ax = fig.add_axes([left, .19, .37, .54])
        style(ax, title)
        ax.set_xticks(ticks)
        ax.set_xlim(0, limit)
        ax.set_ylim(4.5, -.5)
        ax.set_yticks(range(5), list(LABELS.values()) if left < .5 else [""] * 5)
        for offset, prefix, color in zip((-.157, .157), ("before_", "after_"), COLORS):
            for i, row in enumerate(data):
                value = float(row[prefix + field])
                ax.barh(i + offset, value, height=.235, color=color)
                text = f"{value:.2f}" if field == "success_per_second" else f"{value:,.0f}"
                ax.text(value + .013 * limit, i + offset, text, va="center", fontsize=10, color=INK)
    fig.text(.047, .047, "Phase labels give request counts. Serial requests ran one at a time. The other phases released all clients together.",
             color=MUTED, fontsize=10)
    return fig


def detail(groups):
    fig = page("Warm responses arrived sooner on the rerun",
               "Client timings include queueing and delivery. Each panel compares the same requests in both runs.", 5.65)
    ax = fig.add_axes([.085, .23, .38, .49])
    style(ax, "Warm burst  ·  share of 50 responses received")
    ax.set_xticks(range(0, 2501, 500))
    ax.set_xlim(0, 2500)
    ax.set_ylim(0, 1.04)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", color=GRID, lw=.8)
    for g, color in zip(groups, COLORS):
        times = sorted(float(r["client_ms"]) for r in g["warm_50"])
        ax.step([0, *times, 2500], [0, *(i/50 for i in range(1, 51)), 1], where="post", color=color, lw=2.6)
    ax.set_xlabel("Client latency (ms)", color=MUTED, labelpad=10)

    ax = fig.add_axes([.595, .23, .37, .49])
    style(ax, "Mixed burst  ·  five addition paraphrases")
    pairs = [[r for r in g["mixed_15"] if r["kind"] == "paraphrase"] for g in groups]
    if len(pairs[0]) != 5 or any(a["cache"] != "miss" or b["cache"] != "verified_hit"
                                or b["verifier_type"] != "integer_addition"
                                for a, b in zip(*pairs, strict=True)):
        raise ValueError("Unexpected arithmetic results")
    labels = []
    for i, (a, b) in enumerate(zip(*pairs, strict=True)):
        labels.append(a["query"].removeprefix("What is the sum of ").rstrip("?").replace(" and ", " + "))
        values = [float(r["client_ms"]) for r in (a, b)]
        ax.plot(values, [i, i], color="#B4C4D3", lw=2)
        ax.scatter(values, [i, i], c=COLORS, s=72, zorder=3)
        for x, side in zip(values, (1, -1)):
            ax.annotate(f"{x:,.0f}", (x, i), (side * 8, 0), textcoords="offset points",
                        ha="left" if side == 1 else "right", va="center", fontsize=10, color=INK)
    ax.set_yticks(range(5), labels)
    ax.set_ylim(4.5, -.5)
    ax.set_xticks(range(0, 2001, 500))
    ax.set_xlim(0, 2000)
    ax.set_xlabel("Client latency (ms)", color=MUTED, labelpad=10)
    fig.text(.047, .045, "All five additions switched from a provider call to verified reuse. All five changed sums still required new answers.",
             color=MUTED, fontsize=10)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for PNG and SVG figures")
    output = parser.parse_args().output
    data, groups = load()
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.hashsalt": "routecache-load-02"})
    figures = {"performance": overview(data), "latency": detail(groups)}
    output.mkdir(parents=True, exist_ok=False)
    for name, fig in figures.items():
        fig.savefig(output / f"{name}.png", dpi=160)
        fig.savefig(output / f"{name}.svg", metadata={"Date": None})
        plt.close(fig)
