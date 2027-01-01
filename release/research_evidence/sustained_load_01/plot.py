"""Draw request overlap from the measured time at each concurrency level."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SERIES = [
    ("01", "warm", "50 warm clients", "#536E9C"),
    ("01", "mixed", "80 mixed, 250 ms", "#983F2D"),
    ("02", "mixed", "80 mixed, 2 s", "#965F08"),
    ("03", "mixed", "80 mixed, 2 s, dedicated pools", "#007666"),
    ("04", "cold", "80 cold, 2 s, dedicated pools", "#773F94"),
]


def plot(output):
    runs = json.loads((HERE/"measurements.json").read_text())
    fig, ax = plt.subplots(figsize=(10, 5.1))
    fig.subplots_adjust(left=.085, right=.96, top=.74, bottom=.255)
    fig.text(.085, .91, "How long did requests overlap?", fontsize=18,
             weight="bold", color="#102B42")
    fig.text(.085, .84, "One local worker, simulated providers, 60 seconds per workload. Open requests include queued work.",
             fontsize=10.5, color="#435B70")
    ax.set(xlim=(0, 81), ylim=(-2, 62), xticks=range(0, 81, 10), yticks=range(0, 61, 15),
           xlabel="Minimum open HTTP requests", ylabel="Seconds at or above minimum")
    ax.grid(axis="y", color="#DBE5EC")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, colors="#435B70")
    ax.axvline(50, linestyle="--", color="#435B70", linewidth=1)
    for run, phase, label, color in SERIES:
        stats = runs[f"sustained_load_{run}"]["summary"][phase]
        times = stats["seconds_by_concurrency"]
        seconds = [sum(t for n, t in times.items() if int(n) >= i) for i in range(82)]
        ax.step(range(82), seconds, where="post", linestyle="--" if run=="04" else "-", color=color, linewidth=2.4, label=label)
        if seconds[50] and run == "04":
            ax.scatter([50], [seconds[50]], s=38, color=color, zorder=5)
            ax.text(51.5, seconds[50]-4, f"{seconds[50]:.1f} s", color=color, weight="bold")
    fig.legend(loc="lower center", frameon=False, ncol=3, fontsize=9.5, columnspacing=1.6)
    with output.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    plot(parser.parse_args().output)
