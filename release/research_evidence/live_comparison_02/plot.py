"""Reproduce the two live comparison figures from the public numeric extracts."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


HERE = Path(__file__).resolve().parent
INK, MUTED, LINE = "#102B42", "#435B70", "#DBE5EC"
TEAL, BLUE, RED = "#007666", "#315FC0", "#BB412D"
PASSES = {
    "routecache_initial": "RouteCache cold", "routecache_warm": "RouteCache warm",
    "always_small": "Always small", "always_large": "Always large",
    "router_only": "Router only", "random": "Random tier", "exact": "Exact cache",
    "unverified": "Unverified similarity", "verified_fixed": "Verified fixed",
}


def load():
    sources = json.loads((HERE / "sources.json").read_text(encoding="utf-8"))
    for name, digest in sources["published"].items():
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed evidence file: {name}")
    with (HERE / "requests.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    with (HERE / "comparison.csv").open(encoding="utf-8-sig") as stream:
        summary = {row["mode"]: row for row in csv.DictReader(stream)}
    ids = [f"{g}:{k}" for g in sources["group_ids"] for k in ("seed", "same", "different", "repeat")]
    if [(r["mode"], r["item"]) for r in rows] != [(m, i) for m in PASSES for i in ids]:
        raise ValueError("The nine passes must have the same 20 ordered requests")
    groups = {m: [r for r in rows if r["mode"] == m] for m in PASSES}
    costs = {m: sum(float(r["estimated_usd"]) for r in group) for m, group in groups.items()}
    for m, group in groups.items():
        s = summary[m]
        checks = {
            "correct": sum(int(r["correct"]) for r in group),
            "total_cache_hits": sum(r["route"] == "cache" for r in group),
            "estimated_savings_vs_always_large_pct": round(100 * (1 - costs[m]/costs["always_large"]), 2),
        }
        for field, p in (("p50_ms", 50), ("p95_ms", 95)):
            checks[field] = round(float(np.percentile([float(r["client_ms"]) for r in group], p)), 2)
        if any(float(s[k]) != v for k, v in checks.items()):
            raise ValueError(f"Aggregate mismatch for {m}")
    return summary, groups


def page(title, caption, height):
    fig = plt.figure(figsize=(12, height / 100), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1200), ylim=(height, 0))
    ax.axis("off")
    ax.add_patch(Rectangle((30, 25), 5, 56, color=TEAL, lw=0))
    label(ax, 50, 40, title, 18, bold=True)
    label(ax, 50, 71, caption, 11, MUTED)
    return fig, ax


def label(ax, x, y, text, size=10, color=INK, bold=False, align="left"):
    ax.text(x, y, text, color=color, fontsize=size, va="center", ha=align,
            weight="bold" if bold else "normal")


def performance(summary):
    fig, ax = page("Answer quality, cost and response time",
                   "Nine live passes on the same 20 requests each. Savings use always-large as the baseline.", 655)
    for x, title in [(30, "Pass"), (245, "Correct"), (360, "Token cost savings"), (700, "Latency (ms)")]:
        label(ax, x, 116, title, 10, MUTED, True)
    for x, word, color in [(1055, "Median", TEAL), (1150, "p95", INK)]:
        label(ax, x, 116, word, 10, color, True, "right")
    for i, (mode, name) in enumerate(PASSES.items()):
        s = summary[mode]
        y = 155 + i * 46
        if i < 2:
            ax.add_patch(Rectangle((20, y-22), 1150, 44, fc="#EDF7F5", lw=0))
        ax.plot([20, 1170], [y-23]*2, color=LINE, lw=.7)
        label(ax, 30, y, name, 10.5, bold=i < 2)
        correct = int(s["correct"])
        label(ax, 245, y, f"{correct} / 20", 11, RED if correct < 20 else INK, True)
        savings = float(s["estimated_savings_vs_always_large_pct"])
        ax.add_patch(Rectangle((360, y-6), 230, 12, fc=LINE))
        ax.add_patch(Rectangle((360, y-6), 2.3*savings, 12, fc=TEAL if i < 2 else BLUE))
        label(ax, 659, y, f"{savings:.1f}%", 10.5, align="right")
        median, tail = float(s["p50_ms"]), float(s["p95_ms"])
        x1, x2 = 700 + median/4, 700 + tail/4
        ax.plot([700, 975], [y]*2, color=LINE, lw=1)
        ax.plot([x1, x2], [y]*2, color="#9AAEBE", lw=2)
        ax.scatter([x1, x2], [y]*2, color=[TEAL, INK], s=41, zorder=3)
        label(ax, 1055, y, f"{median:.0f}", 10.5, TEAL, align="right")
        label(ax, 1150, y, f"{tail:,.0f}", 10.5, align="right")
    for ms in (0, 500, 1000):
        label(ax, 700+ms/4, 555, f"{ms:,}", 9, MUTED, align="center")
    ax.plot([20, 1170], [578]*2, color=LINE)
    label(ax, 30, 601, "Warm replay followed the cold pass immediately. The other passes started with empty retrieval indexes.", 10)
    label(ax, 30, 628, "AI-graded answers · Configured token prices exclude local compute · Timings exclude spacing between requests", 9.5, MUTED)
    return fig


def reuse(groups):
    fig, ax = page("Which questions reused cached answers?",
                   "Each group contains an original, a paraphrase, a changed question and an exact repeat, in that order.", 514)
    styles = {
        "fresh": ("#E3EAF0", "–", MUTED), "hit": (TEAL, "✓", "white"),
        "verified_hit": (BLUE, "V", "white"), "wrong": (RED, "×", "white"),
    }

    def cell(x, y, kind):
        bg, symbol, fg = styles[kind]
        ax.add_patch(Rectangle((x-17, y-15), 34, 30, fc=bg))
        label(ax, x, y, symbol, 12, fg, True, "center")

    for i, topic in enumerate(("Banners", "Rankings", "Python loop", "Age limit", "Hinglish")):
        left = 258 + i*175
        label(ax, left+58.5, 120, topic, 11, bold=True, align="center")
        for j, key in enumerate(("O", "P", "C", "R")):
            label(ax, left+j*39, 149, key, 9, MUTED, True, "center")
    label(ax, 1160, 149, "Hits", 10, MUTED, True, "right")
    for i, mode in enumerate(("routecache_initial","routecache_warm","exact","unverified","verified_fixed")):
        y = 182 + 44*i
        label(ax, 30, y, PASSES[mode], 10.5, bold=i<2)
        count = 0
        for j, row in enumerate(groups[mode]):
            kind = row["cache"] if row["route"] == "cache" else "fresh"
            count += kind != "fresh"
            if row["correct"] == "0":
                if kind == "fresh":
                    raise ValueError("A generated error needs a separate legend entry")
                kind = "wrong"
            cell(258 + (j//4)*175 + (j%4)*39, y, kind)
        label(ax, 1160, y, f"{count}/20", 10.5, bold=True, align="right")
    ax.plot([24, 1170], [394]*2, color=LINE)
    for x, kind, text in [(52, "fresh", "Model call"), (260, "hit", "Correct direct hit"),
                          (545, "verified_hit", "Correct verified hit"), (853, "wrong", "Incorrect cache hit")]:
        cell(x, 430, kind)
        label(ax, x+27, 430, text, 10.5)
    label(ax, 30, 480, "All five errors occurred on changed questions. The four strategies that bypass cache lookup are omitted.", 10, MUTED)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for PNG and SVG plots")
    target = parser.parse_args().output
    summary, groups = load()
    target.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.hashsalt": "routecache-live-02"})
    for name, figure in [("comparison", performance(summary)), ("reuse", reuse(groups))]:
        figure.savefig(target / f"{name}.png", dpi=160)
        figure.savefig(target / f"{name}.svg", metadata={"Date": None})
        plt.close(figure)
