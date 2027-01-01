"""Rebuild the final release plots offline from the adjacent public extracts."""
import argparse
import csv
import json
from math import isclose
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
NAVY, INK, MUTED = "#112b42", "#18374b", "#465f70"
BLUE, TEAL, RED = "#315eb8", "#00766c", "#ba3b22"
LINE, PALE = "#d7e2e9", "#f1f6f9"
plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none", "svg.hashsalt": "rc-validation"})


def read():
    data = json.loads((HERE/"metrics.json").read_text(encoding="utf8"))
    with (HERE/"candidates.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    common = [r for r in rows if r["original_source"] == r["retrained_source"]]
    if len(common) != data["same_source_n"]:
        raise ValueError("Common candidate count changed")
    for arm in ("original", "retrained"):
        results = data["shared_sources"]["results"][arm]
        if len(rows) != results["probes"] or sum(int(r[arm+"_hit"]) for r in rows) != results["hits"]:
            raise ValueError("Unexpected number of requests or hits")
        for subset, key in ((rows, "all"), (common, "same")):
            y = [r["group"] == r[arm+"_source"] and r["probe"] != "changed" for r in subset]
            auc = roc_auc_score(y, [float(r[arm+"_cosine"]) for r in subset])
            if not isclose(auc, data["candidate_auc"][arm][key]):
                raise ValueError("Ranking inputs changed")
    return data


def canvas(title, subtitle, height):
    fig = plt.figure(figsize=(12, height/100), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1200), ylim=(height, 0))
    ax.axis("off")
    box(ax, 0, 0, 1200, 6, TEAL)
    text(ax, 38, 49, title, 19, NAVY, True)
    text(ax, 38, 88, subtitle, 11.5, MUTED)
    return ax


def box(ax, x, y, width, height, color):
    ax.add_patch(Rectangle((x, y), width, height, color=color, lw=0, zorder=0))


def text(ax, x, y, label, size=11, color=INK, bold=False, align="left"):
    ax.text(x, y, label, fontsize=size, ha=align, va="center", color=color,
            weight="bold" if bold else "normal")


def grid(ax, x, ticks, top, bottom, fmt):
    for value in ticks:
        ax.plot([x(value)]*2, [top, bottom], color=LINE, lw=1, zorder=1)
        text(ax, x(value), bottom+21, fmt(value), 10, MUTED, align="center")


def interval(ax, x, y, mid, lo, hi, color):
    ax.plot([x(lo), x(hi)], [y]*2, color=color, lw=2.4, marker="|", markersize=11)
    ax.scatter(x(mid), y, s=100, c=color, edgecolors="white", linewidths=1, zorder=4)


def safety(d):
    ax = canvas("Both encoders exceeded the 2% answer-error ceiling",
                "Human review of 300 distinct sources per encoder   /   Lines show two-sided 95% Wilson intervals", 455)
    a, b = [d["human"]["models"][k]["sample"] for k in ("original", "retrained")]
    if a != b:
        raise ValueError("Answer and pair metrics must be shown separately when arms differ")
    x = lambda n: 364 + n * 6200
    for pos, lab in [(38, "MEASURE"), (309, "COUNT"), (652, "ERROR RATE"), (1055, "95% INTERVAL")]:
        text(ax, pos, 139, lab, 10, MUTED, True, "left" if pos == 38 else "center")
    grid(ax, x, [0,.02,.04,.06,.08], 164, 338, lambda v: f"{v:.0%}")
    ax.plot([x(.02)]*2, [164,338], color=RED, lw=1.8, ls="--")
    for y, label, key, color in [(192,"Original MiniLM", "answer_failure", BLUE),
                                 (247,"Retrained MiniLM", "answer_failure", TEAL),
                                 (309,"Pair mismatch · both", "mismatch", MUTED)]:
        row = a[key]
        lo, hi = row["interval95"]
        text(ax, 38, y, label, 12, bold=True)
        text(ax, 309, y, str(row["errors"]), 12, align="center")
        interval(ax, x, y, row["rate"], lo, hi, color)
        text(ax, 921, y, f'{row["rate"]:.2%}', 12, color, True, "center")
        text(ax, 1055, y, f"{lo:.2%} – {hi:.2%}", 11, align="center")
    box(ax, 0, 390, 1200, 65, PALE)
    text(ax, 38, 422, "Each sample had 3 wrong and 10 insufficient answers. Three extra mismatches were reviewed separately.", 11.4)
    return ax


def ranking(d):
    ax = canvas("Retrieval ranking improved across six comparisons",
                "Cosine AUROC by test set   /   Higher scores separate related questions from changed requests more reliably.", 573)
    c, small = d["contrast"], d["smaller_study"]
    rows = [
        ("Constructed pairs", c["original"]["auroc"], c["tuned"]["auroc"]),
        ("Two unseen families", c["original"]["unseen"]["auroc"], c["tuned"]["unseen"]["auroc"]),
        ("Fixed seeds · 240 probes", small["fixed"]["original"]["auroc"], small["fixed"]["retrained"]["auroc"]),
        ("Live candidates · 240", *[small["ranking"]["all_probes"][a]["auroc"] for a in ("original","retrained")]),
        ("Shared trial · 1,401", *[d["candidate_auc"][a]["all"] for a in ("original","retrained")]),
        ("Same candidate · 1,290", *[d["candidate_auc"][a]["same"] for a in ("original","retrained")])]
    x = lambda n: 341 + 1020*(n-.5)
    for pos, lab, col in [(38, "EVALUATION", MUTED),(940,"ORIGINAL",BLUE),(1081,"RETRAINED",TEAL)]:
        text(ax, pos, 136, lab, 10, col, True, "left" if pos == 38 else "center")
    grid(ax, x, [.5,.6,.7,.8,.9,1], 160, 462, lambda v: f"{v:.1f}")
    for i, (label, start, end) in enumerate(rows):
        y = 182 + 52*i
        text(ax, 38, y, label, 11.5, bold=i>=4)
        ax.plot([x(start),x(end)], [y,y], color="#a6bac9", lw=3)
        for value, pos, color in ((start,940,BLUE),(end,1081,TEAL)):
            ax.scatter(x(value), y, c=color, s=80, zorder=3)
            text(ax, pos, y, f"{value:.4f}", 12, color, True, "center")
    box(ax, 0, 510, 1200, 63, PALE)
    text(ax, 38, 541, "The last row uses only probes where both indexes retrieved the same source. AUROC does not grade answers.", 11)
    return ax


def routing(d):
    ax = canvas("Router selection on 20 held-out topics",
                "240 questions   /   77 large-model preferences   /   Lines show 95% topic bootstrap intervals", 487)
    r = d["router"]
    x = lambda n: 347 + 1250*(n-.4)
    grid(ax, x, [.4,.5,.6,.7,.8], 155, 375, lambda v: f"{v:.1f}")
    ax.plot([x(.8)]*2, [155,375], color=RED, lw=1.6, ls="--")
    for pos, label, color in [(38,"MODEL",MUTED),(847,"0.80 GOAL",RED),(944,"AUROC",MUTED),(1081,"95% INTERVAL",MUTED)]:
        text(ax, pos, 131, label, 10, color, True, "left" if pos==38 else "center")
    for i, (label, key, color) in enumerate([("Serving MiniLM","serving",BLUE),
            ("Refitted MiniLM","minilm_retrained",MUTED), ("Earlier MPNet blend","prior_mpnet",MUTED),
            ("Blend · original data","original_only",MUTED), ("Selected blend","candidate",TEAL)]):
        y = 174+45*i
        mid, (lo,hi) = r["metrics"][key]["auroc"], r["ci95"][key]
        text(ax, 38, y, label, 11.5, bold=color!=MUTED)
        interval(ax, x, y, mid, lo, hi, color)
        text(ax, 944, y, f"{mid:.4f}", 11.5, color, True, "center")
        text(ax, 1081, y, f"{lo:.3f} – {hi:.3f}", 11, align="center")
    box(ax, 0, 425, 1200, 62, PALE)
    text(ax, 38, 456, "The selected blend gained 0.0299 AUROC over the serving router. The paired 95% interval spans zero.", 11.5)
    return ax


def history(d):
    ax = canvas("How often did the cache reuse an equivalent pair?",
                "Human-validated historical tests   /   Each bar shows the fraction of eligible pairs served.", 382)
    for pos, lab in [(38,"TEST SET"),(905,"SERVED"),(1070,"RECALL")]:
        text(ax, pos, 137, lab, 10, MUTED, True, "left" if pos == 38 else "center")
    for i,(label,k) in enumerate([("Reference pilot","pilot"),("Hinglish","hinglish"),("Adversarial","adversarial")]):
        row = d["historical"]["pair_results"][k]
        y = 182 + 50*i
        text(ax, 38, y, label, 12, bold=True)
        box(ax, 260, y-9, 530, 18, "#e2ebf0")
        box(ax, 260, y-9, 530*row["recall"], 18, TEAL)
        text(ax, 905, y, f'{row["hits"]-row["false_hits"]} of {row["equivalent"]}', 12, align="center")
        text(ax, 1070, y, f'{row["recall"]:.2%}', 12, TEAL, True, "center")
    box(ax, 0, 320, 1200, 62, PALE)
    text(ax, 38, 351, "No false reuses were observed in 13 hits. The adversarial set contains only three equivalent pairs.", 11.5)
    return ax


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    path = parser.parse_args().output
    metrics = read()
    path.mkdir(parents=True, exist_ok=False)
    for draw in (safety, ranking, routing, history):
        fig = draw(metrics).figure
        fig.savefig(path/(draw.__name__+".svg"), metadata={"Date": None})
        fig.savefig(path/(draw.__name__+".png"), dpi=155)
        plt.close(fig)
