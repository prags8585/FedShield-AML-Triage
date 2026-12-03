#!/usr/bin/env python
"""Charts for the experiment queue results: python scripts/make_fed_figures.py [results/fed_transformer]"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fedshield.eval.report import mean_ci   # noqa: E402

INK, MUTED, GRID = "#1f2328", "#6b7280", "#e6e8eb"
C = {"local": "#8a8f98", "fedavg": "#eb6834", "fedprox": "#1baf7a", "centralized": "#2a78d6", "centralized_fragments": "#7a5cc7"}
NAME = {"local": "Local only", "fedavg": "Federated (FedAvg)", "fedprox": "Federated (FedProx)", "centralized": "Centralized, full cases", "centralized_fragments": "Pooled, split cases"}


def load(base):
    out = {}
    for f in Path(base).glob("**/seed_*/metrics.json"):
        r = json.loads(f.read_text(encoding="utf-8"))
        if "test" in r:
            exp = f.parents[2].name
            out.setdefault((exp, r["setting"]), {})[r["seed"]] = r["test"]["auprc"]
    return {k: [v[s] for s in sorted(v)] for k, v in out.items()}


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=MUTED, labelsize=9)


def dots(ax, rows, xlabel):
    """rows: list of (label, [(setting, values, marker)]) ; one group per label, a few dots per group."""
    y = 0
    ticks, labels = [], []
    for label, items in rows:
        start = y
        for setting, values, marker, tag in items:
            m, h = mean_ci(values)
            ax.errorbar(m, y, xerr=h, fmt=marker, ms=7, color=C[setting], ecolor=C[setting], capsize=2.5)
            ax.annotate(f"{m:.3f}" + (f"  {tag}" if tag else ""), (m, y), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8, color=INK)
            y += 1
        ticks.append((start + y - 1) / 2)
        labels.append(label)
        y += 0.8
    ax.set_yticks(ticks, labels, fontsize=9, color=INK)
    ax.set_ylim(y - 0.4, -0.7)
    ax.set_xlabel(xlabel, fontsize=9, color=MUTED)
    style(ax)


def main(base, runs="runs"):
    """Charts from base/<runs>. A chart whose runs are not all finished yet is skipped (and says so)."""
    base = Path(base)
    d = load(base / runs)
    g = lambda exp, s: d[(exp, s)]
    # 1. models compared on the main benchmark
    fig, ax = plt.subplots(figsize=(9.5, 6.6), dpi=130)
    rows = []
    for s in ("local", "fedavg", "fedprox", "centralized_fragments", "centralized"):
        items = [(s, g("fed_transformer", s), "o", "Transformer")]
        if ("graph_model", s) in d:
            items.append((s, g("graph_model", s), "D", "graph model"))
        rows.append((NAME[s], items))
    dots(ax, rows, "case-level AUPRC on test cases (mean and 95 % interval over 5 seeds)")
    for name, val, ls in (("Reference: gradient boosting on case summaries", d[("fed_transformer", "baseline_case_summaries")], (0, (4, 3))),
                          ("Reference: gradient boosting on case shape only", d[("fed_transformer", "baseline_all_shape")], (0, (1, 2)))):
        m = mean_ci(val)[0]
        ax.axvline(m, color=MUTED, linewidth=1.1, linestyle=ls, label=f"{name} ({m:.3f})")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=1, fontsize=8.5, labelcolor=INK)
    ax.set_title("Round markers: Transformer. Diamonds: graph model on the same cases.", loc="left", fontsize=10, color=INK)
    ax.set_xlim(0.55, 0.9)
    fig.tight_layout()
    fig.savefig(base / "models_compared.png")
    # 2. uneven branches
    if not all(("skew_" + k, s) in d for k in ("type", "label") for s in ("local", "fedavg", "fedprox")):
        print("uneven_branches.png not redrawn: the skew runs are not finished in", base / runs)
    else:
        uneven(base, d, g)
    feature_chart(base, d, g)


def uneven(base, d, g):
    fig, ax = plt.subplots(figsize=(9, 5), dpi=130)
    rows = []
    for label, exp in (("Branches with similar data", "fed_transformer"), ("Each branch trains on its own scheme types", "study/skew_type"), ("Two branches keep 10 % of their laundering cases", "study/skew_label")):
        e = exp.split("/")[-1]
        rows.append((label, [(s, g(e, s), "o", "") for s in ("local", "fedavg", "fedprox")]))
    dots(ax, rows, "case-level AUPRC on test cases (mean and 95 % interval over 5 seeds)")
    ax.set_xlim(0.6, 0.86)
    ax.set_title("Grey: local only. Orange: FedAvg. Green: FedProx.", loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(base / "uneven_branches.png")


def feature_chart(base, d, g):
    fig, ax = plt.subplots(figsize=(9, 5.6), dpi=130)
    rows = []
    for label, e in (("All features", "fed_transformer"), ("Without amounts", "without_amounts"), ("Without account structure", "without_accounts"),
                     ("Without branch flags", "without_branches"), ("Without time gaps", "without_time")):
        rows.append((label, [(s, g(e, s), "o", "") for s in ("local", "fedavg", "centralized")]))
    dots(ax, rows, "case-level AUPRC on test cases (mean and 95 % interval over 5 seeds)")
    ax.set_xlim(0.6, 0.9)
    ax.set_title("Grey: local only. Orange: FedAvg. Blue: centralized.", loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(base / "feature_removal.png")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "results" / "fed_transformer", sys.argv[2] if len(sys.argv) > 2 else "runs")
