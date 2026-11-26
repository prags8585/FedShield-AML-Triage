"""Charts and tables for GIN baseline runs (used by notebooks/03_gin_100epoch_run.ipynb and scripts/save_run_report.py).

Everything is computed from the training log (`train.log`) through `fedshield.baselines.gin`, so a chart can always be traced back to
the log lines. Epochs are shown 1-based (the official log counts from 0). One fixed colour per series, as everywhere in the project:
train = aqua, validation = blue, test = orange, an older reference run = grey. Text is always in neutral ink, never in a series colour.
"""
from pathlib import Path

import matplotlib

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pandas as pd

from fedshield.baselines.gin import TARGET_MEAN, TARGET_STD, argmax_val, epoch_seconds, official_best, parse_log

INK, MUTED, GRID = "#1f2328", "#6b7280", "#e6e8eb"
COLORS = {"train": "#1baf7a", "val": "#2a78d6", "test": "#eb6834", "ref": "#8a8f98"}


def epochs_from_log(run_dir):
    """Completed epochs of a run folder (reads train.log; works while the run is still going)."""
    log = Path(run_dir) / "train.log"
    return parse_log(log.read_text(errors="replace")) if log.exists() else []


def epoch_table(epochs):
    """One row per completed epoch (1-based), F1 in percent, and the wall-clock minutes the epoch took."""
    secs = [None] + epoch_seconds(epochs)
    return pd.DataFrame({
        "epoch": [e["epoch"] + 1 for e in epochs],
        "train F1 %": [round(100 * e["train_f1"], 2) for e in epochs],
        "validation F1 %": [round(100 * e["val_f1"], 2) for e in epochs],
        "test F1 %": [round(100 * e["test_f1"], 2) for e in epochs],
        "epoch minutes": [None if s is None else round(s / 60, 1) for s in secs],
        "finished at": [e["t_end"].strftime("%Y-%m-%d %H:%M") for e in epochs]})


def to_markdown(df):
    """Plain markdown table (no extra dependency)."""
    cols = list(df.columns)
    rows = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    rows += ["| " + " | ".join("" if v is None or v != v else str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def selection_summary(epochs):
    """The two ways of choosing the reported epoch (both use validation F1, never test F1)."""
    ob, am = official_best(epochs), argmax_val(epochs)
    row = lambda name, r: {"rule": name, "epoch": None if r is None else r[0] + 1,
                           "validation F1 %": None if r is None else round(100 * r[1], 2),
                           "test F1 %": None if r is None else round(100 * r[2], 2)}
    return pd.DataFrame([row("official (IBM code, best_test_f1)", ob), row("highest validation F1", am)])


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))


def _end_labels(ax, items, x_last, min_gap):
    """Direct labels at the right end of each line, nudged apart so they never overlap."""
    items = sorted(items, key=lambda t: t[0])
    placed = []
    for y, text in items:
        if placed and y - placed[-1] < min_gap:
            y = placed[-1] + min_gap
        placed.append(y)
        ax.annotate(text, (x_last, y), xytext=(8, 0), textcoords="offset points", va="center", fontsize=9, color=INK, annotation_clip=False)


def curve_figure(epochs, title, target=TARGET_MEAN, target_label=None):
    """Train / validation / test F1 per epoch with the published target as a reference line and the validation-selected epoch marked."""
    fig, ax = plt.subplots(figsize=(9.2, 4.9), dpi=130)
    _style(ax)
    if not epochs:
        ax.text(0.5, 0.5, "no completed epoch yet", transform=ax.transAxes, ha="center", color=MUTED)
        return fig
    x = [e["epoch"] + 1 for e in epochs]
    ends = []
    for key, label in (("train_f1", "Train"), ("val_f1", "Validation"), ("test_f1", "Test")):
        c = COLORS[{"train_f1": "train", "val_f1": "val", "test_f1": "test"}[key]]
        y = [100 * e[key] for e in epochs]
        ax.plot(x, y, color=c, linewidth=2, label=label, solid_capstyle="round")
        ends.append((y[-1], f"{label} {y[-1]:.1f}%"))
    ax.axhline(target, color=MUTED, linewidth=1.2, linestyle=(0, (4, 3)), label=target_label or f"Paper {target:.1f}% (5 seeds)")
    sel = official_best(epochs)
    if sel is not None:
        ax.plot([sel[0] + 1], [100 * sel[2]], marker="o", markersize=8, color=COLORS["test"], markeredgecolor="white", markeredgewidth=2, zorder=5)
        late = (sel[0] + 1) > 0.75 * len(epochs)          # near the right edge: put the note to the left of the point
        ax.annotate(f"selected by validation: epoch {sel[0] + 1}, test {100 * sel[2]:.1f}%", (sel[0] + 1, 100 * sel[2]),
                    xytext=(-12 if late else 0, 24), textcoords="offset points", ha="right" if late else "center", fontsize=9, color=INK,
                    arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.8))
    top = max(target, max(100 * e[k] for e in epochs for k in ("train_f1", "val_f1", "test_f1"))) + 9
    ax.set_ylim(0, top)
    ax.set_xlim(1, max(len(epochs), 2))
    ax.set_xlabel("epoch", color=MUTED, fontsize=9)
    ax.set_ylabel("minority-class F1 (laundering)", color=MUTED, fontsize=9)
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
    ax.legend(frameon=False, loc="lower right", fontsize=9, labelcolor=INK, ncol=4)
    _end_labels(ax, ends, x[-1], min_gap=top * 0.045)
    fig.subplots_adjust(right=0.86)
    return fig


def compare_figure(runs, target=TARGET_MEAN, title="Validation and test F1 across runs"):
    """Overlay of several runs (dict name -> epochs). The first run is the main one (blue); the others are grey references."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=130, sharex=True, sharey=True)
    names = list(runs)
    for ax, key, label in zip(axes, ("val_f1", "test_f1"), ("Validation F1", "Test F1")):
        _style(ax)
        ends = []
        for i, name in enumerate(names):
            ep = runs[name]
            if not ep:
                continue
            c = COLORS["val"] if i == 0 else COLORS["ref"]
            y = [100 * e[key] for e in ep]
            ax.plot([e["epoch"] + 1 for e in ep], y, color=c, linewidth=2 if i == 0 else 1.6, label=name)
            ends.append((y[-1], f"{name} {y[-1]:.1f}%"))
        ax.axhline(target, color=MUTED, linewidth=1.2, linestyle=(0, (4, 3)), label=f"Paper {target:.1f}%")
        ax.set_title(label, loc="left", fontsize=10, color=INK)
        ax.set_xlabel("epoch", color=MUTED, fontsize=9)
        _end_labels(ax, ends, max((len(r) for r in runs.values()), default=1), min_gap=2.0)
    axes[0].set_ylabel("minority-class F1 (laundering)", color=MUTED, fontsize=9)
    axes[0].legend(frameon=False, loc="lower right", fontsize=9, labelcolor=INK)
    axes[0].set_ylim(0, 52)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    fig.subplots_adjust(right=0.88, wspace=0.30, top=0.86)
    return fig


def results_markdown(name, epochs, extra=None):
    """A short markdown results block for README files."""
    s = selection_summary(epochs)
    secs = epoch_seconds(epochs)
    med = None if not secs else sorted(secs)[len(secs) // 2]
    lines = [f"**{name}**: {len(epochs)} epochs completed" + ("" if med is None else f", median {med / 60:.1f} min per epoch."), "",
             "| selection rule | epoch | validation F1 % | test F1 % |", "|---|---|---|---|"]
    for _, r in s.iterrows():
        lines.append(f"| {r['rule']} | {r['epoch']} | {r['validation F1 %']} | {r['test F1 %']} |")
    lines += ["", f"Published target (GIN, AML Medium HI, 100 epochs, 5 seeds): {TARGET_MEAN} ± {TARGET_STD} % test minority-class F1."]
    return "\n".join(lines)


def seed_dots_figure(points, target=TARGET_MEAN, std=TARGET_STD, tail=20, title="Seeds against the published value"):
    """One dot per seed. points: {seed: (test F1 % at the validation-selected epoch, mean test F1 % of the last `tail` epochs)}.
    The shaded band is the published range (mean ± std). The hollow diamond shows how far the selected epoch sits above a typical late epoch."""
    fig, ax = plt.subplots(figsize=(7.6, 4.3), dpi=130)
    _style(ax)
    seeds = sorted(points)
    x = list(range(len(seeds)))
    ax.axhspan(target - std, target + std, color=GRID, zorder=0, label=f"Paper {target:.2f} ± {std:.2f}")
    ax.axhline(target, color=MUTED, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
    sel = [points[s][0] for s in seeds]
    late = [points[s][1] for s in seeds]
    ax.scatter(x, sel, s=75, color=COLORS["test"], edgecolor="white", linewidth=1.5, zorder=3, label="test F1 at the validation-selected epoch")
    ax.scatter(x, late, s=60, marker="D", facecolor="white", edgecolor=COLORS["val"], linewidth=1.8, zorder=3, label=f"mean test F1, last {tail} epochs")
    for xi, y in zip(x, sel):
        ax.annotate(f"{y:.1f}", (xi, y), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9, color=INK)
    for xi, y in zip(x, late):
        ax.annotate(f"{y:.1f}", (xi, y), xytext=(0, -16), textcoords="offset points", ha="center", fontsize=9, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([f"seed {s}" for s in seeds])
    ax.set_xlim(-0.6, len(seeds) - 0.4)
    ax.set_ylim(min(late + [target]) - 6, max(sel + [target]) + 6)
    ax.set_ylabel("minority-class test F1", color=MUTED, fontsize=9)
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=1, fontsize=8.5, labelcolor=INK)
    fig.subplots_adjust(bottom=0.3)
    return fig


def seed_panels_figure(runs, target=TARGET_MEAN, title="Validation and test F1 per seed"):
    """One panel per seed (dict name -> epochs), same axes; readable for any number of seeds."""
    cols = min(3, len(runs))
    rows = -(-len(runs) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.0 * cols, 2.9 * rows + 0.5), dpi=130, sharex=True, sharey=True, squeeze=False)
    for ax in axes.flat[len(runs):]:
        ax.axis("off")
    for ax, (name, ep) in zip(axes.flat, runs.items()):
        _style(ax)
        x = [e["epoch"] + 1 for e in ep]
        for key, label, c in (("val_f1", "Validation", COLORS["val"]), ("test_f1", "Test", COLORS["test"])):
            ax.plot(x, [100 * e[key] for e in ep], color=c, linewidth=1.3, label=label)
        ax.axhline(target, color=MUTED, linewidth=1.1, linestyle=(0, (4, 3)), label=f"Paper {target:.1f}%")
        sel = official_best(ep)
        if sel is not None:
            ax.plot([sel[0] + 1], [100 * sel[2]], "o", ms=7, color=COLORS["test"], markeredgecolor=INK, zorder=5, label="selected epoch (test F1)")
            name = f"{name}: epoch {sel[0] + 1}, test {100 * sel[2]:.1f}%"
        ax.set_title(name, loc="left", fontsize=9.5, color=INK)
        ax.set_ylim(0, 55)
    for ax in axes[-1]:
        ax.set_xlabel("epoch", color=MUTED, fontsize=9)
    handles, labels = axes[0][0].get_legend_handles_labels()
    last = axes.flat[len(runs)] if len(runs) < rows * cols else None
    if last is not None:
        last.legend(handles, labels, frameon=False, loc="center", fontsize=9.5, labelcolor=INK)
    else:
        fig.legend(handles, labels, frameon=False, loc="lower center", ncol=4, fontsize=9, labelcolor=INK)
        fig.subplots_adjust(bottom=0.15)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0 if last is not None else 0.06, 1, 0.97))
    return fig
