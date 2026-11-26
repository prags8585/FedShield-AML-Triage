"""Results tables and chart for the case benchmark: mean and 95 % t-interval over the seeds of every finished run in a folder."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROWS = [("baseline_cross_branch", "Gradient boosting: cross-branch spread only"), ("baseline_all_shape", "Gradient boosting: case shape only"),
        ("baseline_case_summaries", "Gradient boosting: case summaries (pooled data)"),
        ("local", "Transformer: local only (3 separate models)"), ("fedavg", "Transformer: federated, FedAvg"),
        ("fedprox", "Transformer: federated, FedProx"), ("centralized_fragments", "Transformer: pooled data, split cases"),
        ("centralized", "Transformer: centralized, full cases")]
MAIN = [("auprc", "AUPRC"), ("f1", "F1"), ("precision@1.0%", "precision @1%"), ("recall@1.0%", "recall @1%"), ("recall", "recall (F1 threshold)"),
        ("ece_platt", "ECE (recalibrated)")]
MORE = [("recall@0.5%", "recall @0.5%"), ("recall@2.0%", "recall @2%"), ("recall@1%_structuring_like", "recall @1%, structuring-like"),
        ("ece_raw", "ECE (raw)"), ("fpr", "false-positive rate")]


def load_runs(out):
    runs = {}
    for f in sorted(Path(out).glob("*/seed_*/metrics.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        if "test" in r:
            runs.setdefault(r["setting"], []).append(r)
    return runs


def mean_ci(values):
    v = np.asarray(values, float)
    half = 0.0 if len(v) < 2 else float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))
    return float(v.mean()), half


def _fmt(values):
    m, h = mean_ci(values)
    return f"{m:.3f}" + (f" ± {h:.3f}" if len(values) > 1 else "")


def table(runs, columns):
    rows = []
    for key, label in ROWS:
        if key in runs:
            rows.append({"method": label, "seeds": len(runs[key]), **{name: _fmt([r["test"][c] for r in runs[key]]) for c, name in columns}})
    return pd.DataFrame(rows)


def branch_table(runs, metric="auprc"):
    rows = []
    for key, label in ROWS:
        have = [r for r in runs.get(key, []) if "per_branch" in r]
        if have:
            rows.append({"method": label, "seeds": len(have), **{b: _fmt([r["per_branch"][b][metric] for r in have]) for b in have[0]["per_branch"]}})
    return pd.DataFrame(rows)


def type_table(runs):
    rows = []
    for key, label in ROWS:
        if key in runs:
            types = runs[key][0]["test"]["recall@1%_by_type"]
            rows.append({"method": label, **{t: f"{np.mean([r['test']['recall@1%_by_type'][t] for r in runs[key]]):.2f}" for t in types}})
    return pd.DataFrame(rows)


def to_markdown(df):
    cols = [str(c) for c in df.columns]
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)])


def figure(runs, metric="auprc", label="case-level AUPRC (test)"):
    """One dot per method (mean) with its 95 % interval."""
    import matplotlib.pyplot as plt
    keys = [(k, n) for k, n in ROWS if k in runs]
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(keys) + 1.2), dpi=130)
    for i, (k, _) in enumerate(keys):
        m, h = mean_ci([r["test"][metric] for r in runs[k]])
        color = "#8a8f98" if k.startswith("baseline") else "#2a78d6"
        ax.errorbar(m, i, xerr=h, fmt="o", ms=8, color=color, ecolor=color, capsize=3)
        ax.annotate(f"{m:.3f}", (m, i), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9, color="#1f2328")
    ax.set_yticks(range(len(keys)), [n for _, n in keys], fontsize=9)
    ax.set_ylim(len(keys) - 0.5, -0.6)
    ax.set_xlim(0, 1)
    ax.set_xlabel(label, fontsize=9, color="#6b7280")
    ax.set_title("Grey: reference models. Blue: Temporal Transformer.", loc="left", fontsize=10, color="#1f2328")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color="#e6e8eb")
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    fig.tight_layout()
    return fig


def write(out, md_path, png_path=None):
    runs = load_runs(out)
    parts = ["# Case benchmark results (test split)", "",
             "Mean ± 95 % t-interval over seeds. 539 positive and 53,900 negative test cases (base rate 0.0099). Budget: the top 1 % of ranked cases.", "",
             to_markdown(table(runs, MAIN)), "", "## Other budgets, structuring-like schemes, calibration", "", to_markdown(table(runs, MORE)), "",
             "## Each branch judged on its own part of the cases (AUPRC)", "", to_markdown(branch_table(runs)), "",
             "## Recall at the 1 % budget by scheme type (mean over seeds)", "", to_markdown(type_table(runs))]
    lat = [f"| {n} | {np.median([r['latency_ms']['p50'] for r in runs[k]]):.1f} | {np.median([r['latency_ms']['p95'] for r in runs[k]]):.1f} | {runs[k][0]['latency_ms']['device']} |"
           for k, n in ROWS if k in runs and "latency_ms" in runs[k][0]]
    if lat:
        parts += ["", "## Latency per case (ms, one case at a time)", "", "| method | p50 | p95 | device |", "|---|---|---|---|", *lat]
    Path(md_path).parent.mkdir(parents=True, exist_ok=True)
    Path(md_path).write_text("\n".join(parts) + "\n", encoding="utf-8")
    if png_path and runs:
        figure(runs).savefig(png_path)
    return runs
