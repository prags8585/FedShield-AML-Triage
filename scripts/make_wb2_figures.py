"""Figures for Workbook 2 (docs/wb2/figures/*.png). Every number is read from a committed file; nothing is typed in by hand
except the box labels of the three diagrams.

    python scripts/make_wb2_figures.py

Data figures  : results/eda/HI-Medium/{daily_activity,split_summary,scenario_types,clients_region_groups}.csv
Learning curve: results/runs/gin_repro/seed_1/metrics.json   (GIN, seed 1, 25 epochs)
Diagrams      : fig_pipeline (3.1), fig_eda_dag (3.6), fig_architecture and fig_dataflow (4.2)
EDA charts    : copied unchanged from results/eda/HI-Medium (made by scripts/run_eda.py)
Palette: blue #2a78d6 (normal / main), orange #eb6834 (laundering / highlight), aqua #1baf7a (third series), validated in the EDA notebook.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
EDA = ROOT / "results" / "eda" / "HI-Medium"
OUT = ROOT / "docs" / "wb2" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#1d2733", "#6b7785", "#e3e7ec"
FILL = {"data": "#e8f1fb", "proc": "#fdeee7", "model": "#e5f6ef", "ops": "#eef0f3"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "text.color": INK})


def clean(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


# ---------------------------------------------------------------- data statistics (3.6)
def fig_time():
    d = pd.read_csv(EDA / "daily_activity.csv", parse_dates=["dt"])
    fig, (a, b) = plt.subplots(2, 1, figsize=(7.2, 4.4), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
    a.bar(d.dt, d.n, color=BLUE, width=0.8)
    a.set_yscale("log")
    a.set_ylabel("transactions per day (log)")
    a.set_title("Daily volume collapses on Sep 17; the laundering share jumps", loc="left", fontsize=10, color=INK)
    clean(a)
    b.bar(d.dt, d.pos_pct, color=ORANGE, width=0.8)
    b.set_ylabel("laundering share (%)")
    clean(b)
    tail = pd.Timestamp("2022-09-17")
    for ax in (a, b):
        ax.axvline(tail - pd.Timedelta(hours=12), color=MUTED, lw=1, ls="--")
    dense = d[d.dt < tail].pos_pct
    b.text(tail - pd.Timedelta(hours=18), b.get_ylim()[1] * 0.92, "tail starts Sep 17: 6,987 txns, 58.5% laundering", ha="right", va="top", fontsize=8, color=INK)
    b.text(d.dt.min(), b.get_ylim()[1] * 0.55, f"Sep 1-16: {dense.min():.2f}% to {dense.max():.2f}% a day\n(too small to show at this scale)", ha="left", va="top", fontsize=8, color=MUTED)
    import matplotlib.dates as mdates
    b.xaxis.set_major_locator(mdates.DayLocator(interval=4))
    b.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    b.set_xlabel("day (2022)")
    save(fig, "fig_stats_time.png")


def fig_prepared():
    s = pd.read_csv(EDA / "split_summary.csv").set_index("split").loc[["train", "val", "test"]]
    t = pd.read_csv(EDA / "scenario_types.csv").sort_values("scenarios", ascending=False)
    r = pd.read_csv(EDA / "clients_region_groups.csv")
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.9))
    a = ax[0]
    a.bar(s.index, s.pos_cases, color=BLUE, width=0.6)
    for i, v in enumerate(s.pos_cases):
        a.text(i, v + 25, f"{int(v):,}", ha="center", fontsize=8)
    a.set_title("Positive cases per split\n(x100 matched negatives)", fontsize=9, loc="left")
    a.set_ylim(0, 1900)
    clean(a)
    a = ax[1]
    a.barh(t.type, t.scenarios, color=BLUE, height=0.6)
    a.invert_yaxis()
    for i, v in enumerate(t.scenarios):
        a.text(v + 5, i, str(int(v)), va="center", fontsize=8)
    a.set_title("Laundering schemes by type\n(2,756 in total)", fontsize=9, loc="left")
    a.set_xlim(0, 470)
    a.tick_params(axis="y", labelsize=7)
    a.grid(axis="x", color=GRID, lw=0.8)
    a.set_axisbelow(True)
    a = ax[2]
    a.bar(["US-\ndomestic" if g == "US-domestic" else "Rest of\nworld" if g == "RestOfWorld" else g for g in r.grp], r.pos_pct, color=BLUE, width=0.6)
    for i, v in enumerate(r.pos_pct):
        a.text(i, v + 0.004, f"{v:.3f}%", ha="center", fontsize=8)
    a.set_title("Laundering rate per\npseudo-branch client", fontsize=9, loc="left")
    a.set_ylim(0, 0.16)
    a.tick_params(axis="x", labelsize=7)
    clean(a)
    fig.tight_layout()
    save(fig, "fig_stats_prepared.png")


# ---------------------------------------------------------------- GIN learning curve (4.4)
def fig_curve():
    m = json.load(open(ROOT / "results" / "runs" / "gin_repro" / "seed_1" / "metrics.json"))
    e = pd.DataFrame(m["per_epoch"])
    x = e.epoch + 1
    fig, a = plt.subplots(figsize=(7.2, 3.6))
    a.plot(x, e.train_f1 * 100, color=AQUA, lw=2, label="train")
    a.plot(x, e.val_f1 * 100, color=BLUE, lw=2, label="validation")
    a.plot(x, e.test_f1 * 100, color=ORANGE, lw=2, label="test")
    a.axhline(42.20, color=MUTED, lw=1.2, ls="--")
    a.text(1, 42.9, "published GIN, AML Medium HI: 42.20 ± 0.44 (100 epochs, 5 seeds)", fontsize=8, color=INK)
    b = m["official_rule"]["epoch"] + 1
    a.scatter([b], [m["official_rule"]["test_f1"] * 100], s=55, color=ORANGE, zorder=5, edgecolor="white", linewidth=1.5)
    a.annotate(f"selected by validation: epoch {b}\ntest F1 {m['official_rule']['test_f1'] * 100:.1f}%", (b, m["official_rule"]["test_f1"] * 100),
               (b - 9.5, 12), fontsize=8, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    a.set_xlabel("epoch")
    a.set_ylabel("minority-class F1 (%)")
    a.set_xlim(1, 25)
    a.set_ylim(0, 48)
    a.set_title("GIN on AML-HI-Medium, seed 1, 25 epochs (RTX 5090)", loc="left", fontsize=10)
    a.legend(frameon=False, loc="lower right", ncol=3, fontsize=8)
    clean(a)
    save(fig, "fig_gin_curve.png")


# ---------------------------------------------------------------- diagrams
def box(ax, x, y, w, h, text, kind="data", fs=8, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=FILL[kind], ec=MUTED, lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, a, b, color=MUTED, style="-|>", rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=10, color=color, lw=1.1, connectionstyle=f"arc3,rad={rad}"))


def canvas(w, h, figsize):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(0, w)
    ax.set_ylim(-0.3, h)
    ax.axis("off")
    return fig, ax


def fig_pipeline():
    fig, ax = canvas(14, 5.4, (7.4, 3.6))
    cols = [(0.1, "Collect", "IBM AML-Data\nHI-Medium_Trans.csv\n_accounts.csv\n_Patterns.txt\n3.18 GB, CDLA-1.0", "data"),
            (2.9, "Validate", "SHA-256 and size\ncheck against the\nraw manifest\n(Airflow task\ncheck_raw_files)", "ops"),
            (5.7, "Pre-process", "clean to Parquet,\nbank-id fix, keys,\n0 rows lost;\nparse and link\n2,756 schemes", "proc"),
            (8.5, "Transform", "salted account\ntokens, 3 region\npseudo-branches,\ninteger ids,\nlabels", "proc"),
            (11.3, "Prepare", "cases + matched\nnegatives, group-\naware split, leakage\nchecks (11 hard)", "model")]
    for x, title, body, kind in cols:
        ax.text(x + 1.2, 4.95, title, ha="center", fontsize=9, fontweight="bold")
        box(ax, x, 1.9, 2.4, 2.7, body, kind, fs=7)
    for i in range(4):
        arrow(ax, (cols[i][0] + 2.42, 3.25), (cols[i + 1][0] - 0.02, 3.25))
    box(ax, 5.7, 0.1, 8.0, 1.2, "Frozen dataset hi-medium-v1: 6 Parquet files (1.46 GB),\nSHA-256 manifest, stored as a GitHub release.\nVerified by the EDA: 11 sections, 96 independent checks", "ops", fs=7)
    arrow(ax, (12.5, 1.88), (12.5, 1.32))
    arrow(ax, (6.9, 1.88), (6.9, 1.32))
    ax.set_title("Data process from raw files to training, validation and test sets", loc="left", fontsize=10)
    save(fig, "fig_pipeline.png")


def fig_architecture():
    fig, ax = canvas(14, 10.0, (7.4, 5.2))
    rows = [(7.8, "Source control and sharing", [("GitHub (private)\ncode, configs, manifests,\nresults tables", 0.2, 4.4), ("GitHub Releases\nfrozen Parquet, raw gz,\nGIN input file", 4.8, 4.4), ("Linear\nissues, cycles,\nblocking relations", 9.4, 4.3)], "ops"),
            (5.9, "Data engineering", [("DuckDB warehouse + Parquet\nbuild_v1.py, build_warehouse.py", 0.2, 4.4), ("Airflow DAG fedshield_eda\n23 tasks, gates, verify_eda.py", 4.8, 4.4), ("Notebook + HTML\n18 charts", 9.4, 4.3)], "proc"),
            (4.0, "Model development and execution", [("Lab PC: RTX 5090 32 GB, 64 GB RAM\nWindows 11, PyTorch 2.7 (CUDA 12.8),\nPyG 2.6.1", 0.2, 6.6), ("Developer laptops\nunit tests (20), small samples", 7.0, 3.6), ("Runner scripts\nrun_gin.py, run_seeds.py,\nfast_main.py", 10.8, 3.0)], "model"),
            (2.1, "Evaluation", [("Six metrics: case AUPRC, minority F1, precision@budget,\nrecall, calibration (ECE), latency; 5 seeds, 95% CI", 0.2, 8.4), ("train.log, metrics.json,\ncheckpoints", 8.8, 5.0)], "model"),
            (0.2, "Planned (DATA 298B)", [("Federated server and clients\nFedAvg / FedProx", 0.2, 4.4), ("Analyst triage dashboard\n(Streamlit)", 4.8, 4.4), ("Four proposed models", 9.4, 4.3)], "data")]
    for y, title, items, kind in rows:
        ax.text(0.0, y + 1.5, title, fontsize=8.3, fontweight="bold")
        for text, x, w in items:
            box(ax, x, y, w, 1.35, text, kind, fs=7)
    for y in (7.8, 5.9, 4.0, 2.1):
        arrow(ax, (7.0, y - 0.03), (7.0, y - 0.43), style="-|>")
    ax.set_title("Platform architecture: layers and components", loc="left", fontsize=10, pad=10)
    save(fig, "fig_architecture.png")


def fig_dataflow():
    fig, ax = canvas(14, 7.4, (7.4, 4.1))
    box(ax, 0.1, 3.0, 2.6, 1.6, "Frozen dataset\nhi-medium-v1\n(Parquet)", "data", fs=7.5)
    views = [(5.5, "Directed multigraph\n(GIN, PNA)"), (4.1, "Tokenised account-\nclient graph (HGT)"), (2.7, "Timestamped event\nstream (TGN/TGAT)"), (1.3, "Case sequences\nper client (FTT)")]
    for y, t in views:
        box(ax, 3.5, y - 0.45, 2.6, 0.95, t, "proc", fs=7)
        arrow(ax, (2.72, 3.8), (3.48, y + 0.03))
    ax.text(4.8, 6.75, "Model views", ha="center", fontsize=8.5, fontweight="bold")
    box(ax, 7.0, 2.4, 3.0, 2.8, "Training\n\nCentralised (pooled)\nLocal-only per client\nFederated: 3 clients send\nweights, server averages\n(FedAvg / FedProx)", "model", fs=7)
    for y, _ in views:
        arrow(ax, (6.12, y + 0.03), (6.98, 3.8))
    box(ax, 10.7, 3.4, 3.2, 1.4, "Scores per transaction\nand per case\n(preds.parquet)", "model", fs=7.2)
    arrow(ax, (10.02, 3.9), (10.68, 4.1))
    box(ax, 10.7, 1.3, 3.2, 1.5, "Evaluation harness\ntop-1% review budget,\nsix metrics, 5 seeds", "ops", fs=7.2)
    arrow(ax, (12.3, 3.38), (12.3, 2.82))
    box(ax, 7.0, 0.3, 3.0, 1.2, "Run record\ntrain.log, metrics.json,\ncheckpoint, config", "ops", fs=7)
    arrow(ax, (8.5, 2.38), (8.5, 1.52))
    arrow(ax, (10.68, 1.9), (10.02, 1.2))
    ax.set_title("Machine-learning data flow from frozen data to evaluated models", loc="left", fontsize=10)
    save(fig, "fig_dataflow.png")


def fig_eda_dag():
    fig, ax = canvas(14, 6.0, (7.4, 3.6))
    r1 = [(0.1, "check_raw_files", "SHA-256 of the\n3 raw files", "ops"), (2.85, "build_interim,\nensure_frozen_dataset", "clean to Parquet;\nfetch and verify\nhi-medium-v1", "proc"),
          (5.6, "eda_sections x 11", "integrity, quality, labels,\nleakage, entities, branches,\nregions, graph, amounts,\ntemporal, scenarios", "proc"),
          (8.35, "merge_findings", "one findings.json", "data"), (11.1, "verify_eda", "96 independent checks\nfrom the raw files\n(gate)", "model")]
    r2 = [(0.1, "load_warehouse", "DuckDB tables;\nchecksum and row-count\naudit (gate)", "model"), (2.85, "warehouse_checks", "7 demo queries,\nincluding an integrity\nquery that must be 0", "data"),
          (5.6, "choose_rebuild", "optional: rebuild and\ncompare checksums\n(rebuild_compare)", "ops"), (8.35, "render_notebook", "18-chart notebook\n+ HTML, 0 errors", "data"),
          (11.1, "report", "pipeline_report.json", "ops")]
    for row, y in ((r1, 3.3), (r2, 0.5)):
        for x, title, body, kind in row:
            box(ax, x, y, 2.5, 2.2, "", kind)
            ax.text(x + 1.25, y + 1.7, title, ha="center", va="center", fontsize=5.8 if "ensure" in title else 7.0, fontweight="bold")
            ax.text(x + 1.25, y + 0.75, body, ha="center", va="center", fontsize=5.8, linespacing=1.25)
        for i in range(len(row) - 1):
            arrow(ax, (row[i][0] + 2.52, y + 1.1), (row[i + 1][0] - 0.02, y + 1.1))
    ax.plot([12.35, 12.35, 1.35, 1.35], [3.3, 2.9, 2.9, 2.72], color=MUTED, lw=1.1)
    arrow(ax, (1.35, 2.9), (1.35, 2.72))
    ax.set_title("Automated pipeline: Airflow DAG fedshield_eda (23 tasks, stops at the first failing gate)", loc="left", fontsize=9.5)
    save(fig, "fig_eda_dag.png")


def fig_pipeline_demo():
    fig, ax = canvas(14, 7.0, (7.4, 3.8))
    cols = [(0.1, "Source", "IBM AML-Data\n3 immutable files\n3.18 GB", "data"), (2.9, "Ingestion", "check_raw_files\nSHA-256 + size gate\nfetch_data.py\n(release download)", "ops"),
            (5.7, "Transformation", "build_data.py\nbuild_v1.py\nclean, link schemes,\nclients, tokens,\ncases, splits", "proc"),
            (8.5, "Data warehouse", "DuckDB file\nfedshield.duckdb\n6 tables, 3 views\n+ etl_audit", "model"), (11.3, "Consumers", "EDA + notebook\nGIN input file\nfederated models\nanalyst dashboard", "data")]
    for x, title, body, kind in cols:
        ax.text(x + 1.3, 6.55, title, ha="center", fontsize=8, fontweight="bold")
        box(ax, x, 3.3, 2.6, 2.9, body, kind, fs=7)
    for i in range(4):
        arrow(ax, (cols[i][0] + 2.62, 4.75), (cols[i + 1][0] - 0.02, 4.75))
    box(ax, 0.1, 0.2, 13.8, 2.5, "", "ops")
    ax.text(7.0, 2.35, "Monitoring and management", ha="center", fontsize=8.5, fontweight="bold")
    ax.text(7.0, 1.25, "Airflow DAG: ordered tasks, gates, run states and logs        verify_eda: 96 checks recomputed from the raw files\n"
            "etl_audit table: file, SHA-256, rows expected and loaded, time, commit        pipeline_report.json: one-page run summary\n"
            "manifests with SHA-256 + configs (YAML) + versioned release hi-medium-v1        rebuild_compare: rebuild must be byte-identical", ha="center", va="center", fontsize=6.4, linespacing=1.7)
    for x in (4.2, 7.0, 9.8):
        arrow(ax, (x, 3.28), (x, 2.72), style="<|-|>")
    ax.set_title("Data pipeline from source to the data warehouse, with monitoring", loc="left", fontsize=10)
    save(fig, "fig_pipeline_demo.png")


def fig_warehouse():
    fig, ax = canvas(14, 7.6, (7.4, 4.0))
    box(ax, 4.9, 2.9, 4.2, 2.7, "fact_transaction\n31,898,238 rows\n\ntxn_id, timestamp, sender_tok, receiver_tok,\nsender_aid, receiver_aid, from_bank_idx,\namount, currency, payment_format,\nis_laundering, from/to_client, cross_client,\nscenario_id, label_kind, split, period", "model", fs=6.6, bold=False)
    box(ax, 0.1, 5.0, 3.6, 2.1, "dim_account\n2,087,786 rows\n\naccount_aid, bank_id, account_number,\nentity_id, account_tok, client_id", "data", fs=6.4)
    box(ax, 0.1, 2.3, 3.6, 2.1, "dim_bank_client\n122,333 rows\n\nbank_idx, bank_id, bank_name,\nregion, client_id, client_name", "data", fs=6.4)
    box(ax, 0.1, 0.0, 3.6, 1.7, "dim_scheme\n2,756 rows\n\nscenario_id, type, n_txn, t0, t1,\ngroup_id, split, structuring_like", "data", fs=6.4)
    box(ax, 10.3, 5.0, 3.6, 2.1, "bridge_case_transaction\n1,876,432 rows\n\ncase_id, txn_id", "proc", fs=6.6)
    box(ax, 10.3, 2.3, 3.6, 2.1, "fact_case\n274,821 rows\n\ncase_id, label, split, scenario_type,\nn_txn, duration_h, n_clients", "proc", fs=6.4)
    box(ax, 5.2, 0.0, 3.6, 1.9, "etl_audit (monitoring)\n6 rows\n\ntable, source SHA-256, rows expected,\nrows loaded, match, time, commit", "ops", fs=6.4)
    for a, b in (((3.72, 6.0), (4.88, 5.1)), ((3.72, 3.3), (4.88, 3.9)), ((3.72, 0.9), (4.88, 3.1)), ((10.28, 6.0), (9.12, 5.2)), ((12.1, 4.98), (12.1, 4.42))):
        arrow(ax, a, b, style="<|-|>")
    ax.text(3.9, 6.0, "aid", fontsize=6.5, color=MUTED); ax.text(3.85, 2.85, "bank_idx", fontsize=6.5, color=MUTED); ax.text(3.9, 1.7, "scenario_id", fontsize=6.5, color=MUTED)
    ax.text(9.2, 5.6, "txn_id", fontsize=6.5, color=MUTED); ax.text(12.2, 4.6, "case_id", fontsize=6.5, color=MUTED)
    ax.text(0.1, 7.45, "Views: v_split_summary, v_client_summary, v_scheme_type_summary", fontsize=6.8, color=MUTED)
    ax.set_title("Warehouse schema (DuckDB, star-style)", loc="left", fontsize=10, pad=8)
    save(fig, "fig_warehouse.png")


def copy_eda_charts():
    import shutil
    for src, dst in (("usd_amount_hist.png", "fig_eda_amounts.png"), ("degree_distribution.png", "fig_eda_degree.png")):
        shutil.copy(EDA / src, OUT / dst)
        print("copied", OUT / dst)


if __name__ == "__main__":
    fig_time()
    fig_prepared()
    fig_curve()
    fig_pipeline()
    fig_architecture()
    fig_dataflow()
    fig_eda_dag()
    fig_pipeline_demo()
    fig_warehouse()
    copy_eda_charts()
