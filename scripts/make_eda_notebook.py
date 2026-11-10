"""Builds notebooks/02_hi-medium_eda_walkthrough.ipynb (executed afterwards with nbconvert; see scripts/render_notebook.py).

Usage: python scripts/make_eda_notebook.py
"""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


# ------------------------------------------------------------------ title
md("""
# FedShield: EDA walkthrough on IBM AMLworld **HI-Medium**
*Federated AML triage for cross-branch structuring. DATA 298A, Group 5.*

**What this notebook is.** A guided tour of the dataset we chose for the whole project: what the raw data looked like,
what we checked, what we found, and the decisions that followed. It reads the *frozen* dataset (`hi-medium-v1`) and the
saved outputs of our EDA scripts, so every cell runs in seconds and every number can be traced to a script.

**How to read it.** Each section has three parts: *what we check*, *the evidence* (table or chart), *what we decided*.

| Section | Question it answers |
|---|---|
| 1. The raw data | What did we start with? |
| 2. Cleaning and integrity | Can we trust it? What was broken? |
| 3. Class imbalance | How rare is fraud? |
| 4. Fraud by payment format and currency | Does any column give the answer away? |
| 5. Fraud over time | Is the timeline trustworthy? |
| 6. Amounts | Do fraud amounts look different? Is there threshold structuring? |
| 7. Labels vs schemes | Why do 12,487 laundering rows belong to no scheme? |
| 8. The laundering schemes | How big, how long, how tangled? |
| 9. The transaction graph | What does the network look like? |
| 10. Banks and branches | How do we create federated "branches"? |
| 11. Shortcut check | Can one simple column predict fraud? |
| 12. Cases and splits | What exactly do the models train and get tested on? |
| 13. Leakage checks | Is the benchmark clean? |
| 14. Decisions and limits | What is locked in, and what should we not over-claim? |

*Charts use one fixed colour code throughout: **blue = normal / all transactions**, **orange = laundering**.*
""")

# ------------------------------------------------------------------ setup
md("## 0. Setup")
code("""
import json, re, warnings, platform, sys
import duckdb, numpy as np, pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from IPython.display import display, Markdown

from fedshield.utils.config import get_paths

warnings.filterwarnings("ignore")
DATASET, VERSION = "HI-Medium", "hi-medium-v1"
P = get_paths()
FROZEN = P["processed_dir"] / VERSION          # frozen dataset (hi-medium-v1)
EDA = P["results_dir"] / "eda" / DATASET        # saved outputs of scripts/run_eda.py
MAN = json.load(open(P["manifest_dir"] / f"{VERSION}_manifest.json"))
FIND = json.load(open(EDA / "findings.json"))

# Chart style: one validated palette (blue, orange, aqua). Text always wears ink colours, never the series colour.
NORMAL, FRAUD, THIRD = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#dcdbd6", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.titlecolor": INK, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "font.size": 10, "figure.dpi": 110,
})
pd.set_option("display.max_colwidth", 160, "display.width", 200)

con = duckdb.connect()
con.execute("PRAGMA memory_limit='8GB'")
TX = f"read_parquet('{FROZEN / 'transactions_v1.parquet'}')"     # 31.9M transactions
CASES = f"read_parquet('{FROZEN / 'cases.parquet'}')"            # cases the models are scored on
SCEN = f"read_parquet('{FROZEN / 'scenarios_v1.parquet'}')"      # laundering schemes
q = lambda sql: con.execute(sql).df()
fmt = lambda v: f"{int(round(v)):,}"

print(f"dataset {DATASET} | version {VERSION} | built from commit {MAN['git_commit']}")
print("python", sys.version.split()[0], "| duckdb", duckdb.__version__, "| pandas", pd.__version__)
""")

# ------------------------------------------------------------------ 1 raw data
md("""
## 1. The raw data
**What we check.** What files exist, how big, and what each column means.

IBM's AMLworld is a *synthetic* world of banks, people and companies. We use the **HI-Medium** variant: HI means a higher
share of laundering, Medium is the size. Three files come with it.
""")
code("""
files = pd.DataFrame(MAN["source_manifest"]["files"])
files["size_MB"] = (files.bytes / 1e6).round(1)
files["sha256 (first 16)"] = files.sha256.str[:16]
display(files[["file", "size_MB", "lines", "sha256 (first 16)"]])
print("The SHA-256 fingerprints are stored in manifests/HI-Medium_manifest.json so nobody can silently work from a different copy.")
""")
code("""
cols = pd.DataFrame([
    ("Timestamp", "when the transfer happened (minute resolution)"),
    ("From Bank / To Bank", "bank code of sender / receiver"),
    ("Account (1st / 2nd)", "sender account / receiver account (the CSV repeats the name 'Account')"),
    ("Amount Paid / Received", "amount in the payment / receiving currency"),
    ("Payment / Receiving Currency", "one of 15 currencies (incl. Bitcoin)"),
    ("Payment Format", "ACH, Cheque, Credit Card, Cash, Wire, Reinvestment, Bitcoin"),
    ("Is Laundering", "the label: 1 = part of a laundering pattern or flow, 0 = normal"),
], columns=["Column in HI-Medium_Trans.csv", "Meaning"])
display(cols)
print("HI-Medium_accounts.csv: one row per account (bank, account, owner entity).  HI-Medium_Patterns.txt: the labelled laundering schemes.")
""")
md("A few rows from the frozen, cleaned version (one row per transfer):")
code("""
display(q(f\"\"\"SELECT txn_id, timestamp, from_bank, sender_account, to_bank, receiver_account,
                 amount_paid, payment_currency, payment_format, is_laundering
          FROM {TX} WHERE txn_id <= 6 ORDER BY txn_id\"\"\"))
""")

# ------------------------------------------------------------------ 2 integrity
md("""
## 2. Cleaning and integrity
**What we check.** Nothing lost, nothing malformed, and whether the raw fields mean what they seem to.

**Why it matters.** Models inherit every data bug silently. Two real problems turned up (below) that would have corrupted the
branch groups and the account graph.
""")
code("""
I = FIND["integrity"]
rows = [
    ("Transactions (in = out of cleaning)", fmt(I["n"])),
    ("Rows with bad timestamp / amount / label / missing id", "0"),
    ("Laundering transactions", f"{fmt(I['pos'])}  ({I['pos_rate_pct']:.3f}%)"),
    ("Time span", f"{I['t0'][:10]} to {I['t1'][:10]}"),
    ("Accounts (rows in accounts file / used in transfers)", f"{fmt(I['accounts_table']['n_rows'])} / {fmt(I['txn_accounts_used'])}"),
    ("Banks", fmt(I["accounts_table"]["banks"])),
    ("Transfers to the same account / same bank", f"{fmt(I['self_acct'])} ({100*I['self_acct']/I['n']:.1f}%) / {fmt(I['same_bank'])} ({100*I['same_bank']/I['n']:.1f}%)"),
    ("Cross-currency transfers", fmt(I["cross_ccy"])),
    ("Exact repeated rows (kept)", fmt(I["dup_extra_rows"])),
    ("(bank, account) pairs missing from accounts file", str(I["txn_bank_account_pairs_missing_in_accounts"])),
]
display(pd.DataFrame(rows, columns=["Check", "Result"]))
""")
md("""
**Column quality.** DuckDB's `SUMMARIZE` over every column of the cleaned transactions (approximate distinct counts). No column has a missing value.
""")
code("""
cq = pd.read_csv(EDA / "column_quality_transactions.csv")
display(cq[["column_name", "column_type", "min", "max", "approx_unique", "null_percentage"]])
""")
md("""
**Problem 1: bank codes are padded inconsistently.** In the transactions file the *same* bank can appear as `010` and `0010`.
The accounts file has no padding. Joining on the raw code fails for every row, and grouping by it would split one bank in two.
We added a canonical `from_bank_id` / `to_bank_id` (leading zeros stripped) and use it everywhere.
""")
code("""
pad_n = q(f"SELECT count(*) c FROM (SELECT from_bank_id FROM {TX} GROUP BY 1 HAVING count(DISTINCT from_bank) > 1)").c[0]
print(f"{pad_n:,} banks appear under more than one raw code. Examples:")
display(q(f\"\"\"SELECT from_bank_id AS canonical_bank_id, string_agg(DISTINCT from_bank, '  |  ') AS raw_codes_seen
          FROM {TX} GROUP BY 1 HAVING count(DISTINCT from_bank) > 1 ORDER BY 1 LIMIT 6\"\"\"))
""")
md("""
**Problem 2: the same account number can belong to two different banks** (24 cases here). An account must be identified by
*(bank, account number)*, never by the number alone.
""")
code("""
display(pd.read_csv(EDA / "duplicate_account_numbers.csv").head(6))
t = I["timestamp_ties"]
print(f"Timestamps have minute resolution: {t['ts_with_ties']:,} minutes hold several transfers, up to {t['max_per_minute']:,} in a single minute.")
print("Decision: event order inside a minute is undefined, so temporal models break ties by txn_id.")
""")

# ------------------------------------------------------------------ 3 imbalance
md("""
## 3. Class imbalance
**What we check.** How rare is laundering, and what kinds of laundering rows exist?

**Why it matters.** "Always predict normal" would be 99.9% accurate, so accuracy is useless here. We use AUPRC, precision at a
review budget, and minority-class F1 instead.
""")
code("""
kc = q(f"SELECT label_kind, count(*) n FROM {TX} GROUP BY 1").set_index("label_kind").n
normal, scheme, isolated = int(kc["normal"]), int(kc["scenario"]), int(kc["isolated_laundering"])
fraud = scheme + isolated
total = normal + fraud

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1, 1.1]})
b = ax[0].bar(["Normal", "Laundering"], [normal, fraud], color=[NORMAL, FRAUD], width=0.5)
ax[0].set_yscale("log"); ax[0].set_ylim(1e3, 2e8)
for rect, v, p in zip(b, [normal, fraud], [100 * normal / total, 100 * fraud / total]):
    ax[0].text(rect.get_x() + rect.get_width() / 2, v * 1.4, f"{v:,}\\n{p:.3f}%", ha="center", va="bottom", color=INK)
ax[0].set_title("Laundering is about 1 in 900 transactions"); ax[0].set_ylabel("transactions (log scale)")
ax[0].yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v:,.0f}"))

b = ax[1].bar(["In a laundering scheme\\n(forms cases)", "Isolated\\n(no scheme behind it)"], [scheme, isolated], color=FRAUD, width=0.5)
for rect, v in zip(b, [scheme, isolated]):
    ax[1].text(rect.get_x() + rect.get_width() / 2, v + 400, f"{v:,}\\n{100*v/fraud:.0f}% of laundering", ha="center", va="bottom", color=INK)
ax[1].set_ylim(0, 30000); ax[1].set_title("Two kinds of laundering rows"); ax[1].set_ylabel("laundering transactions")
ax[1].yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v:,.0f}"))
plt.tight_layout(); plt.show()
""")
md("""
**Decision.** Only the scheme transactions form *cases* (groups an analyst can review). The isolated rows have no pattern behind
them, so they are scored only at the transaction level and never mixed into case metrics (decision D2).
""")

# ------------------------------------------------------------------ 4 format & currency
md("""
## 4. Fraud by payment format and currency
**What we check.** Does any single column give the answer away? If laundering lived only in one payment format, a model would
"learn" the format and nothing else.
""")
code("""
fm = pd.read_csv(EDA / "payment_format_rates.csv").sort_values("pos_pct")
cu = pd.read_csv(EDA / "currency_rates.csv").sort_values("pos_pct")
overall = 100 * fraud / total

fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1, 1.25]})
for a, d, key, title in ((ax[0], fm, "payment_format", "Laundering rate by payment format"),
                         (ax[1], cu, "payment_currency", "Laundering rate by payment currency")):
    a.barh(d[key], d.pos_pct, color=FRAUD, height=0.6)
    a.axvline(overall, color=INK2, lw=1, ls="--", label=f"overall rate {overall:.2f}%")
    a.legend(loc="lower right")
    for y, (v, n) in enumerate(zip(d.pos_pct, d.n)):
        a.text(v + 0.01, y, f"{v:.3f}%   (n={n/1e6:.2f}M)" if n >= 1e6 else f"{v:.3f}%   (n={n/1e3:,.0f}K)", va="center", fontsize=8.5, color=INK)
    a.set_title(title); a.set_xlabel("% of transactions that are laundering"); a.set_xlim(0, d.pos_pct.max() * 1.45)
    a.grid(axis="y", visible=False)
plt.tight_layout(); plt.show()
""")
md("""
**What it shows.** ACH carries 87% of all laundering (0.8% of ACH transfers); Wire and Reinvestment have none. Currency matters little.

**Decision.** `payment_format` is the strongest single hint, so every model is also run *without* it (rule R6). Section 11 measures
how strong the hint really is.
""")

# ------------------------------------------------------------------ 5 time
md("""
## 5. Fraud over time
**What we check.** Is activity steady across the 28 days? A timeline artifact could let a model cheat.
""")
code("""
d = pd.read_csv(EDA / "daily_activity.csv", parse_dates=["dt"])
tail_start = pd.Timestamp(MAN["params"]["tail_start"])
fig, ax = plt.subplots(3, 1, figsize=(11, 8.2), sharex=True)
specs = [("n", NORMAL, "Transactions per day", "transactions", False),
         ("pos", FRAUD, "Laundering transactions per day", "laundering transactions", False),
         ("pos_pct", FRAUD, "Laundering share of each day's transactions (log scale)", "% laundering", True)]
for a, (col, c, title, yl, lg) in zip(ax, specs):
    a.bar(d.dt, d[col], color=c, width=0.8)
    a.axvspan(tail_start - pd.Timedelta(hours=12), d.dt.max() + pd.Timedelta(hours=12), color=GRID, alpha=0.55, lw=0)
    a.set_title(title); a.set_ylabel(yl)
    if lg: a.set_yscale("log")
    a.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}"))
ax[0].text(tail_start, ax[0].get_ylim()[1] * 0.9, "  late period", color=INK2, va="top")
plt.tight_layout(); plt.show()

T = FIND["tail"]
print(f"From {tail_start:%Y-%m-%d}: only {T['txns']:,} transactions, {T['pos_pct_in_tail']:.1f}% of them laundering; "
      f"{T['pos']:,} positives = {T['share_of_all_positives_pct']:.1f}% of all laundering; {T['scenarios_touching_tail']:,} schemes touch this period.")
""")
md("""
**What it shows.** Normal traffic runs at 1 to 4 million transactions a day, then **disappears after Sep 16** while the laundering
schemes keep finishing. In the last days almost every transaction is laundering.

**Why it matters.** A model that can see the date (or how busy the network is) could learn "late = laundering" without learning any behaviour.
Also, 38% of the positives in the published temporal test split come from this period.

**Decisions.** No absolute-time features (R4). The case benchmark uses only the dense period before Sep 17 (R8); tail transactions stay in the data for
transaction-level work.
""")
code("""
h = pd.read_csv(EDA / "hourly_activity.csv")
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.plot(h.hr, h.pos_pct, color=FRAUD, lw=1.8, marker="o", ms=4)
ax.axhline(overall, color=INK2, lw=1, ls="--"); ax.text(23, overall, " overall", va="bottom", ha="right", color=INK2, fontsize=8.5)
ax.set_title("Laundering share by hour of day (peaks 11:00 to 16:00, about 5x the night-time low)"); ax.set_xlabel("hour of day"); ax.set_ylabel("% laundering"); ax.set_ylim(0)
plt.tight_layout(); plt.show()
""")
md("""
Time of day matters a little (the share is about 5 times higher at midday than at night), but it is a weak single predictor (section 11). Only *absolute dates* are banned as model features.
""")

# ------------------------------------------------------------------ 6 amounts
md("""
## 6. Amounts
**What we check.** Do laundering amounts look different, and is there any sign of *threshold structuring* (splitting amounts just below a
reporting limit such as $10,000)? Structuring is the project's name-sake, so this matters.
""")
code("""
h = q(f\"\"\"SELECT is_laundering AS y, floor(log10(amount_paid) * 10) / 10 AS b, count(*) AS n
           FROM {TX} WHERE payment_currency = 'US Dollar' AND amount_paid > 0 GROUP BY 1, 2 ORDER BY 1, 2\"\"\")
fig, ax = plt.subplots(figsize=(9, 3.8))
for y, c, lab in ((0, NORMAL, "Normal"), (1, FRAUD, "Laundering")):
    s = h[h.y == y]
    ax.plot(s.b, s.n / s.n.sum(), color=c, lw=2, label=lab)
ax.axvline(4, color=INK2, lw=1, ls="--"); ax.text(4.05, ax.get_ylim()[1] * 0.92, r"\\$10,000", color=INK2, fontsize=9)
ax.set_xticks(range(-2, 11, 2)); ax.set_xticklabels([f"1e{k}" if k else "1" for k in range(-2, 11, 2)])
ax.set_title("USD payment amount (log scale): each class as a share of its own transactions")
ax.set_xlabel("amount in USD (log scale)"); ax.set_ylabel("share of class"); ax.legend(loc="upper left")
plt.tight_layout(); plt.show()
""")
code("""
fine = q(f\"\"\"SELECT floor(amount_paid / 1000)::INT AS k, is_laundering AS y, count(*) AS n FROM {TX}
              WHERE payment_currency = 'US Dollar' AND amount_paid >= 2000 AND amount_paid < 20000 GROUP BY 1, 2 ORDER BY 1, 2\"\"\")
tot = q(f"SELECT is_laundering AS y, count(*) AS n FROM {TX} WHERE payment_currency = 'US Dollar' GROUP BY 1").set_index("y").n
fig, ax = plt.subplots(figsize=(9, 3.9))
for y, c, lab in ((0, NORMAL, "Normal"), (1, FRAUD, "Laundering")):
    s_ = fine[fine.y == y]
    ax.plot(s_.k + 0.5, 100 * s_.n / tot[y], color=c, lw=2, marker="o", ms=4, label=lab)
ax.axvline(10, color=INK2, lw=1, ls="--"); ax.text(10.2, 7.3, r"\\$10,000 limit", color=INK2, fontsize=9)
ax.set_title(r"Per \\$1,000 of amount: laundering falls smoothly across the limit, no spike just below it")
ax.set_xlabel(r"USD amount in thousands (each point = a \\$1,000-wide bin)"); ax.set_ylabel("% of the class's USD transactions")
ax.set_xticks(range(2, 21, 2)); ax.set_ylim(0, 8.2); ax.legend(loc="upper right")
plt.tight_layout(); plt.show()
th = pd.read_csv(EDA / "usd_threshold_check.csv").set_index("l")
print(f"Just below the limit (9k to 10k): laundering {th.loc[1, 'pct_9k_to_10k']:.2f}% vs normal {th.loc[0, 'pct_9k_to_10k']:.2f}%.   "
      f"Just above (10k to 11k): laundering {th.loc[1, 'pct_10k_to_11k']:.2f}% vs normal {th.loc[0, 'pct_10k_to_11k']:.2f}%.")
""")
code("""
cm = pd.read_csv(EDA / "amount_by_currency.csv").sort_values("med")
fig, ax = plt.subplots(figsize=(8, 4.6))
ax.barh(cm.ccy, cm.med, color=NORMAL, height=0.6); ax.set_xscale("log")
for y, v in enumerate(cm.med):
    ax.text(v * 1.12, y, f"{v:,.2f}", va="center", fontsize=8.5, color=INK)
ax.set_xlim(0.03, cm.med.max() * 12); ax.set_title("Median payment amount by currency (units differ by 6 orders of magnitude)")
ax.set_xlabel("median amount, in the currency's own units (log scale)"); ax.grid(axis="y", visible=False)
plt.tight_layout(); plt.show()
""")
md("""
**What it shows.** Laundering amounts sit in a broad hump between about $1,000 and $10,000, higher than typical normal amounts. Per $1,000 of amount, laundering falls
*smoothly* across $10,000 (3.7% just below, 3.3% just above, against 0.9% and 0.8% for normal): the elevation is the same on both sides of the limit, so it is a general
"larger amounts" effect, **not** bunching under a threshold. (A step down at $5,000 is also visible; we have not investigated it.)
Currencies are on wildly different scales (a median Bitcoin payment is 0.07, a median Yen payment about 89,000).

**Decisions.** (1) AMLworld contains no reporting-threshold structuring, so "structuring-like" can only be an *operational proxy*
(fan-out, fan-in, scatter-gather, gather-scatter schemes; decision D3). (2) Amounts must be normalised per currency (R5).
""")

# ------------------------------------------------------------------ 7 labels vs schemes
md("""
## 7. Labels vs schemes: the "label gap"
**What we check.** 35,230 transactions are labelled laundering but the schemes file explains only 22,743. What are the other 12,487?
""")
code("""
lg = q(f\"\"\"SELECT payment_format, label_kind, count(*) n FROM {TX} WHERE is_laundering = 1 GROUP BY 1, 2\"\"\")
pv = lg.pivot(index="payment_format", columns="label_kind", values="n").fillna(0)
pv = pv.rename(columns={"scenario": "in a scheme", "isolated_laundering": "isolated"})
pv["total"] = pv.sum(axis=1); pv = pv.sort_values("total")
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.barh(pv.index, pv["in a scheme"], color=THIRD, height=0.6, label="in a scheme")
ax.barh(pv.index, pv["isolated"], left=pv["in a scheme"], color=FRAUD, height=0.6, label="isolated (no scheme)")
for y, (a_, b_) in enumerate(zip(pv["in a scheme"], pv["isolated"])):
    if a_: ax.text(a_ / 2, y, f"{int(a_):,}", ha="center", va="center", fontsize=8.5, color="white")
    if b_: ax.text(a_ + b_ + 250, y, f"{int(b_):,}", ha="left", va="center", fontsize=8.5, color=INK)
ax.set_title("Laundering transactions by payment format"); ax.set_xlabel("laundering transactions"); ax.legend(loc="lower right")
ax.grid(axis="y", visible=False); ax.set_xlim(0, pv.total.max() * 1.12)
plt.tight_layout(); plt.show()
L = FIND["labels"]
print(f"Isolated rows form {L['unmatched_groups']:,} separate groups (median size {L['unmatched_group_size_median']:.0f}); only {int(L['touch']['touch_scenario_acct']):,} touch an account used by a scheme.")
""")
md("""
**What it shows.** Every scheme transaction is ACH (22,740 of 22,743; the other 3 are Bitcoin). Every Cheque, Credit Card and Cash laundering
row is isolated, and so are 8,006 ACH rows. They are lone transactions with no pattern behind them.

**Decision (D2).** A *case* = one laundering scheme. The isolated rows stay as transaction-level labels and are reported separately.
We have not confirmed from the AMLworld paper what they represent, so we do not claim to know.
""")

# ------------------------------------------------------------------ 8 schemes
md("""
## 8. The laundering schemes
**What we check.** The 2,756 schemes are the raw material of our cases: their types, sizes, durations, and how much they overlap.
""")
code("""
sc = q(f"SELECT scenario_id, type, n_txn_full, epoch(t1 - t0) / 3600.0 AS duration_h, group_id, split, truncated FROM {SCEN}")
order = sc.groupby("type").size().sort_values().index.tolist()
fig, ax = plt.subplots(1, 3, figsize=(13, 4.2), gridspec_kw={"width_ratios": [0.9, 1.1, 1.1]})
cnt = sc.groupby("type").size().reindex(order)
ax[0].barh(order, cnt, color=FRAUD, height=0.6)
for y, v in enumerate(cnt): ax[0].text(v + 4, y, str(v), va="center", fontsize=9)
ax[0].set_title("Schemes by type"); ax[0].set_xlim(0, cnt.max() * 1.15); ax[0].grid(axis="y", visible=False)
for a, col, title, yl in ((ax[1], "n_txn_full", "Transactions per scheme", "transactions"),
                          (ax[2], "duration_h", "Duration of a scheme", "hours (first to last transfer)")):
    data = [sc[sc.type == t][col].values for t in order]
    bp = a.boxplot(data, vert=False, tick_labels=order, patch_artist=True, widths=0.55, showfliers=False,
                   medianprops=dict(color=INK, lw=1.5), whiskerprops=dict(color=INK2), capprops=dict(color=INK2))
    for p_ in bp["boxes"]: p_.set(facecolor=FRAUD, alpha=0.75, edgecolor=INK2)
    a.set_title(title); a.set_xlabel(yl); a.grid(axis="y", visible=False)
    if a is not ax[0]: a.set_yticklabels([])
plt.tight_layout(); plt.show()
print(f"Median scheme: {sc.n_txn_full.median():.0f} transactions over {sc.duration_h.median():.0f} hours; largest {sc.n_txn_full.max()} transactions, longest {sc.duration_h.max():.0f} hours.")
""")
md("""
**Account reuse.** Schemes are not independent: some accounts are used by many schemes. That matters for the train/test split, because a
model that has seen an account in training would recognise it in testing.
""")
code("""
reuse = q(f\"\"\"SELECT k, count(*) AS accounts FROM (
            SELECT aid, count(DISTINCT scenario_id) AS k FROM (
               SELECT sender_aid AS aid, scenario_id FROM {TX} WHERE scenario_id IS NOT NULL
               UNION ALL SELECT receiver_aid, scenario_id FROM {TX} WHERE scenario_id IS NOT NULL) GROUP BY 1) GROUP BY 1 ORDER BY 1\"\"\")
gs = sc.groupby("group_id").size().sort_values(ascending=False).reset_index(drop=True)

fig, ax = plt.subplots(1, 2, figsize=(12, 3.9))
ax[0].bar(reuse.k, reuse.accounts, color=NORMAL, width=0.8); ax[0].set_yscale("log")
ax[0].set_title("How many schemes share an account?"); ax[0].set_xlabel("number of schemes an account appears in"); ax[0].set_ylabel("accounts (log scale)")
ax[0].annotate(f"{int(reuse[reuse.k > 1].accounts.sum()):,} accounts appear\\nin 2 or more schemes", (reuse.k.max() * 0.45, reuse.accounts.max() * 0.2), color=INK)
ax[1].plot(np.arange(1, len(gs) + 1), gs.values, color=NORMAL, lw=0, marker="o", ms=3.5)
ax[1].set_xscale("log"); ax[1].set_yscale("log")
ax[1].set_title("Independent groups of schemes (account-connected)"); ax[1].set_xlabel("group rank (log)"); ax[1].set_ylabel("schemes in the group (log)")
ax[1].annotate(f"largest group: {gs.iloc[0]} schemes\\n({100*gs.iloc[0]/gs.sum():.0f}% of all)", (1.4, gs.iloc[0] * 0.55), color=INK)
plt.tight_layout(); plt.show()
print(f"{len(gs):,} independent groups; {int((gs == 1).sum()):,} are a single scheme; the largest holds {gs.iloc[0]} schemes.")
""")
md("""
**Decision (D5).** Whole groups go to train, validation or test together, so *no account is shared between splits*. The largest group (449 schemes) cannot be divided without sharing accounts, so it is
pinned to train. This is real behaviour in the data (reused "mule" accounts), not a quirk of our code.
""")

# ------------------------------------------------------------------ 9 graph
md("""
## 9. The transaction graph
**What we check.** Treat accounts as nodes and transfers as edges. What does the network look like? This drives how graph models (TGN, HGT, GIN) must
be built.
""")
code("""
od = q(f"SELECT d, count(*) AS accounts FROM (SELECT count(*) AS d FROM {TX} GROUP BY sender_aid) GROUP BY 1 ORDER BY 1")
idg = q(f"SELECT d, count(*) AS accounts FROM (SELECT count(*) AS d FROM {TX} GROUP BY receiver_aid) GROUP BY 1 ORDER BY 1")
fig, ax = plt.subplots(1, 2, figsize=(12, 3.9), sharey=True)
for a, dd, name in ((ax[0], od, "outgoing"), (ax[1], idg, "incoming")):
    a.loglog(dd.d, dd.accounts, color=NORMAL, lw=0, marker="o", ms=3)
    a.set_title(f"Accounts by number of {name} transfers"); a.set_xlabel(f"{name} transfers per account (log)")
ax[0].set_ylabel("accounts (log)")
ax[0].annotate(f"one account sends\\n{int(od.d.max()):,} transfers", (od.d.max(), 1.2), xytext=(od.d.max() / 300, 4), arrowprops=dict(arrowstyle="->", color=INK2), color=INK, ha="center")
plt.tight_layout(); plt.show()
G = FIND["graph"]
display(pd.DataFrame([
    ("Accounts (nodes)", fmt(G["nodes"])), ("Transfers (edges)", fmt(G["edges"])),
    ("Distinct sender-to-receiver pairs", fmt(G["unique_directed_pairs"])),
    ("Share of edges that repeat an existing pair", f"{G['multi_edge_share_pct']:.0f}%  (up to {G['max_parallel_edges']} between one pair)"),
    ("Connected components / largest component", f"{fmt(G['weak_components'])} / {G['giant_share_pct']:.0f}% of accounts"),
    ("Median transfers per account (out / in)", f"{G['out_deg_q']['0.5']:.0f} / {G['in_deg_q']['0.5']:.0f}"),
    ("Accounts that only send / only receive", f"{G['pct_nodes_out_only']:.1f}% / {G['pct_nodes_in_only']:.1f}%"),
    ("Mean outgoing transfers: laundering-involved vs other accounts", f"{G['laundering_node_mean_out_deg']:.1f} vs {G['normal_node_mean_out_deg']:.1f}"),
], columns=["Graph fact", "Value"]))
""")
md("""
**What it shows.** A very uneven network: most accounts have a handful of transfers, a few are enormous hubs (one account sends over a million), and 86% of
transfers repeat an account pair (a true *multigraph*). Laundering-involved accounts are about 7 times busier than others.

**Decisions.** Graph models must sample or cap neighbours around hubs (R15); the edge-repeat structure is why the published method adds port numbers and
reverse message passing to GIN.
""")

# ------------------------------------------------------------------ 10 banks & branches
md("""
## 10. Banks and branches
**What we check.** The data has banks but **no branches**, and our project needs separate parties that cannot share raw data. How should we
create them?
""")
code("""
bk = q(f"SELECT count(*) AS n FROM {TX} GROUP BY from_bank_idx ORDER BY n DESC")
cum = bk.n.cumsum() / bk.n.sum(); rank = np.arange(1, len(bk) + 1) / len(bk)
fig, ax = plt.subplots(figsize=(7.5, 3.8))
ax.plot(rank * 100, cum * 100, color=NORMAL, lw=2); ax.set_xscale("log")
for pct in (1, 10):
    v = cum.iloc[int(len(bk) * pct / 100) - 1] * 100
    ax.plot([pct], [v], "o", color=INK); ax.text(pct * 1.15, v - 5, f"top {pct}% of banks send {v:.0f}%", fontsize=9)
ax.set_title(f"{len(bk):,} banks, very unequal in size"); ax.set_xlabel("share of banks, largest first (%, log scale)"); ax.set_ylabel("cumulative % of transactions sent")
plt.tight_layout(); plt.show()
""")
md("""
**Two ways to group banks into 3 "branches".** We compared them on the one thing that matters: *does laundering cross between branches more
often than normal activity does?* If not, "cross-branch laundering" would be a meaningless idea.
""")
code("""
rand = FIND["branches"]["d1_sim"][0]            # random size-balanced grouping, N=3
reg = FIND["regions"]["group"]                  # region groups from bank names
names = ["Random groups\\n(rejected)", "Region groups\\n(US / Europe / Rest of World, chosen)"]
allv = [rand["cross_client_txn_pct"], reg["cross_txn_pct"]]
frd = [rand["cross_client_laundering_pct"], reg["cross_laundering_pct"]]
fig, ax = plt.subplots(figsize=(8, 4))
x = np.arange(2); w = 0.32
for off, vals, lab, c in ((-w / 2, allv, "All transactions", NORMAL), (w / 2, frd, "Laundering transactions", FRAUD)):
    bars = ax.bar(x + off, vals, w * 0.92, color=c, label=lab)
    for r, v in zip(bars, vals): ax.text(r.get_x() + r.get_width() / 2, v + 1, f"{v:.1f}%", ha="center", fontsize=9.5)
for i, (a_, f_) in enumerate(zip(allv, frd)):
    ax.text(i, max(a_, f_) + 9, f"laundering crosses {f_ / a_:.1f}x more often", ha="center", color=INK2, fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylim(0, 92); ax.set_ylabel("% of transactions that cross between branches")
ax.set_title("Region groups give laundering a real cross-branch signal"); ax.legend(loc="upper right")
plt.tight_layout(); plt.show()
""")
code("""
cg = pd.read_csv(EDA / "clients_region_groups.csv").sort_values("n", ascending=False)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].bar(cg.grp, cg.n / 1e6, color=NORMAL, width=0.55)
for i, v in enumerate(cg.n / 1e6): ax[0].text(i, v + 0.2, f"{v:.1f}M", ha="center")
ax[0].set_title("Transactions per branch (by sender)"); ax[0].set_ylabel("millions"); ax[0].grid(axis="x", visible=False)
ax[1].bar(cg.grp, cg.pos_pct, color=NORMAL, width=0.55)
for i, v in enumerate(cg.pos_pct): ax[1].text(i, v + 0.003, f"{v:.3f}%", ha="center")
ax[1].set_title("Laundering rate per branch"); ax[1].set_ylabel("% laundering"); ax[1].grid(axis="x", visible=False); ax[1].set_ylim(0, cg.pos_pct.max() * 1.25)
plt.tight_layout(); plt.show()
""")
md("""
**Decision (D1).** Branches = the three region groups, assigned from the country in each bank's name (unnamed banks are US-domestic). Laundering crosses
branches 3.6 times more often than normal traffic; random grouping would give only 1.1 times. The branches also differ in size and fraud rate,
which is a realistic *non-identical-data* test for federated learning. Caveat to state in the report: regions are inferred from bank names in a
synthetic dataset, not observed branches.
""")

# ------------------------------------------------------------------ 11 shortcuts
md("""
## 11. Shortcut check
**What we check.** For each single column we encode it using the first 60% of the timeline, then see how well that one column alone ranks the last 20%.
If one column scores very high, the label is leaking through it.
""")
code("""
sf = pd.read_csv(EDA / "single_feature_shortcuts.csv").sort_values("lift_vs_base")
base_rate = FIND["leakage"]["base_rate_test"]
fig, ax = plt.subplots(figsize=(8.5, 4.3))
colors = [FRAUD if f == "payment_format" else NORMAL for f in sf.feature]
ax.barh(sf.feature, sf.lift_vs_base, color=colors, height=0.6)
ax.axvline(1, color=INK2, lw=1, ls="--", label="1x = no better than chance"); ax.legend(loc="lower right")
for y, (v, a_) in enumerate(zip(sf.lift_vs_base, sf.test_AUPRC)):
    ax.text(v + 0.08, y, f"{v:.1f}x  (AUPRC {a_:.4f})", va="center", fontsize=8.5)
ax.set_xlim(0, sf.lift_vs_base.max() * 1.45); ax.grid(axis="y", visible=False)
ax.set_title(f"How much better than chance can one column rank fraud? (chance AUPRC = {base_rate:.4f})")
ax.set_xlabel("lift over chance"); plt.tight_layout(); plt.show()
""")
md("""
**What it shows.** The strongest single column (`payment_format`) is only 6.5 times better than chance, and its absolute precision stays around 1%; amount (binned within each currency) is second at about 4 times. No column gives the
answer away. Hour of day, currency, whether the transfer crosses banks or is a self-transfer are all close to chance.

**Decision.** No feature is removed, but every model is also reported without `payment_format` (R6).
""")

# ------------------------------------------------------------------ 12 cases & splits
md("""
## 12. Cases and splits: what the models actually train and get tested on
**What we check.** Raw transactions become **cases**, the unit an analyst reviews. A *positive case* is one laundering scheme (kept to the dense period).
A *negative case* is a group of ordinary ACH transactions chosen to look similar in size, number of accounts, number of banks and duration, and
to fall in the same days. There are about 100 negatives per positive, which mirrors how rare real cases are.
""")
code("""
cs = q(f"SELECT split, label, count(*) n FROM {CASES} GROUP BY 1, 2 ORDER BY 1, 2")
pv = cs.pivot(index="split", columns="label", values="n").reindex(["train", "val", "test"])
fig, ax = plt.subplots(figsize=(8, 3.9))
x = np.arange(3); w = 0.34
for off, col, lab, c in ((-w / 2, 1, "Positive (real laundering schemes)", FRAUD), (w / 2, 0, "Negative (matched normal activity)", NORMAL)):
    bars = ax.bar(x + off, pv[col], w * 0.92, color=c, label=lab)
    for r, v in zip(bars, pv[col]): ax.text(r.get_x() + r.get_width() / 2, v * 1.12, f"{v:,}", ha="center", fontsize=9)
ax.set_yscale("log"); ax.set_ylim(100, 1e6); ax.set_xticks(x); ax.set_xticklabels(["train", "validation", "test"])
ax.set_title("Cases per split"); ax.set_ylabel("cases (log scale)"); ax.legend(loc="upper right")
plt.tight_layout(); plt.show()
npos = pv[1]
print(f"Test set: {int(pv.loc['test', 1]):,} positive cases At a 1% review budget the test pool of {int(pv.loc['test'].sum()):,} cases gives {int(pv.loc['test'].sum() * 0.01)} review slots.")
""")
md("**Do positive and negative cases differ in shape?** If the matched properties still separated them, models could win by shape alone. (Test split shown; the other splits look alike.)")
code("""
cd = q(f"SELECT label, n_txn, n_accounts, n_banks, duration_h, n_clients, cross_client_share FROM {CASES} WHERE split = 'test'")
feats = [("n_txn", "transactions in the case", "matched"), ("n_accounts", "distinct accounts", "matched"), ("n_banks", "distinct banks", "matched"),
         ("duration_h", "duration (hours)", "matched"), ("n_clients", "branches touched", "NOT matched"), ("cross_client_share", "share of transfers crossing branches", "NOT matched")]
fig, axs = plt.subplots(2, 3, figsize=(13, 6.4))
for a, (col, title, how) in zip(axs.ravel(), feats):
    hi = cd[col].quantile(0.995)
    if col in ("n_txn", "n_accounts", "n_banks", "n_clients"):
        edges = np.arange(0.5, np.ceil(hi) + 1.5, 1)
    else:
        edges = np.linspace(0, 1.0 if col == "cross_client_share" else hi, 26)
    for y, c, lab in ((0, NORMAL, "Negative"), (1, FRAUD, "Positive")):
        v = cd[cd.label == y][col]
        h_, _ = np.histogram(v, bins=edges); a.stairs(h_ / len(v), edges, color=c, lw=1.8, label=lab)
    a.set_title(f"{title}  [{how}]", fontsize=10); a.set_ylabel("share of class")
axs[0, 0].legend(loc="upper right")
plt.tight_layout(); plt.show()
print("Each bar is a share of its own class; the far tail (top 0.5% of values) is cut off for readability.")
""")
md("""
**What it shows.** Only the *number of transactions* matches almost exactly. The other matched properties are matched only partly: positive cases touch more accounts and banks
than negatives (negatives are narrower), and positive durations pile up near 140 hours, where the scheme generator tops out. We tried to close these gaps (35% of negatives still missed our matching
tolerance), and the audit in section 13 measures what is left (about 19 times chance). So the negatives are **good but not perfect imitations**.

The two properties we deliberately did **not** match differ strongly: laundering schemes are spread across branches (40% touch all three), ordinary activity mostly stays in one (84%). That difference is the
cross-branch signal the project studies, so we kept it.
""")
code("""
ts = q(f\"\"\"SELECT split, count(*) AS positive_cases, round(100 * avg(truncated::INT), 1) AS pct_cut_at_late_period,
                 sum(structuring_like::INT) AS structuring_like, round(median(n_txn), 1) AS median_txns, round(median(duration_h), 1) AS median_hours
          FROM {CASES} WHERE label = 1 GROUP BY 1\"\"\").set_index("split").reindex(["train", "val", "test"])
display(ts)
ty = q(f"SELECT scenario_type, split, count(*) n FROM {CASES} WHERE label = 1 GROUP BY 1, 2").pivot(index="scenario_type", columns="split", values="n")[["train", "val", "test"]]
display(ty)
""")
code("""
display(q(f\"\"\"SELECT split_fedshield AS split, count(*) AS transactions,
             sum(is_laundering) AS laundering, sum((label_kind='scenario')::INT) AS in_schemes,
             sum((label_kind='isolated_laundering')::INT) AS isolated
          FROM {TX} GROUP BY 1 ORDER BY 1\"\"\").set_index("split").reindex(["train", "val", "test"]).astype(int))
print("Transaction-level split: a transaction follows its sender account's group when that account is in a scheme, otherwise a fixed hash of the account (60/20/20).")
""")
md("""
**How the split was designed (decision D5), and why we changed it.** Whole account-connected groups of schemes go to train, validation or test together, picked at random with a fixed seed. We first tried a *time-forward* split. It put the latest-starting schemes in test, where the late-period cutoff (section 5) had truncated them: 60% of test positives were partial
schemes against 13% in validation, so tuning on validation would not predict test. The random group split fixed that. The truncated share is now about 25% in every split (table above).
Temporal generalisation is still tested separately, through the published temporal split that we keep for the GIN baseline reproduction.
""")

# ------------------------------------------------------------------ 13 leakage
md("""
## 13. Leakage checks
**What we check.** Nothing from the test set may be learnable from the training set. The build script runs these checks automatically and **stops if any hard check fails**.
""")
code("""
ck = pd.DataFrame(MAN["checks"])
ck["result"] = np.where(ck.hard, np.where(ck.passed, "PASS (hard)", "FAIL (hard)"), "info")
display(ck[["check", "result", "detail"]])
""")
md("""
**Audits: can case *shape alone* separate positives from negatives?** We train a small model on case descriptors only (no behaviour) and measure how well it ranks the test set.
These numbers become **baselines every real model must beat.**
""")
code("""
aud = ck[ck.check.str.startswith("audit_")].copy()
aud["auprc"] = aud.detail.str.extract(r"AUPRC ([0-9.]+)").astype(float)
aud["base"] = aud.detail.str.extract(r"base rate ([0-9.]+)").astype(float)
aud["what"] = aud.check.map({"audit_matched_shape": "the 4 matched\\nproperties only", "audit_cross_branch_baseline": "cross-branch spread\\nonly", "audit_all_shape": "all shape\\ndescriptors"})
fig, ax = plt.subplots(figsize=(7.5, 3.9))
b = ax.bar(aud.what, aud.auprc, color=NORMAL, width=0.5)
ax.axhline(aud.base.iloc[0], color=INK2, lw=1, ls="--"); ax.text(-0.42, aud.base.iloc[0] + 0.012, "chance", ha="left", color=INK2, fontsize=9)
for r, v in zip(b, aud.auprc): ax.text(r.get_x() + r.get_width() / 2, v + 0.012, f"{v:.3f}  ({v/aud.base.iloc[0]:.0f}x chance)", ha="center", fontsize=9)
ax.set_ylim(0, aud.auprc.max() * 1.2); ax.set_ylabel("test AUPRC"); ax.set_title("Baselines that use case shape only (no behaviour)")
plt.tight_layout(); plt.show()
""")
md("""
**How to read this.** The first bar is the leftover difference on the four properties we matched (about 19 times chance): imperfect matching, as section 12 showed.
Even with no behavioural information, case shape alone ranks fraud about 64 times better than chance (AUPRC about 0.64). Part of that is legitimate structure (fan-out and
scatter-gather schemes really do have many receivers) and part is that our negatives are *random* normal neighbourhoods, not hard imitations. So a model only shows it learned **behaviour** if it beats these baselines.
We report them in every comparison (rule R12).
""")

# ------------------------------------------------------------------ 14 decisions
md("""
## 14. Decisions and limits
### Decisions the EDA settled (all logged in `docs/decisions.md`)
| ID | Decision | Evidence in this notebook |
|---|---|---|
| D0 | **One dataset: AMLworld HI-Medium** | Sections 1, 3: 35,230 laundering rows, 2,756 schemes; matches the published baseline's data |
| D1 | **Branches = 3 region groups** from bank names | Section 10: laundering crosses branches 3.6x more often |
| D2 | **Case = one laundering scheme**; isolated laundering rows are transaction-level only | Section 7 |
| D3 | "Structuring-like" = fan-out / fan-in / scatter-gather / gather-scatter (a proxy; real threshold structuring is absent) | Section 6 |
| D5 | **Group-level random split**, no account shared across splits | Sections 8, 12 |
| D6 | Baseline to reproduce: GIN **42.20 +/- 0.44** minority-class F1 (published, AML Medium HI) | Table 2 of Egressy et al. (AAAI 2024) |
| R1-R16 | Canonical bank ids, account keys, tie-break, no absolute-time features, per-currency amounts, with/without `payment_format`, dense-period cases, token rules, mandatory shape baselines | Sections 2, 5, 6, 11, 13 |

### Limits we state up front
- **Synthetic data.** Results show how models behave on this simulator, not on real banks.
- **Simulated branches.** Regions come from bank names; they are not observed branches.
- **No real threshold structuring** in the data; "structuring-like" is a proxy.
- **Shape-only baselines are strong** (0.64 AUPRC). Negatives are not perfectly matched: about 35% missed the matching tolerance, and positives stay wider in accounts, banks and duration.
- **Heavy account reuse:** one cluster of 449 schemes (16%) must sit entirely in train.
- **Test size:** 539 positive cases gives a recall estimate of roughly +/-4 points; differences smaller than that between models should be reported as ties.
- **The isolated laundering rows** (12,487) are outside the case benchmark and are not explained.
""")
md("""
## Reproduce everything
```bash
python scripts/fetch_data.py                      # (once published) download the frozen dataset and verify checksums
python scripts/build_data.py --dataset HI-Medium  # manifest, clean to Parquet, parse schemes
python scripts/run_eda.py --dataset HI-Medium     # all EDA sections -> results/eda/HI-Medium/
python scripts/verify_eda.py --dataset HI-Medium  # independent recomputation from the raw files (must pass)
python scripts/build_v1.py --config configs/data_hi-medium-v1.yaml   # branches, tokens, cases, splits, leakage checks, manifest
```
The whole EDA (clean, 11 EDA sections, verification, this notebook) is also an Airflow DAG: see `airflow/README.md`.
""")

nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
OUT_NB = Path(__file__).resolve().parents[1] / "notebooks" / "02_hi-medium_eda_walkthrough.ipynb"
nbf.write(nb, str(OUT_NB))
print("written", len(cells), "cells ->", OUT_NB)
