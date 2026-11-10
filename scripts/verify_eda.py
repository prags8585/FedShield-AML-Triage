"""Independent verification of the EDA.

Recomputes the key EDA numbers straight from the RAW IBM files (and the frozen dataset) with code that shares nothing
with scripts/run_eda.py except the region-mapping definition, then compares them with what the EDA saved
(results/eda/<dataset>/findings.json and the CSV tables). A mismatch means the EDA, the cleaning, or the dataset
build has a bug. Exit code 1 if any check fails.

Usage: python scripts/verify_eda.py [--dataset HI-Medium]
Writes: results/eda/<dataset>/verification.json and docs/eda_verification.md
"""
import hashlib
import json
import math
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from fedshield.data.branches import CLIENT_NAMES, client_of_region, region_of
from fedshield.utils.config import REPO_ROOT, get_paths, load_config
from fedshield.utils.io import git_commit
from fedshield.utils.logging import get_logger

log = get_logger("verify_eda")
_a = sys.argv[1:]
DS = _a[_a.index("--dataset") + 1] if "--dataset" in _a else "HI-Medium"
CFG = load_config(f"configs/data_{DS.lower()}-v1.yaml")
VERSION = CFG["version"]
P = get_paths()
EDA = P["results_dir"] / "eda" / DS
FROZEN = P["processed_dir"] / VERSION
RAW = P["raw_dir"]
FIND = json.load(open(EDA / "findings.json"))
MAN = json.load(open(P["manifest_dir"] / f"{VERSION}_manifest.json"))
SRC_MAN = json.load(open(P["manifest_dir"] / f"{DS}_manifest.json"))

con = duckdb.connect()
con.execute("PRAGMA memory_limit='10GB'")
tmp = P["interim_dir"] / DS / "duck_tmp_verify"
con.execute(f"PRAGMA temp_directory='{tmp}'")
q = lambda s: con.execute(s).df()
RESULTS = []


def check(group, name, expected, actual, tol=0.0, note=""):
    """Numbers: |a-e| <= tol * max(1,|e|). Anything else: equality."""
    if isinstance(expected, (int, float, np.integer, np.floating)) and isinstance(actual, (int, float, np.integer, np.floating)):
        ok = abs(float(actual) - float(expected)) <= tol * max(1.0, abs(float(expected)))
    else:
        ok = expected == actual
    RESULTS.append({"group": group, "check": name, "ok": bool(ok), "eda_value": str(expected)[:90], "independent_value": str(actual)[:90], "note": note})
    log.info("%s %-58s eda=%s | independent=%s", "PASS" if ok else "FAIL", f"{group}/{name}", str(expected)[:40], str(actual)[:40])


def table_diff(group, name, df_eda, df_raw, key, cols, tol=1e-9):
    """Compare two tables on a key; reports the number of mismatching cells."""
    m = df_eda.merge(df_raw, on=key, how="outer", suffixes=("_e", "_r"), indicator=True)
    bad = int((m["_merge"] != "both").sum())
    for c in cols:
        a, b = m[f"{c}_e"].astype(float), m[f"{c}_r"].astype(float)
        bad += int(((a - b).abs() > tol * np.maximum(1.0, a.abs())).sum())
    check(group, name, 0, bad, note=f"{len(m)} rows x {len(cols)} columns compared")


# ================================================================= load raw files (independent code path)
t0 = time.time()
raw_csv = RAW / f"{DS}_Trans.csv"
cols = ["ts", "from_bank", "from_acct", "to_bank", "to_acct", "amt_recv_txt", "ccy_recv", "amt_paid_txt", "ccy_paid", "fmt", "y_txt"]
colspec = ", ".join(f"'{c}': 'VARCHAR'" for c in cols)
con.execute(f"""CREATE TABLE raw AS SELECT row_number() OVER () AS rid, *, y_txt::INTEGER AS y,
    strptime(ts, '%Y/%m/%d %H:%M') AS t, TRY_CAST(amt_paid_txt AS DOUBLE) AS amt_paid, TRY_CAST(amt_recv_txt AS DOUBLE) AS amt_recv,
    coalesce(nullif(ltrim(from_bank, '0'), ''), '0') AS fb, coalesce(nullif(ltrim(to_bank, '0'), ''), '0') AS tb
    FROM read_csv('{raw_csv}', header=false, skip=1, columns={{{colspec}}}, parallel=false)""")
log.info("raw table loaded in %.0fs", time.time() - t0)
PSR, PRR = "(fb || '|' || from_acct)", "(tb || '|' || to_acct)"

# ================================================================= A. integrity numbers
I = FIND["integrity"]
r = q(f"""SELECT count(*) n, sum(y) pos, min(t) t0, max(t) t1, sum(({PSR} = {PRR})::INT) self_acct,
          sum((fb = tb)::INT) same_bank, sum((ccy_paid <> ccy_recv)::INT) cross_ccy,
          count(DISTINCT {PSR}) senders, count(DISTINCT {PRR}) receivers FROM raw""").iloc[0]
check("integrity", "rows", I["n"], int(r.n))
check("integrity", "laundering rows", I["pos"], int(r.pos))
check("integrity", "first timestamp", I["t0"][:19], str(r.t0).replace(" ", "T")[:19])
check("integrity", "last timestamp", I["t1"][:19], str(r.t1).replace(" ", "T")[:19])
check("integrity", "self-account transfers (same bank+account)", I["self_acct"], int(r.self_acct))
check("integrity", "same-bank transfers (canonical bank id)", I["same_bank"], int(r.same_bank))
check("integrity", "cross-currency transfers", I["cross_ccy"], int(r.cross_ccy))
check("integrity", "distinct sender accounts", I["senders"], int(r.senders))
check("integrity", "distinct receiver accounts", I["receivers"], int(r.receivers))
used = int(q(f"SELECT count(*) c FROM (SELECT {PSR} FROM raw UNION SELECT {PRR} FROM raw)").c[0])
check("integrity", "accounts used (bank+account pairs)", I["txn_accounts_used"], used)
check("integrity", "amounts that fail to parse", 0, int(q("SELECT count(*) c FROM raw WHERE amt_paid IS NULL OR amt_recv IS NULL").c[0]))
check("integrity", "non-positive amounts", 0, int(q("SELECT count(*) c FROM raw WHERE amt_paid <= 0 OR amt_recv <= 0").c[0]))
check("integrity", "labels outside {0,1}", 0, int(q("SELECT count(*) c FROM raw WHERE y NOT IN (0, 1) OR y IS NULL").c[0]))
check("integrity", "amounts differ although currency matches", I["amt_mismatch_same_ccy"], int(q("SELECT count(*) c FROM raw WHERE ccy_paid = ccy_recv AND amt_paid <> amt_recv").c[0]))
dup = q("""SELECT coalesce(sum(c - 1), 0) extra FROM (SELECT count(*) c FROM raw GROUP BY ts, from_bank, from_acct, to_bank, to_acct,
           amt_recv_txt, ccy_recv, amt_paid_txt, ccy_paid, fmt, y_txt HAVING count(*) > 1)""").extra[0]
check("integrity", "exact repeated rows (raw text)", I["dup_extra_rows"], int(dup), note="canonical bank ids merge '010'/'0010', so the raw-text count can be lower or equal")
ties = q("SELECT count(*) a, max(c) m FROM (SELECT count(*) c FROM raw GROUP BY t HAVING count(*) > 1)").iloc[0]
check("integrity", "minutes with several transfers", I["timestamp_ties"]["ts_with_ties"], int(ties.a))
check("integrity", "most transfers in one minute", I["timestamp_ties"]["max_per_minute"], int(ties.m))
acc_raw = RAW / f"{DS}_accounts.csv"
a = q(f"""SELECT count(*) n, count(DISTINCT "Account Number") nums, count(DISTINCT "Entity ID") ents, count(DISTINCT "Bank ID") banks
          FROM read_csv('{acc_raw}', header=true, all_varchar=true)""").iloc[0]
check("integrity", "accounts file rows", I["accounts_table"]["n_rows"], int(a.n))
check("integrity", "accounts file entities", I["accounts_table"]["entities"], int(a.ents))
check("integrity", "accounts file banks", I["accounts_table"]["banks"], int(a.banks))
check("integrity", "account numbers shared by two banks", I["dup_account_numbers"], int(a.n - a.nums))
miss = q(f"""SELECT count(*) c FROM (SELECT DISTINCT fb b, from_acct a FROM raw UNION SELECT DISTINCT tb, to_acct FROM raw) x
             LEFT JOIN (SELECT DISTINCT "Bank ID" b, "Account Number" a FROM read_csv('{acc_raw}', header=true, all_varchar=true)) y
             ON x.b = y.b AND x.a = y.a WHERE y.a IS NULL""").c[0]
check("integrity", "transaction accounts missing from accounts file", I["txn_bank_account_pairs_missing_in_accounts"], int(miss))

# ================================================================= B. tables by format / currency / day / hour
fmt = q("SELECT fmt AS payment_format, count(*) n, sum(y) pos FROM raw GROUP BY 1")
table_diff("tables", "laundering by payment format", pd.read_csv(EDA / "payment_format_rates.csv")[["payment_format", "n", "pos"]], fmt, "payment_format", ["n", "pos"])
ccy = q("SELECT ccy_paid AS payment_currency, count(*) n, sum(y) pos FROM raw GROUP BY 1")
table_diff("tables", "laundering by payment currency", pd.read_csv(EDA / "currency_rates.csv")[["payment_currency", "n", "pos"]], ccy, "payment_currency", ["n", "pos"])
day = q("SELECT date_trunc('day', t)::DATE::VARCHAR AS dt, count(*) n, sum(y) pos FROM raw GROUP BY 1")
dd = pd.read_csv(EDA / "daily_activity.csv"); dd["dt"] = dd.dt.astype(str)
table_diff("tables", "transactions and laundering per day", dd[["dt", "n", "pos"]], day, "dt", ["n", "pos"])
hr = q("SELECT hour(t) AS hr, count(*) n, sum(y) pos FROM raw GROUP BY 1")
table_diff("tables", "transactions and laundering per hour", pd.read_csv(EDA / "hourly_activity.csv")[["hr", "n", "pos"]], hr, "hr", ["n", "pos"])
cur = q("""SELECT ccy_paid AS ccy, count(*) n, min(amt_paid) mn, max(amt_paid) mx, median(amt_paid) med FROM raw GROUP BY 1""")
ce = pd.read_csv(EDA / "amount_by_currency.csv")[["ccy", "n", "mn", "mx"]]
table_diff("tables", "per-currency count, min and max amount", ce, cur[["ccy", "n", "mn", "mx"]], "ccy", ["n", "mn", "mx"], tol=1e-9)
thr = q("""SELECT y AS l, round(100.0*avg((amt_paid BETWEEN 9000 AND 9999.99)::INT), 3) pct_9k_to_10k,
           round(100.0*avg((amt_paid BETWEEN 10000 AND 10999.99)::INT), 3) pct_10k_to_11k FROM raw WHERE ccy_paid = 'US Dollar' GROUP BY 1""")
table_diff("tables", "USD share just below / above $10,000", pd.read_csv(EDA / "usd_threshold_check.csv")[["l", "pct_9k_to_10k", "pct_10k_to_11k"]], thr, "l", ["pct_9k_to_10k", "pct_10k_to_11k"])
tail = q(f"SELECT count(*) n, sum(y) pos FROM raw WHERE t >= TIMESTAMP '{CFG['tail_start']}'").iloc[0]
check("tables", "late-period transactions", FIND["tail"]["txns"], int(tail.n))
check("tables", "late-period laundering", FIND["tail"]["pos"], int(tail.pos))

# ================================================================= C. schemes (independent parser + exact text join)
sch, lines, cur_s = [], [], None
for ln in open(RAW / f"{DS}_Patterns.txt"):
    s = ln.strip()
    if not s:
        continue
    m = re.match(r"BEGIN LAUNDERING ATTEMPT - ([A-Z\-]+)", s)
    if m:
        cur_s = len(sch); sch.append(m.group(1)); continue
    if s.startswith("END LAUNDERING ATTEMPT"):
        cur_s = None; continue
    if cur_s is not None:
        f = s.split(",")
        assert len(f) == 11, f"bad pattern line: {s}"
        lines.append([cur_s, sch[cur_s]] + f)
pl = pd.DataFrame(lines, columns=["sid", "typ"] + cols)
pl["pid"] = np.arange(len(pl))
con.register("pl", pl)
st = pd.read_csv(EDA / "scenario_types.csv")
check("schemes", "number of schemes", FIND["scenarios"]["n"], len(sch))
check("schemes", "pattern lines (all types)", int(st.lines.sum()), len(pl))
by = pd.Series(sch).value_counts()
check("schemes", "schemes per type", dict(zip(st.type, st.scenarios)), {k: int(v) for k, v in by.items() if k in set(st.type)})
mt = q("""SELECT p.pid, count(DISTINCT r.rid) c FROM pl p LEFT JOIN raw r ON r.ts = p.ts AND r.from_bank = p.from_bank AND r.from_acct = p.from_acct
          AND r.to_bank = p.to_bank AND r.to_acct = p.to_acct AND r.amt_recv_txt = p.amt_recv_txt AND r.ccy_recv = p.ccy_recv
          AND r.amt_paid_txt = p.amt_paid_txt AND r.ccy_paid = p.ccy_paid AND r.fmt = p.fmt AND r.y = p.y_txt::INTEGER GROUP BY 1""")
check("schemes", "pattern lines matching exactly one raw row", len(pl), int((mt.c == 1).sum()))
con.execute("""CREATE TABLE sc_rows AS SELECT DISTINCT r.rid, p.sid FROM pl p JOIN raw r ON r.ts = p.ts AND r.from_bank = p.from_bank
    AND r.from_acct = p.from_acct AND r.to_bank = p.to_bank AND r.to_acct = p.to_acct AND r.amt_recv_txt = p.amt_recv_txt
    AND r.ccy_recv = p.ccy_recv AND r.amt_paid_txt = p.amt_paid_txt AND r.ccy_paid = p.ccy_paid AND r.fmt = p.fmt AND r.y = p.y_txt::INTEGER""")
L = FIND["labels"]
check("schemes", "laundering rows inside a scheme", L["pos_in_scen"], int(q("SELECT count(DISTINCT rid) c FROM sc_rows").c[0]))
check("schemes", "isolated laundering rows (no scheme)", L["pos_unmatched"], int(q("SELECT count(*) c FROM raw WHERE y = 1 AND rid NOT IN (SELECT rid FROM sc_rows)").c[0]))
check("schemes", "rows used by two schemes", L["multi_scen_txns"], int(q("SELECT count(*) c FROM (SELECT rid FROM sc_rows GROUP BY 1 HAVING count(DISTINCT sid) > 1)").c[0]))
check("schemes", "non-laundering rows inside a scheme", L["neg_in_scen"], int(q("SELECT count(*) c FROM sc_rows s JOIN raw r USING (rid) WHERE r.y = 0").c[0]))
ach = int(q("SELECT count(*) c FROM sc_rows s JOIN raw r USING (rid) WHERE r.fmt = 'ACH'").c[0])
pe = pd.read_csv(EDA / "unmatched_vs_matched_profile.csv").set_index("in_scen")
check("schemes", "share of scheme rows that are ACH (%)", float(pe.loc[True, "pct_ach"]), round(100 * ach / L["pos_in_scen"], 1), tol=1e-9)

# ---- scheme groups: pure-Python union-find (the EDA used scipy connected components)
rows = q(f"SELECT s.sid, {PSR} a, {PRR} b FROM sc_rows s JOIN raw r USING (rid)")
parent = {}
def find(x):
    while parent.setdefault(x, x) != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x
def union(x, y):
    parent[find(x)] = find(y)
acct_sc = {}
for sid, a_, b_ in rows.itertuples(index=False):
    for acct in (a_, b_):
        acct_sc.setdefault(acct, set()).add(sid); union(("s", sid), ("a", acct))
groups = {}
for sid in set(rows.sid):
    groups.setdefault(find(("s", sid)), []).append(sid)
SC = FIND["scenarios"]
check("schemes", "independent groups of schemes", SC["independent_groups"], len(groups))
check("schemes", "largest group (schemes)", SC["largest_group"], max(len(v) for v in groups.values()))
check("schemes", "accounts shared by 2+ schemes", SC["accounts_shared_by_multiple_scenarios"], sum(len(v) > 1 for v in acct_sc.values()))
check("schemes", "single-scheme groups", SC["single_scheme_groups"], sum(len(v) == 1 for v in groups.values()))

# ================================================================= D. branches (region groups) from raw files
bk = q(f"""SELECT DISTINCT coalesce(nullif(ltrim("Bank ID", '0'), ''), '0') AS b, "Bank Name" AS name FROM read_csv('{acc_raw}', header=true, all_varchar=true)""")
bk["grp"] = [CLIENT_NAMES[client_of_region(region_of(n))] for n in bk.name]
con.register("bk", bk[["b", "grp"]])
x = q("""SELECT count(*) n, sum(y) pos, sum((a.grp <> b.grp)::INT) cross_n, sum((a.grp <> b.grp AND y = 1)::INT) cross_pos
         FROM raw r JOIN bk a ON a.b = r.fb JOIN bk b ON b.b = r.tb""").iloc[0]
R = FIND["regions"]["group"]
check("branches", "all transactions that cross branches (%)", R["cross_txn_pct"], 100 * x.cross_n / x.n, tol=1e-9)
check("branches", "laundering transactions that cross branches (%)", R["cross_laundering_pct"], 100 * x.cross_pos / x.pos, tol=1e-9)
check("branches", "cross-branch enrichment (x)", R["enrichment"], (x.cross_pos / x.pos) / (x.cross_n / x.n), tol=1e-9)
pg = q("SELECT a.grp, count(*) n, sum(y) pos FROM raw r JOIN bk a ON a.b = r.fb GROUP BY 1")
ref = pd.read_csv(EDA / "clients_region_groups.csv")
table_diff("branches", "transactions and laundering per branch", ref[["grp", "n", "pos"]], pg, "grp", ["n", "pos"])

# ================================================================= E. graph structure (SQL, EDA used numpy)
G = FIND["graph"]
check("graph", "nodes (accounts)", G["nodes"], used)
check("graph", "edges", G["edges"], int(r.n))
check("graph", "distinct sender-receiver pairs", G["unique_directed_pairs"], int(q(f"SELECT count(*) c FROM (SELECT DISTINCT {PSR} a, {PRR} b FROM raw)").c[0]))
check("graph", "most parallel edges between one pair", G["max_parallel_edges"], int(q(f"SELECT max(c) m FROM (SELECT count(*) c FROM raw GROUP BY {PSR}, {PRR})").m[0]))
check("graph", "largest out-degree", G["out_deg_q"]["1"], float(q(f"SELECT max(c) m FROM (SELECT count(*) c FROM raw GROUP BY {PSR})").m[0]))
check("graph", "largest in-degree", G["in_deg_q"]["1"], float(q(f"SELECT max(c) m FROM (SELECT count(*) c FROM raw GROUP BY {PRR})").m[0]))
oo = int(q(f"SELECT count(*) c FROM (SELECT DISTINCT {PSR} a FROM raw) s WHERE a NOT IN (SELECT DISTINCT {PRR} FROM raw)").c[0])
io = int(q(f"SELECT count(*) c FROM (SELECT DISTINCT {PRR} a FROM raw) s WHERE a NOT IN (SELECT DISTINCT {PSR} FROM raw)").c[0])
check("graph", "accounts that only send (%)", G["pct_nodes_out_only"], 100 * oo / used, tol=1e-9)
check("graph", "accounts that only receive (%)", G["pct_nodes_in_only"], 100 * io / used, tol=1e-9)
lnodes = q(f"SELECT count(*) c FROM (SELECT {PSR} a FROM raw WHERE y = 1 UNION SELECT {PRR} FROM raw WHERE y = 1)").c[0]
check("graph", "accounts involved in laundering", G["laundering_nodes"], int(lnodes))

# ================================================================= F. shortcut score recomputed with group-level weights
sp = FIND["temporal_split"]
n_all = int(r.n); i1, i2 = int(.6 * n_all), int(.8 * n_all)
con.execute("CREATE TABLE ordr AS SELECT fmt, y, row_number() OVER (ORDER BY t, rid) rn FROM raw")
tr = q(f"SELECT fmt, count(*) n, sum(y) p FROM ordr WHERE rn <= {i1} GROUP BY 1").set_index("fmt")
te = q(f"SELECT fmt, count(*) n, sum(y) p FROM ordr WHERE rn > {i2} GROUP BY 1").set_index("fmt")
prior = tr.p.sum() / tr.n.sum()
score = ((tr.p + 20 * prior) / (tr.n + 20)).reindex(te.index).fillna(prior)
yy = np.r_[np.ones(len(te)), np.zeros(len(te))]; ww = np.r_[te.p.values, (te.n - te.p).values]; ss = np.r_[score.values, score.values]
ap = average_precision_score(yy, ss, sample_weight=ww)
eda_ap = float(pd.read_csv(EDA / "single_feature_shortcuts.csv").set_index("feature").loc["payment_format", "test_AUPRC"])
check("shortcut", "payment_format AUPRC (row-level vs group-weighted)", eda_ap, ap, tol=1e-9)
check("shortcut", "positives in the last 20% of rows", sp["test_pos"], int(te.p.sum()))

# ================================================================= G. frozen dataset vs raw, and its own consistency
F = lambda n: f"read_parquet('{FROZEN / n}')"
fz = q(f"""SELECT count(*) n,
    sum((f.timestamp <> r.t)::INT) bad_t, sum((f.amount_paid <> r.amt_paid)::INT) bad_ap, sum((f.amount_received <> r.amt_recv)::INT) bad_ar,
    sum((f.payment_format <> r.fmt)::INT) bad_fmt, sum((f.is_laundering <> r.y)::INT) bad_y,
    sum((f.sender_account <> r.from_acct OR f.receiver_account <> r.to_acct)::INT) bad_acct,
    sum((f.from_bank <> r.from_bank OR f.to_bank <> r.to_bank)::INT) bad_bank,
    sum((f.from_bank_id <> r.fb OR f.to_bank_id <> r.tb)::INT) bad_bid
    FROM {F('transactions_v1.parquet')} f JOIN raw r ON r.rid = f.txn_id""").iloc[0]
check("frozen", "frozen rows joined to raw by row number", int(r.n), int(fz.n))
for c, label in (("bad_t", "timestamp"), ("bad_ap", "amount paid"), ("bad_ar", "amount received"), ("bad_fmt", "payment format"),
                 ("bad_y", "label"), ("bad_acct", "account ids"), ("bad_bank", "raw bank codes"), ("bad_bid", "canonical bank ids")):
    check("frozen", f"frozen vs raw mismatches: {label}", 0, int(fz[c]))
tok = q(f"""SELECT count(DISTINCT (from_bank_id, sender_account)) pairs, count(DISTINCT sender_tok) toks FROM {F('transactions_v1.parquet')}""").iloc[0]
check("frozen", "account tokens: one token per sender account", int(tok.pairs), int(tok.toks))
tcols = set(q(f"DESCRIBE SELECT * FROM {F('transactions_v1.parquet')}").column_name)
ccols = list(q(f"DESCRIBE SELECT * FROM {F('cases.parquet')}").column_name)
check("frozen", "no hidden-clock or duplicate columns", [], sorted(({"rn"} & tcols) | {c for c in ccols if c.endswith("_1")}))
cs = q(f"SELECT split, sum((label=1)::INT) pos, sum((label=0)::INT) neg FROM {F('cases.parquet')} GROUP BY 1")
ss_ = pd.read_csv(EDA / "split_summary.csv").rename(columns={"pos_cases": "pos", "neg_cases": "neg"})[["split", "pos", "neg"]]
table_diff("frozen", "cases per split (build summary vs recount)", ss_, cs, "split", ["pos", "neg"])
check("frozen", "negative cases containing a laundering row", 0, int(q(f"""SELECT count(*) c FROM {F('case_transactions.parquet')} ct JOIN {F('cases.parquet')} c USING (case_id)
        JOIN {F('transactions_v1.parquet')} t USING (txn_id) WHERE c.label = 0 AND t.is_laundering = 1""").c[0]))
check("frozen", "accounts shared by positive cases of different splits", 0, int(q(f"""SELECT count(*) c FROM (SELECT aid FROM (
        SELECT c.split, t.sender_aid aid FROM {F('case_transactions.parquet')} ct JOIN {F('cases.parquet')} c USING (case_id) JOIN {F('transactions_v1.parquet')} t USING (txn_id) WHERE c.label = 1
        UNION SELECT c.split, t.receiver_aid FROM {F('case_transactions.parquet')} ct JOIN {F('cases.parquet')} c USING (case_id) JOIN {F('transactions_v1.parquet')} t USING (txn_id) WHERE c.label = 1)
        GROUP BY aid HAVING count(DISTINCT split) > 1)""").c[0]))
check("frozen", "transactions inside cases that lie in the late period", 0, int(q(f"""SELECT count(*) c FROM {F('case_transactions.parquet')} ct JOIN {F('transactions_v1.parquet')} t USING (txn_id) WHERE t.period = 'tail'""").c[0]))
cl = q(f"SELECT from_client, count(*) n, sum(is_laundering) pos FROM {F('transactions_v1.parquet')} GROUP BY 1")
cl["grp"] = cl.from_client.map(CLIENT_NAMES)
table_diff("frozen", "frozen client sizes vs raw-derived branch sizes", cl[["grp", "n", "pos"]], pg, "grp", ["n", "pos"])
for fn, meta in MAN["files"].items():
    h = hashlib.sha256()
    with open(FROZEN / fn, "rb") as f_:
        while b_ := f_.read(1 << 22):
            h.update(b_)
    check("frozen", f"checksum {fn}", meta["sha256"], h.hexdigest())
for fn in SRC_MAN["files"]:
    check("frozen", f"raw file size {fn['file']}", fn["bytes"], (RAW / fn["file"]).stat().st_size)

# ================================================================= H. numbers quoted in the write-up must match the data
doc = (REPO_ROOT / "docs" / f"eda_findings_{DS.lower()}.md").read_text()
quoted = [("transactions", f"{int(r.n):,}"), ("laundering rows", f"{int(r.pos):,}"), ("rows inside a scheme", f"{L['pos_in_scen']:,}"),
          ("isolated rows", f"{L['pos_unmatched']:,}"), ("schemes", f"{len(sch):,}"), ("scheme groups", f"{len(groups):,}"),
          ("largest group", str(max(len(v) for v in groups.values()))), ("accounts shared by 2+ schemes", f"{sum(len(v) > 1 for v in acct_sc.values()):,}"),
          ("graph nodes", f"{used:,}"), ("unique pairs", f"{G['unique_directed_pairs']:,}"), ("late-period transactions", f"{int(tail.n):,}"),
          ("cross-branch enrichment", f"{R['enrichment']:.1f}x"), ("payment_format lift", f"{eda_ap / (sp['test_pos'] / sp['test_n']):.1f}x")]
for name, text in quoted:
    check("write-up", f"docs/eda_findings_{DS.lower()}.md quotes the {name}", True, text in doc, note=f"looked for '{text}'")

# ================================================================= report
n_ok = sum(x["ok"] for x in RESULTS)
report = {"dataset": DS, "version": VERSION, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
          "git_commit": git_commit(), "checks": len(RESULTS), "passed": n_ok, "failed": len(RESULTS) - n_ok, "results": RESULTS}
json.dump(report, open(EDA / "verification.json", "w"), indent=2)
md = [f"# EDA verification ({DS}, {VERSION})", "",
      f"Generated by `scripts/verify_eda.py` on {report['created_utc']} (git `{report['git_commit']}`).",
      "Every number below is recomputed **independently from the raw IBM files** (different code path, SQL on the raw CSV, a separate",
      "pattern-file parser, a pure-Python union-find, a group-weighted AUPRC) and compared with what the EDA scripts saved.", "",
      f"**{n_ok} of {len(RESULTS)} checks pass.**", "", "| Group | Check | EDA value | Independent value | Result |", "|---|---|---|---|---|"]
for x in RESULTS:
    md.append(f"| {x['group']} | {x['check']} | {x['eda_value']} | {x['independent_value']} | {'PASS' if x['ok'] else '**FAIL**'} |")
(REPO_ROOT / "docs" / "eda_verification.md").write_text("\n".join(md) + "\n")
log.info("verification: %d / %d checks pass (%.0fs)", n_ok, len(RESULTS), time.time() - t0)
sys.exit(0 if n_ok == len(RESULTS) else 1)
