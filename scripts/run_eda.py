"""EDA + project-readiness checks on a cleaned AMLworld dataset.

Writes tables/figures to results/eda/<dataset>/ and per-section findings to results/eda/<dataset>/sections/.
Sections are independent processes (safe to run in parallel, e.g. from Airflow); `findings.json` is the merge of
all section files and is rebuilt under a file lock after every run.

Usage:
    python scripts/run_eda.py [--dataset HI-Medium] [section ...]     # no sections = all
    python scripts/run_eda.py [--dataset HI-Medium] --merge-only      # only rebuild findings.json
Sections: integrity quality labels leakage entities branches regions graph amounts temporal scenarios

Account identity everywhere is the (bank_id, account) PAIR, never the account number alone
(24 account numbers exist under two banks).
"""
import fcntl
import json
import sys
import zlib
from datetime import datetime, timezone

import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import average_precision_score

from fedshield.data.branches import CLIENT_NAMES, client_of_region, region_of
from fedshield.utils.config import get_paths, load_config
from fedshield.utils.io import git_commit
from fedshield.utils.logging import get_logger

log = get_logger("eda")
_args = sys.argv[1:]
DS = "HI-Medium"
if "--dataset" in _args:
    i = _args.index("--dataset")
    DS = _args[i + 1]
    del _args[i:i + 2]
MERGE_ONLY = "--merge-only" in _args
_args = [a for a in _args if a != "--merge-only"]

CFG = load_config(f"configs/data_{DS.lower()}-v1.yaml")
TAIL = CFG["tail_start"]
P = get_paths()
INT = P["interim_dir"] / DS
OUT = P["results_dir"] / "eda" / DS
SEC = OUT / "sections"
SEC.mkdir(parents=True, exist_ok=True)

T = f"read_parquet('{INT/'transactions_cleaned.parquet'}')"
A = f"read_parquet('{INT/'accounts.parquet'}')"
S = f"read_parquet('{INT/'scenarios.parquet'}')"
L = f"read_parquet('{INT/'scenario_txn_links.parquet'}')"
PS = "(from_bank_id || '|' || sender_account)"        # sender account pair
PR = "(to_bank_id || '|' || receiver_account)"        # receiver account pair
BLUE, ORANGE = "#2a78d6", "#eb6834"                    # validated palette: blue = normal, orange = laundering

con = duckdb.connect()
con.execute("PRAGMA memory_limit='10GB'")
con.execute(f"PRAGMA temp_directory='{INT / 'duck_tmp_eda'}'")
FIND = {}


def q(sql):
    return con.execute(sql).df()


def save(df, name):
    df.to_csv(OUT / f"{name}.csv", index=False)
    return df


def show(title, df, n=30):
    print(f"\n=== {title} ===")
    print(df.head(n).to_string(index=False))


def jsonable(v):
    if hasattr(v, "isoformat"):
        return v.isoformat()
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    return v


def row_split_bounds():
    """Timestamps at the 60% and 80% row marks (diagnostic row-based temporal split, NOT the paper's day-based split)."""
    n = int(q(f"SELECT count(*) c FROM {T}").c[0])
    i1, i2 = int(.6 * n), int(.8 * n)
    b = q(f"""SELECT timestamp FROM (SELECT timestamp, row_number() OVER (ORDER BY timestamp, txn_id) rn FROM {T})
              WHERE rn IN ({i1 + 1}, {i2 + 1}) ORDER BY rn""").timestamp
    return n, i1, i2, b.iloc[0], b.iloc[1]


# ---------------------------------------------------------------- integrity
def integrity():
    r = q(f"""SELECT count(*) n, sum(is_laundering) pos, min(timestamp) t0, max(timestamp) t1,
        count(DISTINCT {PS}) senders, count(DISTINCT {PR}) receivers,
        sum(({PS} = {PR})::INT) self_acct,
        sum((from_bank_id=to_bank_id)::INT) same_bank,
        sum((payment_currency<>receiving_currency)::INT) cross_ccy,
        sum((amount_paid<>amount_received AND payment_currency=receiving_currency)::INT) amt_mismatch_same_ccy,
        sum((amount_paid<=0 OR amount_received<=0)::INT) nonpos_amt
        FROM {T}""").iloc[0].to_dict()
    r["pos_rate_pct"] = 100 * r["pos"] / r["n"]
    dup = q(f"""SELECT coalesce(sum(c-1),0) extra, count(*) ngroups FROM (SELECT count(*) c FROM {T}
        GROUP BY timestamp, from_bank_id, sender_account, to_bank_id, receiver_account, amount_received,
                 receiving_currency, amount_paid, payment_currency, payment_format, is_laundering HAVING count(*)>1)""").iloc[0].to_dict()
    ties = q(f"""SELECT count(*) ts_with_ties, coalesce(max(c),0) max_per_minute FROM
        (SELECT timestamp, count(*) c FROM {T} GROUP BY timestamp HAVING count(*)>1)""").iloc[0].to_dict()
    fmt = q(f"""SELECT payment_format, count(*) n, sum(is_laundering) pos,
        round(100.0*sum(is_laundering)/count(*),4) pos_pct FROM {T} GROUP BY 1 ORDER BY n DESC""")
    ccy = q(f"""SELECT payment_currency, count(*) n, sum(is_laundering) pos,
        round(100.0*sum(is_laundering)/count(*),4) pos_pct FROM {T} GROUP BY 1 ORDER BY n DESC""")
    acc = q(f"""SELECT count(*) n_rows, count(DISTINCT account_number) uniq_acct_numbers,
        count(DISTINCT (bank_id, account_number)) uniq_bank_acct, count(DISTINCT entity_id) entities,
        count(DISTINCT bank_id) banks FROM {A}""").iloc[0].to_dict()
    dupacc = q(f"""SELECT account_number, count(*) n, string_agg(DISTINCT bank_id, ',') banks,
        string_agg(DISTINCT entity_id, ',') entities FROM {A} GROUP BY 1 HAVING count(*)>1""")
    used = q(f"SELECT count(*) c FROM (SELECT {PS} p FROM {T} UNION SELECT {PR} FROM {T})").c[0]
    miss = q(f"""SELECT count(*) c FROM (SELECT DISTINCT from_bank_id b, sender_account a FROM {T}
        UNION SELECT DISTINCT to_bank_id, receiver_account FROM {T}) x
        LEFT JOIN {A} ac ON ac.bank_id=x.b AND ac.account_number=x.a WHERE ac.account_number IS NULL""").c[0]
    FIND["integrity"] = {**{k: jsonable(v) for k, v in r.items()},
                         "dup_extra_rows": int(dup["extra"]), "dup_groups": int(dup["ngroups"]),
                         "timestamp_ties": {k: int(v) for k, v in ties.items()},
                         "accounts_table": {k: int(v) for k, v in acc.items()},
                         "dup_account_numbers": len(dupacc), "txn_accounts_used": int(used),
                         "txn_bank_account_pairs_missing_in_accounts": int(miss)}
    print(pd.Series(r).to_string())
    show("payment_format", fmt); show("payment_currency", ccy); show("duplicate account numbers", dupacc)
    print("dup rows", dup, "| ties", ties, "| accounts", acc, "| used pairs", used, "| missing pairs", miss)
    save(fmt, "payment_format_rates"); save(ccy, "currency_rates"); save(dupacc, "duplicate_account_numbers")


# ---------------------------------------------------------------- column quality
def quality():
    tq = q(f"SUMMARIZE SELECT * EXCLUDE (txn_id) FROM {T}")
    aq = q(f"SUMMARIZE SELECT * FROM {A}")
    keep = ["column_name", "column_type", "min", "max", "approx_unique", "avg", "q50", "count", "null_percentage"]
    save(tq[keep], "column_quality_transactions"); save(aq[keep], "column_quality_accounts")
    show("column quality: transactions", tq[keep]); show("column quality: accounts", aq[keep])
    FIND["quality"] = {"transaction_columns": int(len(tq)), "max_null_pct_transactions": float(tq.null_percentage.astype(float).max()),
                       "account_columns": int(len(aq)), "max_null_pct_accounts": float(aq.null_percentage.astype(float).max())}


# ---------------------------------------------------------------- labels vs scenarios
def labels():
    con.execute(f"""CREATE OR REPLACE TEMP TABLE txn_scen AS
        SELECT txn_id, min(scenario_id) scenario_id, count(DISTINCT scenario_id) n_scen FROM {L} GROUP BY txn_id""")
    r = q(f"""SELECT sum(is_laundering) pos,
        sum((is_laundering=1 AND ts.txn_id IS NOT NULL)::INT) pos_in_scen,
        sum((is_laundering=1 AND ts.txn_id IS NULL)::INT) pos_unmatched,
        sum((is_laundering=0 AND ts.txn_id IS NOT NULL)::INT) neg_in_scen,
        sum((ts.n_scen>1)::INT) multi_scen_txns
        FROM {T} t LEFT JOIN txn_scen ts USING (txn_id)""").iloc[0].to_dict()
    print("\n=== label vs scenario ===", r)
    con.execute(f"""CREATE OR REPLACE TEMP TABLE pos AS
        SELECT t.*, {PS} AS ps, {PR} AS pr, ts.scenario_id, (ts.txn_id IS NOT NULL) in_scen
        FROM {T} t LEFT JOIN txn_scen ts USING (txn_id) WHERE is_laundering=1""")
    prof = q("""SELECT in_scen, count(*) n, round(avg(amount_paid),0) mean_amt, round(median(amount_paid),0) med_amt,
        round(100.0*avg((payment_format='ACH')::INT),1) pct_ach, round(100.0*avg((from_bank_id<>to_bank_id)::INT),1) pct_cross_bank,
        round(100.0*avg((ps = pr)::INT),1) pct_self, min(timestamp) t0, max(timestamp) t1 FROM pos GROUP BY 1""")
    show("matched vs unmatched laundering rows", prof)
    fmt = q("SELECT in_scen, payment_format, count(*) n FROM pos GROUP BY 1,2 ORDER BY 1,3 DESC")
    show("format of laundering rows by in_scenario", fmt)
    con.execute("""CREATE OR REPLACE TEMP TABLE scen_acct AS
        SELECT DISTINCT a FROM (SELECT ps a FROM pos WHERE in_scen UNION ALL SELECT pr FROM pos WHERE in_scen)""")
    touch = q("""SELECT count(*) unmatched, sum((ps IN (SELECT a FROM scen_acct) OR pr IN (SELECT a FROM scen_acct))::INT) touch_scenario_acct
                 FROM pos WHERE NOT in_scen""")
    print("unmatched rows touching a scenario account:", touch.to_dict("records"))
    ug = q("SELECT ps, pr, txn_id, timestamp FROM pos WHERE NOT in_scen")
    ids = pd.factorize(pd.concat([ug.ps, ug.pr]))[0]
    n = len(ug); s, d = ids[:n], ids[n:]; m = ids.max() + 1
    key = np.unique(s.astype(np.int64) * m + d)
    nc, lab = connected_components(coo_matrix((np.ones(len(key), bool), (key // m, key % m)), shape=(m, m)), directed=False)
    comp = pd.Series(lab[s]).value_counts()
    print(f"unmatched laundering rows form {len(comp)} connected groups; size quantiles:", comp.quantile([.5, .9, 1]).to_dict())
    types = q(f"SELECT type, count(*) scenarios, sum(n_lines) lines, round(avg(n_lines),1) avg_lines, max(n_lines) max_lines FROM {S} GROUP BY 1 ORDER BY 2 DESC")
    show("scenario types", types)
    FIND["labels"] = {**{k: int(v) for k, v in r.items()}, "touch": touch.iloc[0].astype(int).to_dict(),
                      "unmatched_groups": int(len(comp)), "unmatched_group_size_max": int(comp.max()),
                      "unmatched_group_size_median": float(comp.median())}
    save(prof, "unmatched_vs_matched_profile"); save(types, "scenario_types")
    ug.assign(group=lab[s]).to_parquet(OUT / "unmatched_laundering_groups.parquet")


# ---------------------------------------------------------------- leakage / shortcut features
def leakage():
    # Features are encoded and scored inside DuckDB (no 30M-row pandas frames). Amount is binned WITHIN each currency.
    n, i1, i2, t1, t2 = row_split_bounds()
    con.execute(f"""CREATE OR REPLACE TEMP TABLE tt AS
        SELECT txn_id, timestamp, is_laundering AS y, row_number() OVER (ORDER BY timestamp, txn_id) AS rn,
               payment_format AS f_payment_format, payment_currency AS f_payment_currency,
               receiving_currency AS f_receiving_currency, (from_bank_id<>to_bank_id)::VARCHAR AS f_cross_bank,
               ({PS} = {PR})::VARCHAR AS f_self_acct,
               (payment_currency<>receiving_currency)::VARCHAR AS f_cross_ccy, hour(timestamp)::VARCHAR AS f_hr,
               (payment_currency || '#' || ntile(20) OVER (PARTITION BY payment_currency ORDER BY amount_paid)) AS f_amt_bin,
               from_bank_id AS f_from_bank_id, to_bank_id AS f_to_bank_id
        FROM {T}""")
    prior = q(f"SELECT avg(y) p FROM tt WHERE rn <= {i1}").p[0]
    rows = []
    for feat in ["payment_format", "payment_currency", "receiving_currency", "cross_bank", "self_acct", "cross_ccy", "hr", "amt_bin", "from_bank_id", "to_bank_id"]:
        d = q(f"""WITH enc AS (SELECT f_{feat} AS k, (sum(y)+20*{prior})/(count(*)+20) AS score FROM tt WHERE rn <= {i1} GROUP BY 1)
                  SELECT t.y, coalesce(e.score, {prior}) AS score FROM tt t LEFT JOIN enc e ON e.k = t.f_{feat} WHERE t.rn > {i2}""")
        ap_ = average_precision_score(d.y, d.score); base = d.y.mean()
        nl = q(f"SELECT count(DISTINCT f_{feat}) c FROM tt").c[0]
        rows.append({"feature": feat, "test_AUPRC": ap_, "lift_vs_base": ap_ / base, "n_levels": int(nl)})
    res = pd.DataFrame(rows).sort_values("test_AUPRC", ascending=False)
    print(f"\n=== single-feature shortcut test (target encoding on first 60% of rows by time; AUPRC on last 20%; base rate={base:.5f}) ===")
    print(res.to_string(index=False))
    save(res, "single_feature_shortcuts")
    FIND["leakage"] = {"base_rate_test": float(base), "top": res.head(4).to_dict("records")}
    sp = {"train_pos": int(q(f"SELECT sum(y) c FROM tt WHERE rn<={i1}").c[0]), "val_pos": int(q(f"SELECT sum(y) c FROM tt WHERE rn>{i1} AND rn<={i2}").c[0]),
          "test_pos": int(q(f"SELECT sum(y) c FROM tt WHERE rn>{i2}").c[0]), "train_n": i1, "val_n": i2 - i1, "test_n": n - i2,
          "t_split_1": str(t1), "t_split_2": str(t2)}
    print("row-based temporal 60/20/20 diagnostic split:", sp)
    FIND["temporal_split"] = sp
    con.execute("DROP TABLE tt")


# ---------------------------------------------------------------- entities / accounts
def entities():
    AP = "(ac.bank_id || '|' || ac.account_number)"      # accounts-table pair
    r = q(f"SELECT count(*) accounts, count(DISTINCT entity_id) entities FROM {A}").iloc[0].to_dict()
    per_ent = q(f"SELECT n_acc, count(*) entities FROM (SELECT entity_id, count(*) n_acc FROM {A} GROUP BY 1) GROUP BY 1 ORDER BY 1")
    show("accounts per entity", per_ent, 12)
    q1 = q(f"""WITH la AS (SELECT {PS} a FROM {T} WHERE is_laundering=1 UNION SELECT {PR} FROM {T} WHERE is_laundering=1),
        tot AS (SELECT a, count(*) n FROM (SELECT {PS} a FROM {T} UNION ALL SELECT {PR} FROM {T}) GROUP BY a),
        lt AS (SELECT a, count(*) n FROM (SELECT {PS} a FROM {T} WHERE is_laundering=1 UNION ALL SELECT {PR} FROM {T} WHERE is_laundering=1) GROUP BY a)
        SELECT count(*) laundering_accounts,
          round(100.0*avg((tot.n>lt.n)::INT),1) pct_also_have_normal_txns,
          round(avg(lt.n*1.0/tot.n),3) avg_share_of_txns_that_are_laundering,
          round(100.0*avg((lt.n*1.0/tot.n=1)::INT),1) pct_exclusively_laundering
        FROM la JOIN tot ON tot.a=la.a JOIN lt ON lt.a=la.a""").iloc[0].to_dict()
    print("laundering accounts:", q1)
    con.execute(f"""CREATE OR REPLACE TEMP TABLE la AS SELECT {PS} a FROM {T} WHERE is_laundering=1 UNION SELECT {PR} FROM {T} WHERE is_laundering=1""")
    ent = q(f"""SELECT count(DISTINCT ac.entity_id) entities_with_laundering_acct,
          count(DISTINCT CASE WHEN ac.entity_id IN (SELECT entity_id FROM {A} GROUP BY 1 HAVING count(*)>1) THEN ac.entity_id END) multi_acct_entities_involved
        FROM {A} ac JOIN la ON la.a = {AP}""").iloc[0].to_dict()
    print("entity view:", ent)
    mix = q(f"""SELECT count(*) c FROM (SELECT ac.entity_id FROM {A} ac LEFT JOIN la ON la.a = {AP}
          GROUP BY 1 HAVING max((la.a IS NOT NULL)::INT)=1 AND max((la.a IS NULL)::INT)=1)""").c[0]
    print("entities with both laundering-involved and clean accounts:", mix)
    FIND["entities"] = {**{k: int(v) for k, v in r.items()}, "laundering_accts": {k: float(v) for k, v in q1.items()},
                        "entity": {k: int(v) for k, v in ent.items()}, "entities_mixed": int(mix)}
    save(per_ent, "accounts_per_entity")


# ---------------------------------------------------------------- banks / random-grouping comparison
def branches():
    bank = q(f"""SELECT b, sum(n_out) n_out, sum(n_in) n_in, sum(pos) pos FROM (
        SELECT from_bank_id b, count(*) n_out, 0 n_in, sum(is_laundering) pos FROM {T} GROUP BY 1
        UNION ALL SELECT to_bank_id, 0, count(*), 0 FROM {T} GROUP BY 1) GROUP BY 1 ORDER BY n_out DESC, b""")
    nb = len(bank); tot = bank.n_out.sum()
    cum = bank.n_out.cumsum() / tot
    stats = {"banks": nb, "banks_with_out_txns": int((bank.n_out > 0).sum()),
             "top1_bank_share": float(bank.n_out.iloc[0] / tot), "top10_share": float(cum.iloc[9]),
             "top100_share": float(cum.iloc[99]), "banks_for_50pct": int((cum < .5).sum() + 1),
             "median_bank_out_txns": float(bank[bank.n_out > 0].n_out.median()),
             "banks_with_pos": int((bank.pos > 0).sum())}
    print("\n=== bank concentration ===", stats)
    save(bank.head(200), "bank_top200")
    sc = q(f"""SELECT s.scenario_id, s.type, count(DISTINCT b) n_banks, round(avg((t.from_bank_id<>t.to_bank_id)::INT),3) cross_bank_share
        FROM {L} l JOIN {T} t USING (txn_id) JOIN {S} s USING (scenario_id),
        LATERAL (SELECT unnest([t.from_bank_id, t.to_bank_id]) b) u GROUP BY 1,2""")
    print("scenario bank spread: banks per scenario quantiles", sc.n_banks.quantile([.1, .5, .9]).to_dict(),
          "| cross-bank txn share (mean over scenarios):", round(sc.cross_bank_share.mean(), 3))
    res = []
    bank_sorted = bank[bank.n_out > 0].sort_values(["n_out", "b"], ascending=[False, True]).reset_index(drop=True)
    only_in = bank[bank.n_out == 0].b.tolist()          # receive-only banks: deterministic checksum assignment
    for N in (3, 5):
        loads = np.zeros(N); assign = {}
        for b, w in zip(bank_sorted.b, bank_sorted.n_out):
            k = int(loads.argmin()); assign[b] = k; loads[k] += w
        for b in only_in:
            assign[b] = zlib.crc32(b.encode()) % N
        amap = pd.DataFrame({"bank": list(assign), "client": list(assign.values())})
        con.register("amap", amap)
        r = q(f"""SELECT count(*) n, sum(is_laundering) pos, sum((fa.client<>ta.client)::INT) cross_n,
            sum((fa.client<>ta.client AND is_laundering=1)::INT) cross_pos
            FROM {T} t JOIN amap fa ON fa.bank=t.from_bank_id JOIN amap ta ON ta.bank=t.to_bank_id""").iloc[0]
        per = q(f"""SELECT fa.client, count(*) n, sum(is_laundering) pos, round(100.0*sum(is_laundering)/count(*),4) pos_pct
            FROM {T} t JOIN amap fa ON fa.bank=t.from_bank_id GROUP BY 1 ORDER BY 1""")
        span = q(f"""SELECT s.scenario_id, s.type, count(DISTINCT c.client) n_clients FROM {L} l JOIN {T} t USING (txn_id)
            JOIN {S} s USING (scenario_id), LATERAL (SELECT unnest([t.from_bank_id, t.to_bank_id]) b) u
            JOIN amap c ON c.bank=u.b GROUP BY 1,2""")
        res.append({"N": N, "cross_client_txn_pct": float(100 * r.cross_n / r.n),
                    "cross_client_laundering_pct": float(100 * r.cross_pos / r.pos),
                    "scenarios_single_client": int((span.n_clients == 1).sum()),
                    "scenarios_multi_client": int((span.n_clients > 1).sum()),
                    "scenario_median_clients": float(span.n_clients.median())})
        print(f"\n--- random size-balanced grouping, N={N} ---"); show("per-client", per); print(res[-1])
        save(per, f"clients_N{N}")
        save(span.groupby(["type", "n_clients"]).size().reset_index(name="scenarios"), f"scenario_clients_N{N}")
    FIND["branches"] = {"bank_stats": stats, "scenario_banks_median": float(sc.n_banks.median()),
                        "scenario_cross_bank_share_mean": float(sc.cross_bank_share.mean()), "d1_sim": res}


# ---------------------------------------------------------------- region groups (the chosen branches, D1)
def regions():
    """Uses the SAME mapping code as the dataset build (fedshield.data.branches): one source of truth."""
    b = q(f"SELECT DISTINCT bank_id, bank_name FROM {A}")
    b["region"] = b.bank_name.map(region_of)
    b["group"] = b.region.map(lambda r: CLIENT_NAMES[client_of_region(r)])
    con.register("reg", b)
    out = {}
    for col in ("region", "group"):
        x = q(f"""SELECT count(*) n, sum(is_laundering) pos, sum((a.{col}<>b.{col})::INT) cross_n,
            sum((a.{col}<>b.{col} AND is_laundering=1)::INT) cross_pos
            FROM {T} t JOIN reg a ON a.bank_id=t.from_bank_id JOIN reg b ON b.bank_id=t.to_bank_id""").iloc[0]
        out[col] = {"cross_txn_pct": float(100 * x.cross_n / x.n), "cross_laundering_pct": float(100 * x.cross_pos / x.pos),
                    "enrichment": float((x.cross_pos / x.pos) / (x.cross_n / x.n))}
    per = q(f"""SELECT a."group" grp, count(*) n, sum(is_laundering) pos, round(100.0*sum(is_laundering)/count(*),4) pos_pct
        FROM {T} t JOIN reg a ON a.bank_id=t.from_bank_id GROUP BY 1 ORDER BY 2 DESC""")
    sp = q(f"""SELECT s.scenario_id, count(DISTINCT c.grp) n_groups FROM {L} l JOIN {T} t USING (txn_id) JOIN {S} s USING (scenario_id),
        LATERAL (SELECT unnest([t.from_bank_id, t.to_bank_id]) b) u JOIN (SELECT bank_id, "group" grp FROM reg) c ON c.bank_id=u.b GROUP BY 1""")
    out["scenarios_single_group"] = int((sp.n_groups == 1).sum()); out["scenarios_multi_group"] = int((sp.n_groups > 1).sum())
    out["banks_per_group"] = b.groupby("group").size().to_dict()
    print("\n=== region-group clients (country in the bank name) ==="); print(json.dumps(out, indent=1)); show("per group", per)
    save(per, "clients_region_groups")
    FIND["regions"] = out


# ---------------------------------------------------------------- graph structure
def graph():
    con.execute(f"""CREATE OR REPLACE TEMP TABLE nodes AS SELECT a, (row_number() OVER (ORDER BY a))::INTEGER - 1 AS id FROM
        (SELECT {PS} AS a FROM {T} UNION SELECT {PR} FROM {T})""")
    e = con.execute(f"""SELECT ns.id AS s, nr.id AS d, t.is_laundering AS l FROM {T} t
        JOIN nodes ns ON ns.a = {PS.replace('from_bank_id', 't.from_bank_id').replace('sender_account', 't.sender_account')}
        JOIN nodes nr ON nr.a = {PR.replace('to_bank_id', 't.to_bank_id').replace('receiver_account', 't.receiver_account')}""").fetchnumpy()
    s, d, lab_e = e["s"].astype(np.int64), e["d"].astype(np.int64), e["l"]
    n = len(s); m = int(max(s.max(), d.max())) + 1
    out_deg = np.bincount(s, minlength=m); in_deg = np.bincount(d, minlength=m)
    key = s * m + d
    ukey, cnt = np.unique(key, return_counts=True)
    n_pairs, pair_max = len(ukey), int(cnt.max())
    # components from DISTINCT pairs (boolean matrix: no count overflow however many parallel edges there are)
    nc, lab = connected_components(coo_matrix((np.ones(n_pairs, bool), (ukey // m, ukey % m)), shape=(m, m)), directed=False)
    cs = np.bincount(lab)
    laundering_nodes = np.unique(np.concatenate([s[lab_e == 1], d[lab_e == 1]]))
    mask = np.ones(m, bool); mask[laundering_nodes] = False
    G = {"nodes": int(m), "edges": int(n), "unique_directed_pairs": int(n_pairs),
         "multi_edge_share_pct": float(100 * (1 - n_pairs / n)), "max_parallel_edges": pair_max,
         "weak_components": int(nc), "giant_component_nodes": int(cs.max()), "giant_share_pct": float(100 * cs.max() / m),
         "out_deg_q": {str(k): float(np.quantile(out_deg, k)) for k in (.5, .9, .99, .999, 1)},
         "in_deg_q": {str(k): float(np.quantile(in_deg, k)) for k in (.5, .9, .99, .999, 1)},
         "pct_nodes_out_only": float(100 * np.mean((out_deg > 0) & (in_deg == 0))),
         "pct_nodes_in_only": float(100 * np.mean((in_deg > 0) & (out_deg == 0))),
         "laundering_nodes": int(len(laundering_nodes)),
         "laundering_node_median_out_deg": float(np.median(out_deg[laundering_nodes])),
         "normal_node_median_out_deg": float(np.median(out_deg[mask])),
         "laundering_node_mean_out_deg": float(out_deg[laundering_nodes].mean()),
         "normal_node_mean_out_deg": float(out_deg[mask].mean())}
    print("\n=== graph ===", json.dumps(G, indent=1))
    FIND["graph"] = G
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for a_, deg, name in ((ax[0], out_deg, "out-degree"), (ax[1], in_deg, "in-degree")):
        v = np.bincount(deg[deg > 0]); k = np.nonzero(v)[0]
        a_.loglog(k, v[k], ".", ms=4, color=BLUE); a_.set(title=f"Account {name} distribution", xlabel=name, ylabel="accounts")
    fig.savefig(OUT / "degree_distribution.png", dpi=130); plt.close(fig)
    con.execute("DROP TABLE nodes")


# ---------------------------------------------------------------- amounts
def amounts():
    ccy = q(f"""SELECT payment_currency ccy, count(*) n, min(amount_paid) mn, round(median(amount_paid),2) med,
        round(quantile_cont(amount_paid,.99),0) p99, max(amount_paid) mx
        FROM {T} GROUP BY 1 ORDER BY n DESC""")
    show("amount by payment currency", ccy)
    save(ccy, "amount_by_currency")
    lab = q(f"""SELECT payment_currency ccy, is_laundering l, count(*) n, round(median(amount_paid),0) med,
        round(quantile_cont(amount_paid,.95),0) p95 FROM {T} GROUP BY 1,2 ORDER BY 1,2""")
    save(lab, "amount_by_currency_label")
    thr = q(f"""SELECT is_laundering l, count(*) n,
        round(100.0*avg((amount_paid BETWEEN 9000 AND 9999.99)::INT),3) pct_9k_to_10k,
        round(100.0*avg((amount_paid BETWEEN 8000 AND 9999.99)::INT),3) pct_8k_to_10k,
        round(100.0*avg((amount_paid BETWEEN 10000 AND 10999.99)::INT),3) pct_10k_to_11k
        FROM {T} WHERE payment_currency='US Dollar' GROUP BY 1""")
    show("USD amounts near the $10,000 reporting threshold", thr)
    save(thr, "usd_threshold_check")
    FIND["amounts"] = {"usd_threshold": thr.to_dict("records")}
    usd = q(f"SELECT amount_paid a, is_laundering l FROM {T} WHERE payment_currency='US Dollar' AND amount_paid>0")
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    bins = np.linspace(-2, 11, 53)
    for l, c in ((0, BLUE), (1, ORANGE)):
        v = np.log10(usd.a[usd.l == l])
        ax.hist(v, bins=bins, weights=np.ones(len(v)) / len(v), histtype="step", lw=1.8, color=c, label=["normal", "laundering"][l])
    ax.set(title="USD payment amount (log10), each class normalized", xlabel="log10(amount)", ylabel="share"); ax.legend()
    fig.savefig(OUT / "usd_amount_hist.png", dpi=130); plt.close(fig)


# ---------------------------------------------------------------- temporal
def temporal():
    d = q(f"""SELECT date_trunc('day', timestamp)::DATE AS dt, count(*) n, sum(is_laundering) pos,
        round(100.0*sum(is_laundering)/count(*),4) pos_pct FROM {T} GROUP BY 1 ORDER BY 1""")
    show("daily", d, 30); save(d, "daily_activity")
    h = q(f"""SELECT hour(timestamp) hr, count(*) n, sum(is_laundering) pos, round(100.0*sum(is_laundering)/count(*),4) pos_pct FROM {T} GROUP BY 1 ORDER BY 1""")
    save(h, "hourly_activity")
    print("laundering % by hour range:", h.pos_pct.min(), "to", h.pos_pct.max())
    tail = q(f"SELECT count(*) n, sum(is_laundering) pos FROM {T} WHERE timestamp >= TIMESTAMP '{TAIL}'").iloc[0]
    tail_scen = q(f"SELECT count(DISTINCT scenario_id) c FROM {L} l JOIN {T} t USING (txn_id) WHERE t.timestamp >= TIMESTAMP '{TAIL}'").c[0]
    tot_pos = int(d.pos.sum())
    print(f"TAIL (from {TAIL[:10]}): {int(tail.n)} txns, {int(tail.pos)} laundering ({100*tail.pos/tail.n:.1f}%), "
          f"{100*tail.pos/tot_pos:.1f}% of all positives; scenarios touching tail: {int(tail_scen)}")
    FIND["tail"] = {"txns": int(tail.n), "pos": int(tail.pos), "pos_pct_in_tail": float(100 * tail.pos / tail.n),
                    "share_of_all_positives_pct": float(100 * tail.pos / tot_pos), "scenarios_touching_tail": int(tail_scen)}
    FIND["temporal"] = {"daily_pos_pct_min": float(d.pos_pct.min()), "daily_pos_pct_max": float(d.pos_pct.max()), "days": int(len(d)),
                        "hourly_pos_pct_min": float(h.pos_pct.min()), "hourly_pos_pct_max": float(h.pos_pct.max())}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    ax[0].bar(d.dt.astype(str), d.n, color=BLUE); ax[0].set(title="Transactions per day"); ax[0].tick_params(axis="x", rotation=70)
    ax[1].bar(d.dt.astype(str), d.pos, color=ORANGE); ax[1].set(title="Laundering transactions per day"); ax[1].tick_params(axis="x", rotation=70)
    fig.savefig(OUT / "daily_activity.png", dpi=130); plt.close(fig)


# ---------------------------------------------------------------- scenarios
def scenarios():
    sc = q(f"""SELECT s.scenario_id, s.type, count(*) n_txn, min(t.timestamp) t0, max(t.timestamp) t1,
        round(epoch(max(t.timestamp)-min(t.timestamp))/3600.0,1) AS dur_h, round(sum(t.amount_paid),0) total_amt
        FROM {L} l JOIN {T} t USING (txn_id) JOIN {S} s USING (scenario_id) GROUP BY 1,2 ORDER BY 1""")
    prof = sc.groupby("type").agg(scenarios=("scenario_id", "count"), txn_median=("n_txn", "median"), txn_max=("n_txn", "max"),
                                  hours_median=("dur_h", "median"), hours_max=("dur_h", "max")).reset_index()
    show("scenario profile by type", prof); save(prof, "scenario_profile"); save(sc, "scenarios_detail")
    print("scenario size quantiles:", sc.n_txn.quantile([.1, .5, .9, 1]).to_dict())
    ac = q(f"""SELECT DISTINCT l.scenario_id, a FROM {L} l JOIN {T} t USING (txn_id),
        LATERAL (SELECT unnest([{PS.replace('from_bank_id', 't.from_bank_id').replace('sender_account', 't.sender_account')},
                                {PR.replace('to_bank_id', 't.to_bank_id').replace('receiver_account', 't.receiver_account')}]) a) u""")
    sid, si = np.unique(ac.scenario_id.values, return_inverse=True)
    _, ai = np.unique(ac.a.values, return_inverse=True)
    nS, nA = len(sid), int(ai.max()) + 1
    adj = coo_matrix((np.ones(len(ac), bool), (si, nS + ai)), shape=(nS + nA, nS + nA))
    _, lab = connected_components(adj, directed=False)
    comp_of = pd.Series(lab[:nS]).value_counts()
    multi = int((ac.groupby("a").scenario_id.nunique() > 1).sum())
    print(f"accounts used by >1 scenario: {multi}; independent scenario groups: {len(comp_of)}; largest group: {comp_of.max()} scenarios")
    FIND["scenarios"] = {"n": int(len(sc)), "accounts_shared_by_multiple_scenarios": multi,
                         "independent_groups": int(len(comp_of)), "largest_group": int(comp_of.max()),
                         "single_scheme_groups": int((comp_of == 1).sum()),
                         "txn_q": {str(k): float(v) for k, v in sc.n_txn.quantile([.1, .5, .9, 1]).items()}}
    _, _, _, c1, c2 = row_split_bounds()
    w = sc.apply(lambda r: "train" if r.t1 < c1 else ("test" if r.t0 >= c2 else ("val" if (r.t0 >= c1 and r.t1 < c2) else "spans_boundary")), axis=1).value_counts()
    print("scenarios vs row-based temporal 60/20/20 diagnostic cut:", w.to_dict())
    FIND["scenarios"]["row_split_assignment"] = {k: int(v) for k, v in w.items()}


SECTIONS = dict(integrity=integrity, quality=quality, labels=labels, leakage=leakage, entities=entities,
                branches=branches, regions=regions, graph=graph, amounts=amounts, temporal=temporal, scenarios=scenarios)


def merge_findings():
    """Rebuild findings.json from every file in sections/ (under a lock, so parallel section runs cannot clobber it)."""
    with open(SEC / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        merged = {}
        for f in sorted(SEC.glob("*.json")):
            merged.update(json.load(open(f)))
        merged["_meta"] = {"dataset": DS, "sections_present": sorted(p.stem for p in SEC.glob("*.json")),
                           "merged_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_commit": git_commit()}
        json.dump(merged, open(OUT / "findings.json", "w"), indent=2, default=str)
    return merged


if __name__ == "__main__":
    if not MERGE_ONLY:
        todo = _args or list(SECTIONS)
        for name in todo:
            if name not in SECTIONS:
                sys.exit(f"unknown section {name!r}; choose from {list(SECTIONS)}")
            FIND.clear()
            log.info("section: %s", name)
            SECTIONS[name]()
            json.dump(FIND, open(SEC / f"{name}.json", "w"), indent=2, default=str)
    merged = merge_findings()
    log.info("done; outputs in %s (findings.json holds %d keys)", OUT, len(merged))
