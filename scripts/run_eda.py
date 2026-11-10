"""EDA + project-readiness checks on a cleaned AMLworld dataset. Writes tables/figures to results/eda/<dataset>/.
Usage: python scripts/run_eda.py [--dataset HI-Medium] [section ...]   (no sections = all)
Sections: integrity labels leakage entities branches graph amounts temporal scenarios
"""
import json
import sys
from pathlib import Path

import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import average_precision_score

from fedshield.utils.config import get_paths, load_config
from fedshield.utils.logging import get_logger

log = get_logger("eda")
_args = sys.argv[1:]
DS = "HI-Medium"
if "--dataset" in _args:
    i = _args.index("--dataset")
    DS = _args[i + 1]
    del _args[i:i + 2]
CFG = load_config(f"configs/data_{DS.lower()}-v1.yaml")
TAIL = CFG["tail_start"]
P = get_paths()
INT = P["interim_dir"] / DS
OUT = P["results_dir"] / "eda" / DS
OUT.mkdir(parents=True, exist_ok=True)
T = f"read_parquet('{INT/'transactions_cleaned.parquet'}')"
A = f"read_parquet('{INT/'accounts.parquet'}')"
S = f"read_parquet('{INT/'scenarios.parquet'}')"
L = f"read_parquet('{INT/'scenario_txn_links.parquet'}')"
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


# ---------------------------------------------------------------- integrity
def integrity():
    r = q(f"""SELECT count(*) n, sum(is_laundering) pos, min(timestamp) t0, max(timestamp) t1,
        count(DISTINCT sender_account) senders, count(DISTINCT receiver_account) receivers,
        sum((sender_account=receiver_account)::INT) self_acct,
        sum((from_bank_id=to_bank_id)::INT) same_bank,
        sum((payment_currency<>receiving_currency)::INT) cross_ccy,
        sum((amount_paid<>amount_received AND payment_currency=receiving_currency)::INT) amt_mismatch_same_ccy,
        sum((amount_paid<=0 OR amount_received<=0)::INT) nonpos_amt,
        sum((amount_paid=0.01)::INT) min_amt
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
    acc = q(f"""SELECT count(*) n_rows, count(DISTINCT account_number) uniq_acct,
        count(DISTINCT (bank_id,account_number)) uniq_bank_acct, count(DISTINCT entity_id) entities,
        count(DISTINCT bank_id) banks FROM {A}""").iloc[0].to_dict()
    dupacc = q(f"""SELECT account_number, count(*) n, string_agg(DISTINCT bank_id, ',') banks,
        string_agg(DISTINCT entity_id, ',') entities FROM {A} GROUP BY 1 HAVING count(*)>1""")
    link = q(f"""SELECT count(DISTINCT s) used FROM (SELECT sender_account s FROM {T} UNION SELECT receiver_account FROM {T})
        """).iloc[0, 0]
    # does the (bank, account) pair in transactions exist in accounts?
    miss = q(f"""SELECT count(*) missing FROM (SELECT DISTINCT from_bank_id b, sender_account a FROM {T}
        UNION SELECT DISTINCT to_bank_id, receiver_account FROM {T}) x
        LEFT JOIN {A} ac ON ac.bank_id=x.b AND ac.account_number=x.a WHERE ac.account_number IS NULL""").iloc[0, 0]
    FIND["integrity"] = {**{k: (v.isoformat() if hasattr(v, "isoformat") else (float(v) if isinstance(v, (float, np.floating)) else int(v) if isinstance(v, (int, np.integer)) else str(v))) for k, v in r.items()},
                         "dup_extra_rows": int(dup["extra"]), "dup_groups": int(dup["ngroups"]),
                         "timestamp_ties": ties, "accounts_table": acc, "dup_account_numbers": len(dupacc),
                         "txn_accounts_used": int(link), "txn_bank_account_pairs_missing_in_accounts": int(miss)}
    print(pd.Series(r).to_string())
    show("payment_format", fmt); show("payment_currency", ccy); show("duplicate account numbers", dupacc)
    print("dup rows", dup, "| ties", ties, "| accounts", acc, "| used", link, "| missing pairs", miss)
    save(fmt, "payment_format_rates"); save(ccy, "currency_rates"); save(dupacc, "duplicate_account_numbers")


# ---------------------------------------------------------------- labels vs scenarios
def labels():
    con.execute(f"CREATE OR REPLACE TEMP TABLE links AS SELECT * FROM {L}")
    con.execute(f"""CREATE OR REPLACE TEMP TABLE txn_scen AS
        SELECT txn_id, min(scenario_id) scenario_id, count(DISTINCT scenario_id) n_scen
        FROM links GROUP BY txn_id""")
    r = q(f"""SELECT sum(is_laundering) pos,
        sum((is_laundering=1 AND ts.txn_id IS NOT NULL)::INT) pos_in_scen,
        sum((is_laundering=1 AND ts.txn_id IS NULL)::INT) pos_unmatched,
        sum((is_laundering=0 AND ts.txn_id IS NOT NULL)::INT) neg_in_scen,
        sum((ts.n_scen>1)::INT) multi_scen_txns
        FROM {T} t LEFT JOIN txn_scen ts USING (txn_id)""").iloc[0].to_dict()
    print("\n=== label vs scenario ===", r)
    # Characterise unmatched laundering rows
    con.execute(f"""CREATE OR REPLACE TEMP TABLE pos AS
        SELECT t.*, ts.scenario_id, (ts.txn_id IS NOT NULL) in_scen FROM {T} t LEFT JOIN txn_scen ts USING (txn_id)
        WHERE is_laundering=1""")
    prof = q("""SELECT in_scen, count(*) n, round(avg(amount_paid),0) mean_amt, round(median(amount_paid),0) med_amt,
        round(100.0*avg((payment_format='ACH')::INT),1) pct_ach, round(100.0*avg((from_bank_id<>to_bank_id)::INT),1) pct_cross_bank,
        round(100.0*avg((sender_account=receiver_account)::INT),1) pct_self,
        min(timestamp) t0, max(timestamp) t1 FROM pos GROUP BY 1""")
    show("matched vs unmatched laundering rows", prof)
    fmt = q("SELECT in_scen, payment_format, count(*) n FROM pos GROUP BY 1,2 ORDER BY 1,3 DESC")
    show("format of laundering rows by in_scenario", fmt)
    # Do unmatched laundering rows touch accounts that appear in scenarios?
    con.execute("""CREATE OR REPLACE TEMP TABLE scen_acct AS
        SELECT DISTINCT scenario_id, a FROM (
          SELECT p.scenario_id, t.sender_account a FROM pos p JOIN txn_scen ts USING (txn_id)
              JOIN (SELECT txn_id, sender_account FROM pos) t USING (txn_id)
          UNION SELECT p.scenario_id, t.receiver_account FROM pos p JOIN txn_scen ts USING (txn_id)
              JOIN (SELECT txn_id, receiver_account FROM pos) t USING (txn_id))""")
    touch = q("""SELECT count(*) unmatched, sum((s.a IS NOT NULL OR r.a IS NOT NULL)::INT) touch_scenario_acct
        FROM pos u LEFT JOIN (SELECT DISTINCT a FROM scen_acct) s ON s.a=u.sender_account
        LEFT JOIN (SELECT DISTINCT a FROM scen_acct) r ON r.a=u.receiver_account WHERE NOT u.in_scen""")
    print("unmatched rows touching a scenario account:", touch.to_dict("records"))
    # Are unmatched laundering rows themselves chained (shared accounts among unmatched)?
    ug = q("""SELECT sender_account, receiver_account, txn_id, timestamp FROM pos WHERE NOT in_scen""")
    ids = pd.factorize(pd.concat([ug.sender_account, ug.receiver_account]))[0]
    n = len(ug)
    s, d = ids[:n], ids[n:]
    m = ids.max() + 1
    nc, lab = connected_components(coo_matrix((np.ones(n), (s, d)), shape=(m, m)), directed=False)
    comp = pd.Series(lab[s]).value_counts()
    print(f"unmatched laundering rows form {len(comp)} connected groups; size quantiles:",
          comp.quantile([.5, .9, 1]).to_dict())
    # Per-type scenario stats & leakage of scenario label into 'is_laundering'
    types = q(f"SELECT type, count(*) scenarios, sum(n_lines) lines, round(avg(n_lines),1) avg_lines, max(n_lines) max_lines FROM {S} GROUP BY 1 ORDER BY 2 DESC")
    show("scenario types", types)
    FIND["labels"] = {**{k: int(v) for k, v in r.items()}, "touch": touch.iloc[0].astype(int).to_dict(),
                      "unmatched_groups": int(len(comp)), "unmatched_group_size_max": int(comp.max()),
                      "unmatched_group_size_median": float(comp.median())}
    save(prof, "unmatched_vs_matched_profile"); save(types, "scenario_types")
    ug.assign(group=lab[s]).to_parquet(OUT / "unmatched_laundering_groups.parquet")


# ---------------------------------------------------------------- leakage / shortcut features
def leakage():
    # Features are encoded and scored inside DuckDB (no 30M-row pandas frames).
    n = q(f"SELECT count(*) c FROM {T}").c[0]
    con.execute(f"""CREATE OR REPLACE TEMP TABLE tt AS
        SELECT txn_id, timestamp, is_laundering AS y, row_number() OVER (ORDER BY timestamp, txn_id) AS rn,
               payment_format AS f_payment_format, payment_currency AS f_payment_currency,
               receiving_currency AS f_receiving_currency, (from_bank_id<>to_bank_id)::VARCHAR AS f_cross_bank,
               (sender_account=receiver_account)::VARCHAR AS f_self_acct,
               (payment_currency<>receiving_currency)::VARCHAR AS f_cross_ccy, hour(timestamp)::VARCHAR AS f_hr,
               ntile(20) OVER (ORDER BY amount_paid) ::VARCHAR AS f_amt_bin,
               from_bank_id AS f_from_bank_id, to_bank_id AS f_to_bank_id
        FROM {T}""")
    i1, i2 = int(.6 * n), int(.8 * n)
    prior = q(f"SELECT avg(y) p FROM tt WHERE rn <= {i1}").p[0]
    rows = []
    for feat in ["payment_format", "payment_currency", "receiving_currency", "cross_bank", "self_acct", "cross_ccy", "hr", "amt_bin", "from_bank_id", "to_bank_id"]:
        d = q(f"""WITH enc AS (SELECT f_{feat} AS k, (sum(y)+20*{prior})/(count(*)+20) AS score FROM tt WHERE rn <= {i1} GROUP BY 1)
                  SELECT t.y, coalesce(e.score, {prior}) AS score FROM tt t LEFT JOIN enc e ON e.k = t.f_{feat} WHERE t.rn > {i2}""")
        ap_ = average_precision_score(d.y, d.score); base = d.y.mean()
        nl = q(f"SELECT count(DISTINCT f_{feat}) c FROM tt").c[0]
        rows.append({"feature": feat, "test_AUPRC": ap_, "lift_vs_base": ap_ / base, "n_levels": int(nl)})
    res = pd.DataFrame(rows).sort_values("test_AUPRC", ascending=False)
    print(f"\n=== single-feature shortcut test (target encoding on first 60% by time; AUPRC on last 20%; base rate={base:.5f}) ===")
    print(res.to_string(index=False))
    save(res, "single_feature_shortcuts")
    FIND["leakage"] = {"base_rate_test": float(base), "top": res.head(4).to_dict("records")}
    bounds = q(f"SELECT (SELECT timestamp FROM tt WHERE rn={i1+1}) t1, (SELECT timestamp FROM tt WHERE rn={i2+1}) t2").iloc[0]
    sp = {"train_pos": int(q(f"SELECT sum(y) c FROM tt WHERE rn<={i1}").c[0]), "val_pos": int(q(f"SELECT sum(y) c FROM tt WHERE rn>{i1} AND rn<={i2}").c[0]),
          "test_pos": int(q(f"SELECT sum(y) c FROM tt WHERE rn>{i2}").c[0]), "train_n": i1, "val_n": i2 - i1, "test_n": int(n) - i2,
          "t_split_1": str(bounds.t1), "t_split_2": str(bounds.t2)}
    print("temporal 60/20/20 split:", sp)
    FIND["temporal_split"] = sp
    con.execute("DROP TABLE tt")


# ---------------------------------------------------------------- entities / accounts
def entities():
    r = q(f"""WITH acct AS (SELECT account_number, entity_id, bank_id FROM {A}),
        labacct AS (SELECT sender_account a, max(is_laundering) lab FROM {T} GROUP BY 1)
        SELECT count(*) accounts, count(DISTINCT entity_id) entities FROM acct""").iloc[0].to_dict()
    per_ent = q(f"""SELECT n_acc, count(*) entities FROM (SELECT entity_id, count(*) n_acc FROM {A} GROUP BY 1) GROUP BY 1 ORDER BY 1""")
    show("accounts per entity", per_ent, 12)
    # accounts involved in laundering
    q1 = q(f"""WITH la AS (SELECT DISTINCT sender_account a FROM {T} WHERE is_laundering=1
               UNION SELECT DISTINCT receiver_account FROM {T} WHERE is_laundering=1),
        tot AS (SELECT a, count(*) n FROM (SELECT sender_account a FROM {T} UNION ALL SELECT receiver_account FROM {T}) GROUP BY a),
        lt AS (SELECT a, count(*) n FROM (SELECT sender_account a FROM {T} WHERE is_laundering=1 UNION ALL SELECT receiver_account FROM {T} WHERE is_laundering=1) GROUP BY a)
        SELECT count(*) laundering_accounts,
          round(100.0*avg((tot.n>lt.n)::INT),1) pct_also_have_normal_txns,
          round(avg(lt.n*1.0/tot.n),3) avg_share_of_txns_that_are_laundering,
          round(100.0*avg((lt.n*1.0/tot.n=1)::INT),1) pct_exclusively_laundering
        FROM la JOIN tot ON tot.a=la.a JOIN lt ON lt.a=la.a""").iloc[0].to_dict()
    print("laundering accounts:", q1)
    ent = q(f"""WITH la AS (SELECT DISTINCT sender_account a FROM {T} WHERE is_laundering=1
               UNION SELECT DISTINCT receiver_account FROM {T} WHERE is_laundering=1)
        SELECT count(DISTINCT ac.entity_id) entities_with_laundering_acct,
          count(DISTINCT CASE WHEN ac.entity_id IN (SELECT entity_id FROM {A} GROUP BY 1 HAVING count(*)>1) THEN ac.entity_id END) multi_acct_entities_involved
        FROM {A} ac JOIN la ON la.a=ac.account_number""").iloc[0].to_dict()
    print("entity view:", ent)
    # entity mixing: entities with BOTH a laundering and a purely-clean account
    mix = q(f"""WITH la AS (SELECT DISTINCT sender_account a FROM {T} WHERE is_laundering=1
               UNION SELECT DISTINCT receiver_account FROM {T} WHERE is_laundering=1)
        SELECT count(*) entities_mixed FROM (SELECT ac.entity_id
          FROM {A} ac LEFT JOIN la ON la.a=ac.account_number GROUP BY 1 HAVING max((la.a IS NOT NULL)::INT)=1 AND max((la.a IS NULL)::INT)=1)""").iloc[0, 0]
    print("entities with both laundering-involved and clean accounts:", mix)
    FIND["entities"] = {**{k: int(v) for k, v in r.items()}, "laundering_accts": {k: float(v) for k, v in q1.items()},
                        "entity": {k: int(v) for k, v in ent.items()}, "entities_mixed": int(mix)}
    save(per_ent, "accounts_per_entity")


# ---------------------------------------------------------------- banks / pseudo-branch premise
def branches():
    bank = q(f"""SELECT b, sum(n_out) n_out, sum(n_in) n_in, sum(pos) pos FROM (
        SELECT from_bank_id b, count(*) n_out, 0 n_in, sum(is_laundering) pos FROM {T} GROUP BY 1
        UNION ALL SELECT to_bank_id, 0, count(*), 0 FROM {T} GROUP BY 1) GROUP BY 1 ORDER BY n_out DESC""")
    nb = len(bank); tot = bank.n_out.sum()
    cum = bank.n_out.cumsum() / tot
    stats = {"banks": nb, "banks_with_out_txns": int((bank.n_out > 0).sum()),
             "top1_bank_share": float(bank.n_out.iloc[0] / tot), "top10_share": float(cum.iloc[9]),
             "top100_share": float(cum.iloc[99]), "banks_for_50pct": int((cum < .5).sum() + 1),
             "median_bank_out_txns": float(bank[bank.n_out > 0].n_out.median()),
             "banks_with_pos": int((bank.pos > 0).sum())}
    print("\n=== bank concentration ===", stats)
    save(bank.head(200), "bank_top200")
    # scenario-bank structure
    sc = q(f"""SELECT s.scenario_id, s.type, count(*) n_txn,
        count(DISTINCT t.from_bank_id) FILTER (WHERE true) fb, 
        count(DISTINCT b) n_banks, round(avg((t.from_bank_id<>t.to_bank_id)::INT),3) cross_bank_share
        FROM {L} l JOIN {T} t USING (txn_id) JOIN {S} s USING (scenario_id),
        LATERAL (SELECT unnest([t.from_bank_id, t.to_bank_id]) b) u GROUP BY 1,2""")
    print("scenario bank spread: banks per scenario quantiles", sc.n_banks.quantile([.1, .5, .9]).to_dict(),
          "| cross-bank txn share (mean over scenarios):", round(sc.cross_bank_share.mean(), 3))
    # D1 simulation: N clients, size-balanced greedy (LPT) over banks by outgoing volume
    res = []
    bank_sorted = bank[bank.n_out > 0].sort_values("n_out", ascending=False).reset_index(drop=True)
    # banks that only receive get a deterministic hash assignment (they own no outgoing txns)
    only_in = bank[bank.n_out == 0].b.tolist()
    for N in (3, 5):
        loads = np.zeros(N); assign = {}
        for b, w in zip(bank_sorted.b, bank_sorted.n_out):
            k = int(loads.argmin()); assign[b] = k; loads[k] += w
        for b in only_in:
            assign[b] = int(abs(hash(b)) % N)
        amap = pd.DataFrame({"bank": list(assign), "client": list(assign.values())})
        con.register("amap", amap)
        r = q(f"""SELECT count(*) n, sum(is_laundering) pos,
            sum((fa.client<>ta.client)::INT) cross_n,
            sum((fa.client<>ta.client AND is_laundering=1)::INT) cross_pos
            FROM {T} t JOIN amap fa ON fa.bank=t.from_bank_id JOIN amap ta ON ta.bank=t.to_bank_id""").iloc[0]
        per = q(f"""SELECT fa.client, count(*) n, sum(is_laundering) pos, round(100.0*sum(is_laundering)/count(*),4) pos_pct
            FROM {T} t JOIN amap fa ON fa.bank=t.from_bank_id GROUP BY 1 ORDER BY 1""")
        # scenarios entirely within one client vs spanning
        span = q(f"""SELECT s.scenario_id, s.type, count(DISTINCT c.client) n_clients FROM {L} l JOIN {T} t USING (txn_id)
            JOIN {S} s USING (scenario_id), LATERAL (SELECT unnest([t.from_bank_id, t.to_bank_id]) b) u
            JOIN amap c ON c.bank=u.b GROUP BY 1,2""")
        res.append({"N": N, "cross_client_txn_pct": 100 * r.cross_n / r.n,
                    "cross_client_laundering_pct": 100 * r.cross_pos / r.pos,
                    "scenarios_single_client": int((span.n_clients == 1).sum()),
                    "scenarios_multi_client": int((span.n_clients > 1).sum()),
                    "scenario_median_clients": float(span.n_clients.median())})
        print(f"\n--- D1 simulation N={N} (size-balanced greedy) ---"); show("per-client", per)
        print(res[-1])
        save(per, f"clients_N{N}")
        save(span.groupby(["type", "n_clients"]).size().reset_index(name="scenarios"), f"scenario_clients_N{N}")
    FIND["branches"] = {"bank_stats": stats, "scenario_banks_median": float(sc.n_banks.median()),
                        "scenario_cross_bank_share_mean": float(sc.cross_bank_share.mean()), "d1_sim": res}


# ---------------------------------------------------------------- graph structure
def graph():
    # dense integer node ids built in DuckDB; only int arrays leave the database
    con.execute(f"""CREATE OR REPLACE TEMP TABLE nodes AS SELECT a, (row_number() OVER (ORDER BY a))::INTEGER - 1 AS id FROM
        (SELECT sender_account || '|' || from_bank_id AS a FROM {T} UNION SELECT receiver_account || '|' || to_bank_id FROM {T})""")
    e = con.execute(f"""SELECT ns.id AS s, nr.id AS d, t.is_laundering AS l FROM {T} t
        JOIN nodes ns ON ns.a = t.sender_account || '|' || t.from_bank_id
        JOIN nodes nr ON nr.a = t.receiver_account || '|' || t.to_bank_id""").fetchnumpy()
    s, d, lab_e = e["s"].astype(np.int64), e["d"].astype(np.int64), e["l"]
    n = len(s); m = int(max(s.max(), d.max())) + 1
    out_deg = np.bincount(s, minlength=m); in_deg = np.bincount(d, minlength=m)
    key = s * m + d
    n_pairs = len(np.unique(key))
    pair_max = int(np.bincount(np.unique(key, return_inverse=True)[1]).max())
    nc, lab = connected_components(coo_matrix((np.ones(n, dtype=np.int8), (s, d)), shape=(m, m)), directed=False)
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
        a_.loglog(k, v[k], ".", ms=4); a_.set(title=f"Account {name} distribution", xlabel=name, ylabel="accounts")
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
    # structuring-relevant: share of txns just under common thresholds (USD only)
    thr = q(f"""SELECT is_laundering l, count(*) n,
        round(100.0*avg((amount_paid BETWEEN 9000 AND 9999.99)::INT),3) pct_9k_to_10k,
        round(100.0*avg((amount_paid BETWEEN 8000 AND 9999.99)::INT),3) pct_8k_to_10k,
        round(100.0*avg((amount_paid BETWEEN 10000 AND 10999.99)::INT),3) pct_10k_to_11k
        FROM {T} WHERE payment_currency='US Dollar' GROUP BY 1""")
    show("USD amounts near the $10,000 reporting threshold", thr)
    save(thr, "usd_threshold_check")
    FIND["amounts"] = {"usd_threshold": thr.to_dict("records")}
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    usd = q(f"SELECT amount_paid a, is_laundering l FROM {T} WHERE payment_currency='US Dollar' AND amount_paid>0")
    bins = np.linspace(-2, 9, 45)
    for l, c in ((0, "#315b80"), (1, "#a04a3b")):
        ax.hist(np.log10(usd.a[usd.l == l]), bins=bins, weights=np.ones((usd.l == l).sum()) / (usd.l == l).sum(), alpha=.6, color=c, label=["normal", "laundering"][l])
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
    tail = q(f"""SELECT count(*) n, sum(is_laundering) pos FROM {T} WHERE timestamp >= TIMESTAMP '{TAIL}'""").iloc[0]
    tail_scen = q(f"""SELECT count(DISTINCT scenario_id) FROM {L} l JOIN {T} t USING (txn_id) WHERE t.timestamp >= TIMESTAMP '{TAIL}'""").iloc[0, 0]
    tot_pos = int(d.pos.sum())
    print(f"TAIL (from {TAIL[:10]}): {int(tail.n)} txns, {int(tail.pos)} laundering ({100*tail.pos/tail.n:.1f}%), "
          f"{100*tail.pos/tot_pos:.1f}% of all positives; scenarios touching tail: {int(tail_scen)}")
    FIND["tail"] = {"txns": int(tail.n), "pos": int(tail.pos), "pos_pct_in_tail": float(100 * tail.pos / tail.n),
                    "share_of_all_positives_pct": float(100 * tail.pos / tot_pos), "scenarios_touching_tail": int(tail_scen)}
    FIND["temporal"] = {"daily_pos_pct_min": float(d.pos_pct.min()), "daily_pos_pct_max": float(d.pos_pct.max()),
                        "days": int(len(d))}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    ax[0].bar(d.dt.astype(str), d.n, color="#315b80"); ax[0].set(title="Transactions per day"); ax[0].tick_params(axis="x", rotation=70)
    ax[1].bar(d.dt.astype(str), d.pos, color="#a04a3b"); ax[1].set(title="Laundering transactions per day"); ax[1].tick_params(axis="x", rotation=70)
    fig.savefig(OUT / "daily_activity.png", dpi=130); plt.close(fig)


# ---------------------------------------------------------------- scenarios
def scenarios():
    sc = q(f"""SELECT s.scenario_id, s.type, count(*) n_txn,
        min(t.timestamp) t0, max(t.timestamp) t1,
        round(epoch(max(t.timestamp)-min(t.timestamp))/3600.0,1) AS dur_h,
        count(DISTINCT t.sender_account) n_senders, round(sum(t.amount_paid),0) total_amt
        FROM {L} l JOIN {T} t USING (txn_id) JOIN {S} s USING (scenario_id) GROUP BY 1,2 ORDER BY 1""")
    prof = sc.groupby("type").agg(scenarios=("scenario_id", "count"), txn_median=("n_txn", "median"), txn_max=("n_txn", "max"),
                                  hours_median=("dur_h", "median"), hours_max=("dur_h", "max")).reset_index()
    show("scenario profile by type", prof); save(prof, "scenario_profile"); save(sc, "scenarios_detail")
    print("scenario size quantiles:", sc.n_txn.quantile([.1, .5, .9, 1]).to_dict())
    # account-sharing between scenarios -> independence for scenario-held-out split
    ac = q(f"""SELECT l.scenario_id, a FROM {L} l JOIN {T} t USING (txn_id),
        LATERAL (SELECT unnest([t.sender_account, t.receiver_account]) a) u GROUP BY ALL""")
    ids = ac.scenario_id.values
    uniq_a, ai = np.unique(ac.a.values, return_inverse=True)
    nS = ids.max() + 1; nA = len(uniq_a)
    adj = coo_matrix((np.ones(len(ac)), (ids, ai + nS)), shape=(nS + nA, nS + nA))
    nc, lab = connected_components(adj, directed=False)
    comp_of = pd.Series(lab[1:nS]).value_counts()
    shared = ac.groupby("a").scenario_id.nunique()
    multi = int((shared > 1).sum())
    print(f"accounts used by >1 scenario: {multi}; independent scenario groups (shared-account components): {len(comp_of)}; largest group: {comp_of.max()} scenarios")
    # temporal fit to 60/20/20 cut points
    cut = FIND.get("temporal_split", {})
    FIND["scenarios"] = {"n": int(len(sc)), "accounts_shared_by_multiple_scenarios": multi,
                         "independent_groups": int(len(comp_of)), "largest_group": int(comp_of.max()),
                         "txn_q": {str(k): float(v) for k, v in sc.n_txn.quantile([.1, .5, .9, 1]).items()}}
    if cut:
        c1, c2 = pd.Timestamp(cut["t_split_1"]), pd.Timestamp(cut["t_split_2"])
        def where(r):
            return "train" if r.t1 < c1 else ("test" if r.t0 >= c2 else ("val" if (r.t0 >= c1 and r.t1 < c2) else "spans_boundary"))
        w = sc.apply(where, axis=1).value_counts().to_dict()
        print("scenarios vs temporal 60/20/20 cut:", w)
        FIND["scenarios"]["temporal_split_assignment"] = {k: int(v) for k, v in w.items()}


SECTIONS = dict(integrity=integrity, labels=labels, leakage=leakage, entities=entities,
                branches=branches, graph=graph, amounts=amounts, temporal=temporal, scenarios=scenarios)


# ---------------------------------------------------------------- region-based client option (D1-B)
EUROPE = {"Germany", "Switzerland", "France", "UK", "Italy", "Spain", "Netherlands", "Belgium",
          "Greece", "Portugal", "Austria", "Ireland", "Finland", "Russia"}


def regions():
    import re
    b = q(f"SELECT DISTINCT bank_id, bank_name FROM {A}")
    b["region"] = b.bank_name.map(lambda n: (re.match(r"^(.*) Bank #\d+$", n) or [None, "US/other(named)"])[1])
    b["group"] = b.region.map(lambda r: "US/domestic" if r == "US/other(named)" else ("Europe" if r in EUROPE else "RestOfWorld"))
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
    print("\n=== region-based clients (bank-name country) ==="); print(json.dumps(out, indent=1)); show("per group", per)
    save(per, "clients_region_groups")
    FIND["regions"] = out


SECTIONS["regions"] = regions

if __name__ == "__main__":
    todo = _args or list(SECTIONS)
    for name in todo:
        log.info("section: %s", name)
        SECTIONS[name]()
    prev = json.load(open(OUT / "findings.json")) if (OUT / "findings.json").exists() else {}
    prev.update(FIND)
    json.dump(prev, open(OUT / "findings.json", "w"), indent=2, default=str)
    log.info("done; outputs in %s", OUT)
