"""Build and freeze the canonical dataset hi-small-v1 (Steps 1.7-1.11).

Reads data/interim/* (from build_data.py), writes data/processed/hi-small-v1/*,
runs the leakage checks, writes manifests/hi-small-v1_manifest.json. Exits non-zero if a hard
check fails. Usage: python scripts/build_v1.py
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from fedshield.data.branches import build_bank_clients
from fedshield.data.cases import (STRUCTURING_LIKE, NegativeSampler, assign_group_splits,
                                  scenario_groups)
from fedshield.data.leakage import run_checks
from fedshield.data.tokenize import load_or_create_salt, salt_fingerprint, token
from fedshield.utils.config import get_paths, load_config
from fedshield.utils.io import git_commit
from fedshield.utils.logging import get_logger
from fedshield.utils.seed import set_seed

log = get_logger("build_v1")


def sha256_file(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def main():
    cfg = load_config("configs/data_v1.yaml")
    P = get_paths()
    I, OUT = P["interim_dir"], P["processed_dir"] / cfg["version"]
    OUT.mkdir(parents=True, exist_ok=True)
    set_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    TAIL = cfg["tail_start"]
    con = duckdb.connect()
    con.execute("PRAGMA memory_limit='10GB'")
    q = lambda s: con.execute(s).df()

    # ---- branches (D1) and tokens (Step 1.8)
    accts = q(f"SELECT * FROM read_parquet('{I/'accounts.parquet'}')")
    bc = build_bank_clients(accts)
    con.register("bc", bc)
    log.info("bank clients: %s", bc.groupby("client_name").size().to_dict())

    salt = load_or_create_salt()
    pairs = q(f"""SELECT DISTINCT from_bank_id b, sender_account a FROM read_parquet('{I/'transactions_cleaned.parquet'}')
                  UNION SELECT DISTINCT to_bank_id, receiver_account FROM read_parquet('{I/'transactions_cleaned.parquet'}')""")
    pairs["tok"] = [token(b, a, salt) for b, a in zip(pairs.b, pairs.a)]
    assert pairs.tok.is_unique, "token collision"
    con.register("tokmap", pairs)
    log.info("tokens: %d accounts, no collisions", len(pairs))

    # ---- base transaction table
    con.execute(f"""CREATE TABLE txn_base AS
        SELECT t.txn_id, t.timestamp, t.from_bank, t.to_bank, t.from_bank_id, t.to_bank_id,
               t.sender_account, t.receiver_account, s.tok AS sender_tok, r.tok AS receiver_tok,
               t.amount_received, t.receiving_currency, t.amount_paid, t.payment_currency, t.payment_format,
               t.is_laundering, fc.client_id AS from_client, tc.client_id AS to_client,
               (fc.client_id <> tc.client_id) AS cross_client, l.scenario_id
        FROM read_parquet('{I/'transactions_cleaned.parquet'}') t
        JOIN tokmap s ON s.b = t.from_bank_id AND s.a = t.sender_account
        JOIN tokmap r ON r.b = t.to_bank_id AND r.a = t.receiver_account
        JOIN bc fc ON fc.bank_id = t.from_bank_id JOIN bc tc ON tc.bank_id = t.to_bank_id
        LEFT JOIN (SELECT DISTINCT txn_id, scenario_id FROM read_parquet('{I/'scenario_txn_links.parquet'}')) l ON l.txn_id = t.txn_id""")
    n = q("SELECT count(*) c FROM txn_base").c[0]
    assert n == 5078345, f"row count changed: {n}"

    # ---- scenarios, independent groups, group splits (D5)
    scen_acct = q("""SELECT DISTINCT scenario_id, tok AS acct FROM (
                       SELECT scenario_id, sender_tok tok FROM txn_base WHERE scenario_id IS NOT NULL
                       UNION ALL SELECT scenario_id, receiver_tok FROM txn_base WHERE scenario_id IS NOT NULL)""")
    groups = scenario_groups(scen_acct)
    con.register("grp", groups)
    scen = q(f"""SELECT s.scenario_id, s.type, count(*) n_txn, min(t.timestamp) t0, max(t.timestamp) t1,
                   (max(t.timestamp) >= TIMESTAMP '{TAIL}') AS in_tail
                 FROM txn_base t JOIN read_parquet('{I/'scenarios.parquet'}') s USING (scenario_id) GROUP BY 1, 2""")
    shape = q(f"""SELECT scenario_id,
                   (SELECT count(DISTINCT a) FROM (SELECT unnest(list(sender_tok) || list(receiver_tok)) a)) AS n_accounts,
                   (SELECT count(DISTINCT a) FROM (SELECT unnest(list(from_bank_id) || list(to_bank_id)) a)) AS n_banks,
                   (SELECT count(DISTINCT a) FROM (SELECT unnest(list(from_client) || list(to_client)) a)) AS n_clients
                 FROM txn_base WHERE scenario_id IS NOT NULL AND timestamp < TIMESTAMP '{TAIL}' GROUP BY scenario_id""")
    # Case benchmark uses the DENSE period only (before the tail): a scenario that runs into the tail is
    # truncated to its dense part; one that lies entirely in the tail has no case (in_cases = False).
    dense = q(f"""SELECT scenario_id, count(*) AS n_txn_dense, max(timestamp) AS t1_dense FROM txn_base
                  WHERE scenario_id IS NOT NULL AND timestamp < TIMESTAMP '{TAIL}' GROUP BY 1""")
    scen = scen.merge(groups, on="scenario_id").merge(shape, on="scenario_id", how="left").merge(dense, on="scenario_id", how="left")
    scen["n_txn_full"] = scen.n_txn
    scen["in_cases"] = scen.n_txn_dense.notna()
    scen["truncated"] = scen.in_cases & (scen.n_txn_full > scen.n_txn_dense.fillna(0))
    scen["n_txn"] = scen.n_txn_dense.fillna(0).astype(int)
    scen["duration_h"] = (scen.t1_dense - scen.t0).dt.total_seconds() / 3600.0
    scen = scen.drop(columns=["n_txn_dense"])
    gstart = scen.groupby("group_id").t0.min()
    gsplit = assign_group_splits(gstart, scen.groupby("group_id").size(), tuple(cfg["split_fracs"]))
    scen["split"] = scen.group_id.map(gsplit)
    scen["structuring_like"] = scen.type.isin(STRUCTURING_LIKE)
    con.register("scen", scen)
    t_val = gstart[gsplit[gsplit == "val"].index].min()
    t_test = gstart[gsplit[gsplit == "test"].index].min()
    t_min = q("SELECT min(timestamp) m FROM txn_base").m[0]
    ranges = {"train": (t_min, t_val), "val": (t_val, t_test), "test": (t_test, pd.Timestamp(TAIL))}
    log.info("scenarios %d in %d groups; split boundaries val=%s test=%s", len(scen), len(groups.group_id.unique()), t_val, t_test)

    # ---- final transaction table with splits
    N = int(n)
    con.execute(f"""CREATE TABLE txn AS
        SELECT b.*, g.group_id,
          CASE WHEN b.scenario_id IS NOT NULL THEN 'scenario'
               WHEN b.is_laundering = 1 THEN 'isolated_laundering' ELSE 'normal' END AS label_kind,
          CASE WHEN b.scenario_id IS NOT NULL THEN s.split
               WHEN b.timestamp < TIMESTAMP '{t_val}' THEN 'train'
               WHEN b.timestamp < TIMESTAMP '{t_test}' THEN 'val' ELSE 'test' END AS split_fedshield,
          CASE WHEN rn <= {int(0.6 * N)} THEN 'train' WHEN rn <= {int(0.8 * N)} THEN 'val' ELSE 'test' END AS split_egressy,
          CASE WHEN b.timestamp >= TIMESTAMP '{TAIL}' THEN 'tail' ELSE 'dense' END AS period
        FROM (SELECT *, row_number() OVER (ORDER BY timestamp, txn_id) AS rn FROM txn_base) b
        LEFT JOIN grp g USING (scenario_id) LEFT JOIN scen s USING (scenario_id)
        ORDER BY b.txn_id""")

    # ---- cases: positives
    pos = scen[scen.in_cases].assign(case_id=lambda d: "P" + d.scenario_id.astype(str).str.zfill(5), label=1,
                                     template_scenario_id=pd.NA)
    pos_ct = q("SELECT 'P' || lpad(scenario_id::VARCHAR, 5, '0') AS case_id, txn_id FROM txn WHERE scenario_id IS NOT NULL AND period = 'dense'")
    log.info("positive cases: %d of %d scenarios (%d truncated to the dense period, %d lie entirely in the tail)",
             len(pos), len(scen), int(scen.truncated.sum()), int((~scen.in_cases).sum()))

    # ---- cases: matched negatives (ACH, dense period, inside the split's time range)
    pool = q(f"""SELECT txn_id, epoch(timestamp)/60 AS m, sender_tok, receiver_tok, from_bank_id, to_bank_id,
                        from_client, to_client FROM txn
                 WHERE is_laundering = 0 AND scenario_id IS NULL AND payment_format = '{cfg['neg_payment_format']}'
                   AND period = 'dense' ORDER BY timestamp, txn_id""")
    codes, _ = pd.factorize(pd.concat([pool.sender_tok, pool.receiver_tok]))
    bcodes, _ = pd.factorize(pd.concat([pool.from_bank_id, pool.to_bank_id]))
    sampler = NegativeSampler(pool.m.values.astype("int64"), codes[:len(pool)], codes[len(pool):], pool.txn_id.values,
                              bcodes[:len(pool)], bcodes[len(pool):], pool.from_client.values.astype("int64"),
                              pool.to_client.values.astype("int64"))
    log.info("negative pool: %d ACH normal txns in dense period", len(pool))
    neg_rows, neg_ct, dists = [], [], []
    for split, (lo, hi) in ranges.items():
        tmpl = scen[(scen.split == split) & scen.in_cases].reset_index(drop=True)
        lo_m, hi_m = int(pd.Timestamp(lo).timestamp() // 60), int(pd.Timestamp(hi).timestamp() // 60) - 1
        for i in range(len(tmpl) * cfg["neg_per_pos"]):
            tp = tmpl.iloc[int(rng.integers(len(tmpl)))]
            best, dist = sampler.sample_matched(rng, tp, lo_m, hi_m, cfg["match_attempts"], cfg["match_tol"])
            if best is None:
                continue
            dists.append(dist)
            cid = f"N{len(neg_rows):06d}"
            neg_rows.append({"case_id": cid, "label": 0, "split": split, "template_scenario_id": int(tp.scenario_id)})
            neg_ct.append(pd.DataFrame({"case_id": cid, "txn_id": sampler.txn_ids(best)}))
    short = int((np.array(dists) > cfg["match_tol"]).sum())
    neg = pd.DataFrame(neg_rows)
    neg_ct = pd.concat(neg_ct, ignore_index=True)
    log.info("negatives: %d cases; %d (%.1f%%) did not reach match tolerance; median distance %.2f", len(neg), short, 100 * short / max(len(neg), 1), float(np.median(dists)))

    case_txn = pd.concat([pos_ct, neg_ct], ignore_index=True)
    con.register("case_txn", case_txn)
    meta = pd.concat([
        pos[["case_id", "label", "split", "scenario_id", "type", "group_id", "structuring_like", "template_scenario_id", "truncated"]]
            .rename(columns={"type": "scenario_type"}),
        neg], ignore_index=True)
    meta["truncated"] = meta.truncated.fillna(False).astype(bool)
    con.register("meta", meta)
    con.execute("""CREATE TABLE cases AS
        SELECT m.case_id, m.label, m.split, m.scenario_id, m.scenario_type, m.group_id, m.structuring_like,
               m.template_scenario_id, m.truncated, d.*
        FROM meta m JOIN (
          SELECT ct.case_id, count(*) n_txn, min(t.timestamp) t_start, max(t.timestamp) t_end,
                 epoch(max(t.timestamp) - min(t.timestamp))/3600.0 duration_h,
                 count(DISTINCT t.sender_tok) n_senders, count(DISTINCT t.receiver_tok) n_receivers,
                 (SELECT count(DISTINCT a) FROM (SELECT unnest(list(t.sender_tok) || list(t.receiver_tok)) a)) n_accounts,
                 (SELECT count(DISTINCT a) FROM (SELECT unnest(list(t.from_bank_id) || list(t.to_bank_id)) a)) n_banks,
                 (SELECT count(DISTINCT a) FROM (SELECT unnest(list(t.from_client) || list(t.to_client)) a)) n_clients,
                 avg(t.cross_client::INT) cross_client_share, sum(t.amount_paid) total_amount,
                 avg((t.payment_format='ACH')::INT) pct_ach
          FROM case_txn ct JOIN txn t USING (txn_id) GROUP BY ct.case_id) d USING (case_id)
        ORDER BY m.case_id""")
    log.info("cases table: %s", q("SELECT split, label, count(*) n FROM cases GROUP BY 1,2 ORDER BY 1,2").to_dict("records"))

    # ---- write frozen files
    con.register("accts", accts)
    con.execute(f"""CREATE TABLE accounts_v1 AS SELECT a.*, m.tok AS account_tok, bc.client_id
                    FROM accts a LEFT JOIN tokmap m ON m.b = a.bank_id AND m.a = a.account_number
                    LEFT JOIN bc ON bc.bank_id = a.bank_id""")
    con.register("accts", q("SELECT * FROM accounts_v1"))
    files = {"transactions_v1.parquet": "txn", "accounts_v1.parquet": "accounts_v1", "scenarios_v1.parquet": "scen",
             "cases.parquet": "cases", "case_transactions.parquet": "case_txn", "bank_clients.parquet": "bc"}
    for fn, tbl in files.items():
        con.execute(f"COPY (SELECT * FROM {tbl}) TO '{OUT/fn}' (FORMAT PARQUET, COMPRESSION ZSTD)")

    # ---- leakage checks on the frozen artifacts
    con.execute("CREATE OR REPLACE VIEW scen_v AS SELECT * FROM scen")
    checks = run_checks(con, ranges)
    for c in checks:
        log.info("%s %-48s %s", "PASS" if c["passed"] else ("FAIL" if c["hard"] else "INFO"), c["check"], c["detail"])
    res = P["results_dir"] / "eda"
    json.dump(checks, open(res / "leakage_report.json", "w"), indent=2, default=str)

    summ = q("""SELECT split_fedshield AS split, count(*) txns, sum(is_laundering) laundering,
                  sum((label_kind='scenario')::INT) scenario_txns, sum((label_kind='isolated_laundering')::INT) isolated_laundering,
                  sum((period='tail')::INT) tail_txns, sum(is_laundering*(period='tail')::INT) tail_laundering
                FROM txn GROUP BY 1 ORDER BY 1""")
    cs = q("""SELECT split, sum((label=1)::INT) pos_cases, sum((label=0)::INT) neg_cases,
                  sum((label=1 AND truncated)::INT) pos_truncated, sum((label=1 AND structuring_like)::INT) pos_structuring_like,
                  count(DISTINCT group_id) n_groups FROM cases GROUP BY 1 ORDER BY 1""")
    summ = summ.merge(cs, on="split")
    types = q("SELECT split, scenario_type, count(*) n FROM cases WHERE label=1 GROUP BY 1,2 ORDER BY 1,2")
    summ.to_csv(res / "split_summary.csv", index=False); types.to_csv(res / "split_scenario_types.csv", index=False)
    print("\n", summ.to_string(index=False), "\n\n", types.pivot(index="scenario_type", columns="split", values="n").fillna(0).astype(int).to_string())
    eg = q("SELECT split_egressy s, count(*) n, sum(is_laundering) pos, sum(is_laundering*(period='tail')::INT) tail_pos FROM txn GROUP BY 1 ORDER BY 1")
    print("\nEgressy-style temporal split:\n", eg.to_string(index=False))

    # ---- manifest
    manifest = {"version": cfg["version"], "created_utc": pd.Timestamp.now('UTC').isoformat(timespec="seconds"),
                "git_commit": git_commit(), "params": cfg, "salt_fingerprint": salt_fingerprint(salt),
                "split_ranges": {k: [str(a), str(b)] for k, (a, b) in ranges.items()},
                "source_manifest": json.load(open(P["manifest_dir"] / "HI-Small_manifest.json")),
                "files": {fn: {"bytes": (OUT / fn).stat().st_size, "sha256": sha256_file(OUT / fn),
                               "rows": int(q(f"SELECT count(*) c FROM {tbl}").c[0])} for fn, tbl in files.items()},
                "checks": checks}
    json.dump(manifest, open(P["manifest_dir"] / f"{cfg['version']}_manifest.json", "w"), indent=2, default=str)
    failed = [c for c in checks if c["hard"] and not c["passed"]]
    if failed:
        log.error("HARD CHECKS FAILED: %s", [c["check"] for c in failed])
        sys.exit(1)
    log.info("dataset %s built and frozen in %s", cfg["version"], OUT)


if __name__ == "__main__":
    main()
