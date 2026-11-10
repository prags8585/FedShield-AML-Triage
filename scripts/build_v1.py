"""Build and freeze a canonical dataset version (Steps 1.7-1.11).

Reads data/interim/<dataset>/* (from build_data.py), writes data/processed/<version>/*,
runs the leakage checks, writes manifests/<version>_manifest.json. Exits non-zero if a hard
check fails.  Usage: python scripts/build_v1.py [--config configs/data_hi-medium-v1.yaml]
"""
import argparse
import hashlib
import math
import multiprocessing as mp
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


_G = {}   # shared (fork-inherited) state for the negative-sampling workers


def _neg_task(task):
    """Sample `n` matched negatives for one split. Seeded per (split, chunk) so the result does not
    depend on how tasks are scheduled across workers."""
    split, ci, n = task
    rng = np.random.default_rng(np.random.SeedSequence([_G["seed"], _G["split_idx"][split], ci]))
    tm, (lo_m, hi_m) = _G["tmpl"][split], _G["rng_m"][split]
    out = []
    for _ in range(n):
        tp = tm[int(rng.integers(len(tm)))]
        w = (max(lo_m, tp["t0_min"] - _G["seed_half_window_min"]), min(hi_m, tp["t0_min"] + _G["seed_half_window_min"]))
        best, dist = _G["sampler"].sample_matched(rng, tp, lo_m, hi_m, _G["attempts"], _G["tol"], seed_window=w)
        out.append((int(tp["scenario_id"]), None if best is None else np.asarray(best, dtype=np.int64), float(dist)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data_hi-medium-v1.yaml")
    cfg = load_config(ap.parse_args().config)
    P = get_paths()
    ds = cfg["dataset"]
    I, OUT = P["interim_dir"] / ds, P["processed_dir"] / cfg["version"]
    OUT.mkdir(parents=True, exist_ok=True)
    RES = P["results_dir"] / "eda" / ds
    RES.mkdir(parents=True, exist_ok=True)
    set_seed(cfg["seed"])
    TAIL = cfg["tail_start"]
    dbfile = I / f"{cfg['version']}_build.duckdb"      # disk-backed so 30M+ row tables can spill
    for f in (dbfile, Path(str(dbfile) + ".wal")):
        f.unlink(missing_ok=True)
    con = duckdb.connect(str(dbfile))
    con.execute("PRAGMA memory_limit='10GB'")
    con.execute(f"PRAGMA temp_directory='{I / 'duck_tmp'}'")
    q = lambda s: con.execute(s).df()

    # ---- branches (D1) and tokens (Step 1.8)
    accts = q(f"SELECT * FROM read_parquet('{I/'accounts.parquet'}')")
    bc = build_bank_clients(accts).sort_values("bank_id").reset_index(drop=True)
    bc["bank_idx"] = np.arange(len(bc), dtype="int32")      # deterministic integer bank index
    con.register("bc", bc)
    log.info("bank clients: %s", bc.groupby("client_name").size().to_dict())

    salt = load_or_create_salt()
    pairs = q(f"""SELECT DISTINCT from_bank_id b, sender_account a FROM read_parquet('{I/'transactions_cleaned.parquet'}')
                  UNION SELECT DISTINCT to_bank_id, receiver_account FROM read_parquet('{I/'transactions_cleaned.parquet'}')""")
    pairs = pairs.sort_values(["b", "a"]).reset_index(drop=True)
    pairs["aid"] = np.arange(len(pairs), dtype="int32")       # deterministic integer account index
    pairs["tok"] = [token(b, a, salt) for b, a in zip(pairs.b, pairs.a)]
    assert pairs.tok.is_unique, "token collision"
    con.register("tokmap", pairs)
    log.info("tokens: %d accounts, no collisions", len(pairs))

    # ---- base transaction table
    con.execute(f"""CREATE TABLE txn_base AS
        SELECT t.txn_id, t.timestamp, t.from_bank, t.to_bank, t.from_bank_id, t.to_bank_id,
               t.sender_account, t.receiver_account, s.tok AS sender_tok, r.tok AS receiver_tok,
               s.aid AS sender_aid, r.aid AS receiver_aid, fc.bank_idx AS from_bank_idx, tc.bank_idx AS to_bank_idx,
               t.amount_received, t.receiving_currency, t.amount_paid, t.payment_currency, t.payment_format,
               t.is_laundering, fc.client_id AS from_client, tc.client_id AS to_client,
               (fc.client_id <> tc.client_id) AS cross_client, l.scenario_id
        FROM read_parquet('{I/'transactions_cleaned.parquet'}') t
        JOIN tokmap s ON s.b = t.from_bank_id AND s.a = t.sender_account
        JOIN tokmap r ON r.b = t.to_bank_id AND r.a = t.receiver_account
        JOIN bc fc ON fc.bank_id = t.from_bank_id JOIN bc tc ON tc.bank_id = t.to_bank_id
        LEFT JOIN (SELECT DISTINCT txn_id, scenario_id FROM read_parquet('{I/'scenario_txn_links.parquet'}')) l ON l.txn_id = t.txn_id""")
    n = q("SELECT count(*) c FROM txn_base").c[0]
    assert n == cfg["expected_rows"], f"row count changed: {n} != {cfg['expected_rows']}"

    # ---- scenarios, independent groups, group splits (D5)
    scen_acct = q("""SELECT DISTINCT scenario_id, aid AS acct FROM (
                       SELECT scenario_id, sender_aid aid FROM txn_base WHERE scenario_id IS NOT NULL
                       UNION ALL SELECT scenario_id, receiver_aid FROM txn_base WHERE scenario_id IS NOT NULL)""")
    groups = scenario_groups(scen_acct)
    con.register("grp", groups)
    scen = q(f"""SELECT s.scenario_id, s.type, count(*) n_txn, min(t.timestamp) t0, max(t.timestamp) t1,
                   (max(t.timestamp) >= TIMESTAMP '{TAIL}') AS in_tail
                 FROM txn_base t JOIN read_parquet('{I/'scenarios.parquet'}') s USING (scenario_id) GROUP BY 1, 2""")
    shape = q(f"""SELECT scenario_id,
                   (SELECT count(DISTINCT a) FROM (SELECT unnest(list(sender_aid) || list(receiver_aid)) a)) AS n_accounts,
                   (SELECT count(DISTINCT a) FROM (SELECT unnest(list(from_bank_idx) || list(to_bank_idx)) a)) AS n_banks,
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
    scen = scen.drop(columns=["n_txn_dense"]).sort_values("scenario_id").reset_index(drop=True)   # fixed row order: sampling must not depend on query order
    gsplit = assign_group_splits(scen.groupby("group_id").size(), tuple(cfg["split_fracs"]), cfg["seed"])
    scen["split"] = scen.group_id.map(gsplit)
    scen["structuring_like"] = scen.type.isin(STRUCTURING_LIKE)
    con.register("scen", scen)
    t_min = q("SELECT min(timestamp) m FROM txn_base").m[0]
    ranges = {k: (t_min, pd.Timestamp(TAIL)) for k in ("train", "val", "test")}   # random group split: no time boundaries
    acct_split = scen_acct.merge(scen[["scenario_id", "split"]], on="scenario_id")[["acct", "split"]].drop_duplicates()
    assert acct_split.acct.is_unique, "an account belongs to more than one split"
    acct_split = acct_split.rename(columns={"acct": "aid"})
    con.register("acct_split", acct_split)
    log.info("scenarios %d in %d groups; scenarios per split %s", len(scen), len(groups.group_id.unique()), scen.split.value_counts().to_dict())

    # ---- final transaction table with splits
    N = int(n)
    con.execute(f"""CREATE TABLE txn AS
        SELECT b.* EXCLUDE (rn), g.group_id,     -- rn (timestamp rank) is a hidden clock: never stored
          CASE WHEN b.scenario_id IS NOT NULL THEN 'scenario'
               WHEN b.is_laundering = 1 THEN 'isolated_laundering' ELSE 'normal' END AS label_kind,
          CASE WHEN b.scenario_id IS NOT NULL THEN s.split
               WHEN a.split IS NOT NULL THEN a.split
               WHEN b.sender_aid % 10 < 6 THEN 'train' WHEN b.sender_aid % 10 < 8 THEN 'val' ELSE 'test' END AS split_fedshield,
          CASE WHEN rn <= {int(0.6 * N)} THEN 'train' WHEN rn <= {int(0.8 * N)} THEN 'val' ELSE 'test' END AS split_egressy,
          CASE WHEN b.timestamp >= TIMESTAMP '{TAIL}' THEN 'tail' ELSE 'dense' END AS period
        FROM (SELECT *, row_number() OVER (ORDER BY timestamp, txn_id) AS rn FROM txn_base) b
        LEFT JOIN grp g USING (scenario_id) LEFT JOIN scen s USING (scenario_id)
        LEFT JOIN acct_split a ON a.aid = b.sender_aid
        ORDER BY b.txn_id""")
    con.execute("DROP TABLE txn_base")

    # ---- cases: positives
    pos = scen[scen.in_cases].assign(case_id=lambda d: "P" + d.scenario_id.astype(str).str.zfill(5), label=1,
                                     template_scenario_id=pd.NA)
    pos_ct = q("SELECT 'P' || lpad(scenario_id::VARCHAR, 5, '0') AS case_id, txn_id FROM txn WHERE scenario_id IS NOT NULL AND period = 'dense' ORDER BY 1, 2")
    log.info("positive cases: %d of %d scenarios (%d truncated to the dense period, %d lie entirely in the tail)",
             len(pos), len(scen), int(scen.truncated.sum()), int((~scen.in_cases).sum()))

    # ---- cases: matched negatives (ACH, dense period, inside the split's time range)
    pool = q(f"""SELECT txn_id, epoch(timestamp)::BIGINT / 60 AS m, sender_aid, receiver_aid, from_bank_idx, to_bank_idx,
                        from_client, to_client FROM txn
                 WHERE is_laundering = 0 AND scenario_id IS NULL AND payment_format = '{cfg['neg_payment_format']}'
                   AND period = 'dense' ORDER BY timestamp, txn_id""")
    sampler = NegativeSampler(pool.m.values.astype("int64"), pool.sender_aid.values.astype("int64"),
                              pool.receiver_aid.values.astype("int64"), pool.txn_id.values.astype("int64"),
                              pool.from_bank_idx.values.astype("int64"), pool.to_bank_idx.values.astype("int64"),
                              pool.from_client.values.astype("int64"), pool.to_client.values.astype("int64"))
    log.info("negative pool: %d %s normal txns in dense period", len(pool), cfg["neg_payment_format"])
    del pool
    _G.update(sampler=sampler, seed=cfg["seed"], attempts=cfg["match_attempts"], tol=cfg["match_tol"],
              split_idx={k: i for i, k in enumerate(ranges)}, tmpl={}, rng_m={}, seed_half_window_min=cfg["seed_half_window_h"] * 60)
    neg_rows, cid_parts, tid_parts, dists = [], [], [], []
    CH, t0 = 500, time.time()
    for split, (lo, hi) in ranges.items():          # train, val, test in order; each split avoids earlier splits' transactions
        tm = scen[(scen.split == split) & scen.in_cases]
        _G["tmpl"][split] = [dict(r, t0_min=int(pd.Timestamp(t).timestamp() // 60)) for r, t in
                             zip(tm[["scenario_id", "n_txn", "n_accounts", "n_banks", "n_clients", "duration_h"]].to_dict("records"), tm.t0)]
        _G["rng_m"][split] = (int(pd.Timestamp(lo).timestamp() // 60), int(pd.Timestamp(hi).timestamp() // 60) - 1)
        total = len(tm) * cfg["neg_per_pos"]
        tasks = [(split, ci, min(CH, total - ci * CH)) for ci in range(math.ceil(total / CH))]
        if cfg.get("workers", 1) > 1:
            with mp.get_context("fork").Pool(cfg["workers"]) as pool_:
                results = pool_.map(_neg_task, tasks, chunksize=1)
        else:
            results = [_neg_task(t) for t in tasks]
        used = []
        for res_ in results:
            for sid, best, dist in res_:
                if best is None:
                    continue
                dists.append(dist)
                cid = f"N{len(neg_rows):06d}"
                neg_rows.append({"case_id": cid, "label": 0, "split": split, "template_scenario_id": sid})
                tid = sampler.txn_ids(best)
                cid_parts.append(np.full(len(tid), cid, dtype=object))
                tid_parts.append(tid)
                used.append(best)
        if used:
            sampler.blocked[np.unique(np.concatenate(used))] = True
        log.info("negatives for %s: %d cases (%.0fs elapsed)", split, sum(1 for r in neg_rows if r["split"] == split), time.time() - t0)
    short = int((np.array(dists) > cfg["match_tol"]).sum())
    neg = pd.DataFrame(neg_rows)
    neg_ct = pd.DataFrame({"case_id": np.concatenate(cid_parts), "txn_id": np.concatenate(tid_parts)})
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
               m.template_scenario_id, m.truncated, d.* EXCLUDE (case_id)
        FROM meta m JOIN (
          SELECT ct.case_id, count(*) n_txn, min(t.timestamp) t_start, max(t.timestamp) t_end,
                 epoch(max(t.timestamp) - min(t.timestamp))/3600.0 duration_h,
                 count(DISTINCT t.sender_aid) n_senders, count(DISTINCT t.receiver_aid) n_receivers,
                 (SELECT count(DISTINCT a) FROM (SELECT unnest(list(t.sender_aid) || list(t.receiver_aid)) a)) n_accounts,
                 (SELECT count(DISTINCT a) FROM (SELECT unnest(list(t.from_bank_idx) || list(t.to_bank_idx)) a)) n_banks,
                 (SELECT count(DISTINCT a) FROM (SELECT unnest(list(t.from_client) || list(t.to_client)) a)) n_clients,
                 avg(t.cross_client::INT) cross_client_share, sum(t.amount_paid ORDER BY t.txn_id) total_amount,   -- ordered: float sums must not depend on thread count
                 avg((t.payment_format='ACH')::INT) pct_ach
          FROM case_txn ct JOIN txn t USING (txn_id) GROUP BY ct.case_id) d USING (case_id)
        ORDER BY m.case_id""")
    log.info("cases table: %s", q("SELECT split, label, count(*) n FROM cases GROUP BY 1,2 ORDER BY 1,2").to_dict("records"))

    # ---- write frozen files
    con.register("accts", accts)
    con.execute(f"""CREATE TABLE accounts_v1 AS SELECT a.*, m.tok AS account_tok, m.aid AS account_aid, bc.client_id, bc.bank_idx
                    FROM accts a LEFT JOIN tokmap m ON m.b = a.bank_id AND m.a = a.account_number
                    LEFT JOIN bc ON bc.bank_id = a.bank_id""")
    con.register("accts", q("SELECT * FROM accounts_v1"))
    files = {"transactions_v1.parquet": "txn", "accounts_v1.parquet": "accounts_v1", "scenarios_v1.parquet": "scen",
             "cases.parquet": "cases", "case_transactions.parquet": "case_txn", "bank_clients.parquet": "bc"}
    order = {"txn": "txn_id", "accounts_v1": "bank_id, account_number", "scen": "scenario_id", "cases": "case_id",
             "case_txn": "case_id, txn_id", "bc": "bank_id"}      # fixed row order so the files are byte-reproducible
    for fn, tbl in files.items():
        con.execute(f"COPY (SELECT * FROM {tbl} ORDER BY {order[tbl]}) TO '{OUT/fn}' (FORMAT PARQUET, COMPRESSION ZSTD)")

    # ---- leakage checks on the frozen artifacts
    con.execute("CREATE OR REPLACE VIEW scen_v AS SELECT * FROM scen")
    checks = run_checks(con, ranges)
    for c in checks:
        log.info("%s %-48s %s", "PASS" if c["passed"] else ("FAIL" if c["hard"] else "INFO"), c["check"], c["detail"])
    res = RES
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
                "source_manifest": json.load(open(P["manifest_dir"] / f"{ds}_manifest.json")),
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
