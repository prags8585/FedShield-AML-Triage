#!/usr/bin/env python
"""Build the sequence view of the case benchmark (step 3A.1) from the frozen dataset hi-medium-v1.

    python scripts/make_case_sequences.py            -> data/views/case_sequences_v1.npz (+ .meta.json)

One row per (case, transaction), ordered by case, timestamp, txn_id (rule R3). The file holds NO absolute time (R4: only minutes since the
case's first transaction), no account ids or tokens (accounts become 0,1,2,... in order of first appearance inside each case) and no
transaction ids. Amount statistics per currency come from train-split transactions only (R5). Training needs only this file.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import duckdb
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fedshield.data.views import SHAPE_FEATURES, local_ids   # noqa: E402


def build(processed: Path, out: Path):
    con = duckdb.connect()
    for name in ("transactions_v1", "cases", "case_transactions"):
        con.execute(f"CREATE VIEW {name} AS SELECT * FROM '{processed / (name + '.parquet')}'")
    currencies = [r[0] for r in con.execute("""SELECT c FROM (SELECT receiving_currency c FROM transactions_v1 UNION
                                               SELECT payment_currency FROM transactions_v1) ORDER BY c""").fetchall()]
    formats = [r[0] for r in con.execute("SELECT DISTINCT payment_format FROM transactions_v1 ORDER BY 1").fetchall()]
    # per-currency mean / std of log(1 + amount), TRAIN transactions only
    stats = {}
    for side, cur, amt in (("received", "receiving_currency", "amount_received"), ("paid", "payment_currency", "amount_paid")):
        d = con.execute(f"""SELECT {cur} c, avg(ln(1+{amt})) m, stddev_pop(ln(1+{amt})) s FROM transactions_v1
                            WHERE split_fedshield='train' GROUP BY 1""").df()
        table = {r.c: (r.m, r.s) for r in d.itertuples()}
        stats[side] = np.array([table.get(c, (0.0, 1.0)) for c in currencies], dtype=np.float64)

    cases = con.execute("""SELECT case_id, label, split, coalesce(scenario_type,'') scenario_type, coalesce(structuring_like,false) structuring_like,
                                  n_txn, n_accounts, n_senders, n_receivers, n_banks, n_clients, cross_client_share, duration_h,
                                  ln(1+total_amount) log_amt FROM cases ORDER BY case_id""").df()
    rows = con.execute("""
        WITH r AS (SELECT ct.case_id, t.* FROM case_transactions ct JOIN transactions_v1 t USING (txn_id))
        SELECT case_id, date_diff('minute', min(timestamp) OVER (PARTITION BY case_id), timestamp) AS minutes,
               amount_received, amount_paid, receiving_currency, payment_currency, payment_format,
               from_client, to_client, (from_bank_idx <> to_bank_idx) AS cross_bank, sender_aid, receiver_aid
        FROM r ORDER BY case_id, timestamp, txn_id""").df()

    n_per_case = rows.groupby("case_id", sort=False).size()
    assert list(n_per_case.index) == list(cases.case_id), "case order differs between tables"
    assert (n_per_case.values == cases.n_txn.values).all(), "transaction counts differ from the case table"
    ptr = np.concatenate([[0], np.cumsum(n_per_case.values)]).astype(np.int64)

    snd, rcv = np.empty(len(rows), np.int16), np.empty(len(rows), np.int16)
    s_aid, r_aid = rows.sender_aid.to_numpy(np.int64), rows.receiver_aid.to_numpy(np.int64)
    for i in range(len(cases)):
        a, b = ptr[i], ptr[i + 1]
        snd[a:b], rcv[a:b] = local_ids(s_aid[a:b], r_aid[a:b])

    cur_code = {c: i for i, c in enumerate(currencies)}
    fmt_code = {c: i for i, c in enumerate(formats)}
    types = sorted(t for t in cases.scenario_type.unique() if t)
    arrays = dict(
        ptr=ptr,
        minutes=rows.minutes.to_numpy(np.int32),
        amount_received=rows.amount_received.to_numpy(np.float64), amount_paid=rows.amount_paid.to_numpy(np.float64),
        cur_received=rows.receiving_currency.map(cur_code).to_numpy(np.int8), cur_paid=rows.payment_currency.map(cur_code).to_numpy(np.int8),
        payment_format=rows.payment_format.map(fmt_code).to_numpy(np.int8),
        from_client=rows.from_client.to_numpy(np.int8), to_client=rows.to_client.to_numpy(np.int8),
        cross_bank=rows.cross_bank.to_numpy(np.int8), sender=snd, receiver=rcv,
        label=cases.label.to_numpy(np.int8),
        split=cases.split.map({"train": 0, "val": 1, "test": 2}).to_numpy(np.int8),
        scenario_type=cases.scenario_type.map({"": -1, **{t: i for i, t in enumerate(types)}}).to_numpy(np.int8),
        structuring_like=cases.structuring_like.to_numpy(bool),
        shape=cases[SHAPE_FEATURES].to_numpy(np.float64),
        stats_received=stats["received"], stats_paid=stats["paid"],
        currencies=np.array(currencies), payment_formats=np.array(formats), scenario_types=np.array(types))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    meta = {"source": "hi-medium-v1", "cases": int(len(cases)), "positive_cases": int(cases.label.sum()), "rows": int(len(rows)),
            "max_transactions_per_case": int(n_per_case.max()), "currencies": len(currencies),
            "sha256": hashlib.sha256(out.read_bytes()).hexdigest()}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed", default=str(ROOT / "data" / "processed" / "hi-medium-v1"))
    ap.add_argument("--out", default=str(ROOT / "data" / "views" / "case_sequences_v1.npz"))
    a = ap.parse_args()
    print(json.dumps(build(Path(a.processed), Path(a.out)), indent=2))
