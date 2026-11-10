"""Convert our dataset into the input of IBM's Multi-GNN code: `formatted_transactions.csv`.

Reproduces `baselines/multi_gnn/format_kaggle_files.py` exactly, but from our cleaned/frozen Parquet (DuckDB, a few minutes for
32M rows) instead of a row-by-row Python loop over the raw CSV:

* node id  = integer assigned to each (raw From Bank + Account) string in order of FIRST APPEARANCE in file order, a row's
  sender before its receiver
* currency ids: first appearance in file order, receiving currency before payment currency; payment-format ids: first appearance
* Timestamp = seconds since midnight of the first row's day, plus 10, truncated to an integer
* amounts are printed with C's '%f' (6 decimals), exactly as the official script writes them; the official pipeline then
  re-reads those strings, so amounts are effectively rounded to 6 decimals and so are ours
* rows are sorted by Timestamp (stable: ties keep file order); EdgeID = 0-based row number in the raw file

Usage:
    python scripts/make_multignn_input.py --out /path/Medium_HI/formatted_transactions.csv           # frozen hi-medium-v1
    python scripts/make_multignn_input.py --out sample.csv --limit 200000                            # first N raw rows only
Input is `transactions_v1.parquet` (default) or any parquet that has the raw columns (e.g. `transactions_cleaned.parquet`).
Verified against the official script: see tests/test_multignn_adapter.py and docs/gin_repro.md.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import duckdb

from fedshield.utils.config import get_paths
from fedshield.utils.logging import get_logger

log = get_logger("multignn_input")
HEADER = "EdgeID,from_id,to_id,Timestamp,Amount Sent,Sent Currency,Amount Received,Received Currency,Payment Format,Is Laundering"


def _sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def build(parquet, out_csv, limit=None, memory_limit="10GB", temp_dir=None):
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"PRAGMA memory_limit='{memory_limit}'")
    if temp_dir:
        con.execute(f"PRAGMA temp_directory='{temp_dir}'")
    where = f"WHERE txn_id <= {int(limit)}" if limit else ""
    con.execute(f"""CREATE TEMP TABLE src AS
        SELECT txn_id, timestamp, from_bank || sender_account AS fa, to_bank || receiver_account AS ta,
               amount_paid, amount_received, payment_currency AS pc, receiving_currency AS rc, payment_format AS pf, is_laundering
        FROM read_parquet('{parquet}') {where}""")
    n = con.execute("SELECT count(*) FROM src").fetchone()[0]
    t = time.time()
    first = lambda sql: con.execute(sql).fetchone()[0]
    # ids by first appearance, in the exact order the official loop assigns them
    con.execute("""CREATE TEMP TABLE acct_map AS
        SELECT a, (row_number() OVER (ORDER BY first_ord) - 1)::BIGINT AS id FROM
          (SELECT a, min(ord) AS first_ord FROM (SELECT fa AS a, txn_id * 2 AS ord FROM src UNION ALL SELECT ta, txn_id * 2 + 1 FROM src) GROUP BY a)""")
    con.execute("""CREATE TEMP TABLE cur_map AS
        SELECT c, (row_number() OVER (ORDER BY first_ord) - 1)::BIGINT AS id FROM
          (SELECT c, min(ord) AS first_ord FROM (SELECT rc AS c, txn_id * 2 AS ord FROM src UNION ALL SELECT pc, txn_id * 2 + 1 FROM src) GROUP BY c)""")
    con.execute("""CREATE TEMP TABLE fmt_map AS
        SELECT f, (row_number() OVER (ORDER BY first_ord) - 1)::BIGINT AS id FROM
          (SELECT pf AS f, min(txn_id) AS first_ord FROM src GROUP BY pf)""")
    n_nodes = first("SELECT count(*) FROM acct_map")
    log.info("%s rows, %s nodes, %s currencies, %s payment formats (ids built in %.0fs)", f"{n:,}", f"{n_nodes:,}",
             first("SELECT count(*) FROM cur_map"), first("SELECT count(*) FROM fmt_map"), time.time() - t)
    con.execute(f"""COPY (
        SELECT s.txn_id - 1 AS "EdgeID", fm.id AS from_id, tm.id AS to_id,
               (epoch(s.timestamp) - epoch(date_trunc('day', (SELECT timestamp FROM src WHERE txn_id = (SELECT min(txn_id) FROM src)))) + 10)::BIGINT AS "Timestamp",
               printf('%f', s.amount_paid) AS "Amount Sent", cps.id AS "Sent Currency",
               printf('%f', s.amount_received) AS "Amount Received", crc.id AS "Received Currency",
               pfm.id AS "Payment Format", s.is_laundering AS "Is Laundering"
        FROM src s JOIN acct_map fm ON fm.a = s.fa JOIN acct_map tm ON tm.a = s.ta
        JOIN cur_map cps ON cps.c = s.pc JOIN cur_map crc ON crc.c = s.rc JOIN fmt_map pfm ON pfm.f = s.pf
        ORDER BY "Timestamp", "EdgeID") TO '{out_csv}' (HEADER, DELIMITER ',')""")
    log.info("wrote %s (%.1f MB) in %.0fs", out_csv, out_csv.stat().st_size / 1e6, time.time() - t)
    info = {"rows": int(n), "nodes": int(n_nodes), "source_parquet": str(parquet), "limit": limit,
            "bytes": out_csv.stat().st_size, "sha256": _sha256(out_csv)}
    (out_csv.parent / (out_csv.name + ".meta.json")).write_text(json.dumps(info, indent=2))
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default=None, help="default: data/processed/<version>/transactions_v1.parquet")
    ap.add_argument("--version", default="hi-medium-v1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None, help="only the first N raw rows")
    ap.add_argument("--memory-limit", default="10GB")
    a = ap.parse_args()
    P = get_paths()
    parquet = a.parquet or str(P["processed_dir"] / a.version / "transactions_v1.parquet")
    build(parquet, a.out, a.limit, a.memory_limit, temp_dir=str(Path(a.out).parent / "duck_tmp"))
