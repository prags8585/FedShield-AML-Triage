"""Load the frozen dataset into the FedShield data warehouse (a single DuckDB file) and audit the load.

    python scripts/build_warehouse.py                       # data/warehouse/fedshield.duckdb from data/processed/hi-medium-v1
    python scripts/build_warehouse.py --version hi-medium-v1 --db data/warehouse/fedshield.duckdb

Star-style layout (all built from the six frozen Parquet files; raw account strings stay out of the fact table, which holds tokens and ids):
    fact_transaction            31,898,238 rows   one row per transfer, with client, label, scheme, split and period
    fact_case                      274,821 rows   one row per case (2,721 positive, 272,100 matched negative)
    bridge_case_transaction      1,876,432 rows   which transfers make up each case
    dim_account                  2,087,786 rows   bank, account number, entity, token, ids
    dim_bank_client                122,333 rows   bank -> region -> pseudo-branch client
    dim_scheme                       2,756 rows   laundering schemes (type, time span, group, split)
    etl_audit                   one row per load: source file, SHA-256, rows expected / loaded, match flag, UTC time, git commit
    v_split_summary, v_client_summary, v_scheme_type_summary   views used for monitoring and the demo

The load fails (exit 1) if a source file does not match the manifest checksum or any loaded row count differs from the manifest, so a
broken load never reaches the warehouse unnoticed. It is idempotent: the database file is rebuilt from scratch each time.
"""
import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import duckdb

from fedshield.utils.config import REPO_ROOT, get_paths
from fedshield.utils.io import git_commit
from fedshield.utils.logging import get_logger

log = get_logger("warehouse")

# table -> (source parquet, SELECT list)   (None = every column)
TABLES = {
    "fact_transaction": ("transactions_v1.parquet",
                         "txn_id, timestamp, sender_tok, receiver_tok, sender_aid, receiver_aid, from_bank_idx, to_bank_idx, "
                         "amount_received, receiving_currency, amount_paid, payment_currency, payment_format, is_laundering, "
                         "from_client, to_client, cross_client, scenario_id, group_id, label_kind, split_fedshield, split_egressy, period"),
    "fact_case": ("cases.parquet", None),
    "bridge_case_transaction": ("case_transactions.parquet", None),
    "dim_account": ("accounts_v1.parquet", None),
    "dim_bank_client": ("bank_clients.parquet", None),
    "dim_scheme": ("scenarios_v1.parquet", None),
}
ORDER = {"fact_transaction": "txn_id", "fact_case": "case_id", "bridge_case_transaction": "case_id, txn_id", "dim_scheme": "scenario_id"}

VIEWS = {
    "v_split_summary": """SELECT split_fedshield AS split, count(*) AS transactions, sum(is_laundering) AS laundering,
                              round(100.0 * sum(is_laundering) / count(*), 4) AS laundering_pct
                          FROM fact_transaction GROUP BY 1 ORDER BY 1""",
    "v_client_summary": """SELECT c.client_name AS client, count(*) AS transactions, sum(f.is_laundering) AS laundering,
                              round(100.0 * sum(f.is_laundering) / count(*), 4) AS laundering_pct,
                              round(100.0 * avg(CASE WHEN f.cross_client THEN 1 ELSE 0 END), 1) AS cross_client_pct
                           FROM fact_transaction f JOIN (SELECT DISTINCT client_id, client_name FROM dim_bank_client) c ON c.client_id = f.from_client
                           GROUP BY 1 ORDER BY 1""",
    "v_scheme_type_summary": """SELECT type AS scheme_type, count(*) AS schemes, round(avg(n_txn), 1) AS avg_txns, max(n_txn) AS max_txns
                                FROM dim_scheme GROUP BY 1 ORDER BY 2 DESC, 1""",
}


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="hi-medium-v1")
    ap.add_argument("--db", default=None)
    a = ap.parse_args()
    P = get_paths()
    src_dir = P["processed_dir"] / a.version
    man = json.load(open(P["manifest_dir"] / f"{a.version}_manifest.json"))
    db_path = Path(a.db) if a.db else REPO_ROOT / "data" / "warehouse" / "fedshield.duckdb"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    con = duckdb.connect(str(db_path))
    con.execute("PRAGMA threads=8")
    con.execute("CREATE TABLE etl_audit (table_name VARCHAR, source_file VARCHAR, source_sha256 VARCHAR, sha256_ok BOOLEAN, "
                "rows_expected BIGINT, rows_loaded BIGINT, rows_match BOOLEAN, load_seconds DOUBLE, loaded_utc VARCHAR, dataset_version VARCHAR, git_commit VARCHAR)")
    bad = 0
    for table, (fname, cols) in TABLES.items():
        t = time.time()
        src = src_dir / fname
        meta = man["files"][fname]
        digest = sha256(src)
        sha_ok = digest == meta["sha256"]
        order = f" ORDER BY {ORDER[table]}" if table in ORDER else ""
        con.execute(f"CREATE TABLE {table} AS SELECT {cols or '*'} FROM read_parquet('{src}'){order}")
        n = con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        ok = n == meta["rows"]
        bad += (not ok) + (not sha_ok)
        con.execute("INSERT INTO etl_audit VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    [table, fname, digest, sha_ok, meta["rows"], n, ok, round(time.time() - t, 1),
                     datetime.now(timezone.utc).isoformat(timespec="seconds"), a.version, git_commit()])
        log.info("%-24s %12s rows  sha256 %s  rows %s  (%.0fs)", table, f"{n:,}", "OK" if sha_ok else "MISMATCH", "OK" if ok else "MISMATCH", time.time() - t)
    for name, sql in VIEWS.items():
        con.execute(f"CREATE VIEW {name} AS {sql}")
    con.close()
    size = db_path.stat().st_size / 1e9
    print(f"warehouse: {db_path} ({size:.2f} GB), {len(TABLES)} tables, {len(VIEWS)} views, audit rows {len(TABLES)}")
    if bad:
        sys.exit(f"warehouse load failed: {bad} checksum or row-count mismatch(es), see etl_audit")


if __name__ == "__main__":
    main()
