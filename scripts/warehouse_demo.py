"""Run the demonstration queries against the FedShield warehouse and save the results.

    python scripts/warehouse_demo.py                     # prints results and writes results/warehouse/demo_queries.md
"""
import time
from pathlib import Path

import duckdb

from fedshield.utils.config import REPO_ROOT

DB = REPO_ROOT / "data" / "warehouse" / "fedshield.duckdb"
OUT = REPO_ROOT / "results" / "warehouse"
QUERIES = [
    ("Q1 Load audit: every table, checksum and row count",
     "SELECT table_name, rows_expected, rows_loaded, sha256_ok, rows_match FROM etl_audit ORDER BY rows_loaded DESC"),
    ("Q2 Laundering by split (view v_split_summary)", "SELECT * FROM v_split_summary"),
    ("Q3 Pseudo-branch clients (view v_client_summary)", "SELECT * FROM v_client_summary"),
    ("Q4 Cases per split and label",
     "SELECT split, sum(label) AS positive_cases, sum(1 - label) AS negative_cases FROM fact_case GROUP BY 1 ORDER BY 1"),
    ("Q5 Positive test cases by scheme type (fact_case)",
     "SELECT scenario_type, count(*) AS cases FROM fact_case WHERE label = 1 AND split = 'test' GROUP BY 1 ORDER BY 2 DESC, 1"),
    ("Q6 Join across three tables: the transfers of one case",
     "SELECT c.case_id, t.txn_id, t.timestamp, t.payment_format, round(t.amount_paid, 2) AS amount_paid, t.is_laundering "
     "FROM fact_case c JOIN bridge_case_transaction b USING (case_id) JOIN fact_transaction t USING (txn_id) "
     "WHERE c.case_id = 'P00006' ORDER BY t.timestamp LIMIT 4"),
    ("Q7 Integrity check: transfers that belong to cases of two splits (must be 0)",
     "SELECT count(*) AS offending_transfers FROM (SELECT b.txn_id FROM bridge_case_transaction b JOIN fact_case c USING (case_id) "
     "GROUP BY b.txn_id HAVING count(DISTINCT c.split) > 1)"),
]


def md(df):
    cols = list(df.columns)
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    rows += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def main():
    con = duckdb.connect(str(DB), read_only=True)
    lines = ["# Warehouse demo queries", f"Database: {DB.name}", ""]
    for title, sql in QUERIES:
        t = time.time()
        df = con.execute(sql).df()
        dt = time.time() - t
        print(f"\n== {title}  ({dt * 1000:.0f} ms)\n{df.to_string(index=False)}")
        lines += [f"## {title}", "", f"`{sql}`", "", md(df), "", f"({len(df)} rows, {dt * 1000:.0f} ms)", ""]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "demo_queries.md").write_text("\n".join(lines))
    print("\nwrote", OUT / "demo_queries.md")


if __name__ == "__main__":
    main()
