"""Step 1.2/1.3: clean raw CSVs to typed Parquet with DuckDB.

Rules (documented, meaning-preserving):
- the raw header repeats `Account`; columns are named explicitly by position
- bank / account / entity ids stay TEXT (leading zeros and alphanumerics matter)
- timestamps parsed to TIMESTAMP; amounts to DOUBLE; label to INTEGER
- nothing is dropped: every input row appears in the output with a `txn_id` (1-based file row)
- bank codes in the transactions file are zero-padded inconsistently ('010' and '0010' are both
  bank 10; 58 such pairs). `from_bank_id` / `to_bank_id` are the canonical keys (leading zeros
  stripped) and match `accounts.bank_id`. The raw padded codes are kept as `from_bank` / `to_bank`.
  ALWAYS use the *_id columns for banks, clients and joins.
- exact repeated rows are KEPT (identical-after-conversion rows are not proof of error)
"""
from pathlib import Path

import duckdb

TXN_COLS = ["timestamp", "from_bank", "sender_account", "to_bank", "receiver_account",
            "amount_received", "receiving_currency", "amount_paid", "payment_currency",
            "payment_format", "is_laundering"]


def clean_transactions(raw_csv, out_parquet) -> dict:
    raw_csv, out_parquet = str(raw_csv), Path(out_parquet)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    cols = ", ".join(f"'{c}': 'VARCHAR'" for c in TXN_COLS)
    con.execute(f"""
        CREATE TEMP VIEW raw AS
        SELECT *, row_number() OVER () AS txn_id
        FROM read_csv('{raw_csv}', header=false, skip=1, columns={{{cols}}},
                      delim=',', quote='"', parallel=false)
    """)
    con.execute(f"""
        COPY (
          SELECT txn_id,
                 TRY_STRPTIME(trim(timestamp), '%Y/%m/%d %H:%M')  AS timestamp,
                 trim(from_bank)            AS from_bank,
                 trim(sender_account)       AS sender_account,
                 trim(to_bank)              AS to_bank,
                 trim(receiver_account)     AS receiver_account,
                 coalesce(nullif(ltrim(trim(from_bank), '0'), ''), '0') AS from_bank_id,
                 coalesce(nullif(ltrim(trim(to_bank), '0'), ''), '0')   AS to_bank_id,
                 TRY_CAST(amount_received AS DOUBLE) AS amount_received,
                 trim(receiving_currency)   AS receiving_currency,
                 TRY_CAST(amount_paid AS DOUBLE)     AS amount_paid,
                 trim(payment_currency)     AS payment_currency,
                 trim(payment_format)       AS payment_format,
                 TRY_CAST(is_laundering AS INTEGER)  AS is_laundering
          FROM raw ORDER BY txn_id
        ) TO '{out_parquet}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)
    q = lambda s: con.execute(s).fetchone()
    raw_n = q("SELECT count(*) FROM raw")[0]
    out = f"read_parquet('{out_parquet}')"
    stats = {
        "input_rows": raw_n,
        "output_rows": q(f"SELECT count(*) FROM {out}")[0],
        "bad_timestamp": q(f"SELECT count(*) FROM {out} WHERE timestamp IS NULL")[0],
        "bad_amount": q(f"SELECT count(*) FROM {out} WHERE amount_received IS NULL OR amount_paid IS NULL")[0],
        "bad_label": q(f"SELECT count(*) FROM {out} WHERE is_laundering NOT IN (0,1) OR is_laundering IS NULL")[0],
        "null_text": q(f"SELECT count(*) FROM {out} WHERE from_bank IS NULL OR sender_account IS NULL OR to_bank IS NULL OR receiver_account IS NULL OR payment_format IS NULL")[0],
    }
    if stats["input_rows"] != stats["output_rows"]:
        raise RuntimeError(f"Row loss during cleaning: {stats}")
    return stats


def clean_accounts(raw_csv, out_parquet) -> dict:
    out_parquet = Path(out_parquet)
    con = duckdb.connect()
    con.execute(f"""
        COPY (
          SELECT trim("Bank Name") AS bank_name, trim("Bank ID") AS bank_id,
                 trim("Account Number") AS account_number,
                 trim("Entity ID") AS entity_id, trim("Entity Name") AS entity_name
          FROM read_csv('{raw_csv}', header=true, all_varchar=true)
        ) TO '{out_parquet}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)
    n = con.execute(f"SELECT count(*) FROM read_parquet('{out_parquet}')").fetchone()[0]
    dup = con.execute(f"SELECT count(*) - count(DISTINCT account_number) FROM read_parquet('{out_parquet}')").fetchone()[0]
    return {"rows": n, "duplicate_account_numbers": dup}
