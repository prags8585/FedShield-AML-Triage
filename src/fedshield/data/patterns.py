"""Step 1.4: parse <dataset>_Patterns.txt into scenarios and link lines to transactions."""
import re
from pathlib import Path

import duckdb
import pandas as pd

BEGIN = re.compile(r"^BEGIN LAUNDERING ATTEMPT - ([A-Z\-]+)\s*:?\s*(.*)$")
END = re.compile(r"^END LAUNDERING ATTEMPT - ([A-Z\-]+)")
LINE_COLS = ["timestamp", "from_bank", "sender_account", "to_bank", "receiver_account",
             "amount_received", "receiving_currency", "amount_paid", "payment_currency",
             "payment_format", "is_laundering"]


def parse_patterns(path):
    """Return (scenarios_df, lines_df). Raises on malformed nesting."""
    scenarios, lines, cur = [], [], None
    with open(path, newline="") as f:
        for ln, raw in enumerate(f, 1):
            s = raw.strip()
            if not s:
                continue
            m = BEGIN.match(s)
            if m:
                if cur is not None:
                    raise ValueError(f"line {ln}: BEGIN inside open scenario")
                cur = {"scenario_id": len(scenarios) + 1, "type": m.group(1),
                       "detail": m.group(2).strip(), "begin_line": ln, "n_lines": 0}
                continue
            m = END.match(s)
            if m:
                if cur is None or m.group(1) != cur["type"]:
                    raise ValueError(f"line {ln}: END without matching BEGIN")
                cur["end_line"] = ln
                scenarios.append(cur)
                cur = None
                continue
            if cur is None:
                raise ValueError(f"line {ln}: transaction outside a scenario")
            parts = s.split(",")
            if len(parts) != len(LINE_COLS):
                raise ValueError(f"line {ln}: expected {len(LINE_COLS)} fields, got {len(parts)}")
            lines.append({"scenario_id": cur["scenario_id"], "pattern_line": ln, **dict(zip(LINE_COLS, parts))})
            cur["n_lines"] += 1
    if cur is not None:
        raise ValueError("file ended inside an open scenario")
    return pd.DataFrame(scenarios), pd.DataFrame(lines)


def link_to_transactions(lines_df, txn_parquet):
    """Match each pattern line to cleaned transactions on ALL fields. Returns one row per
    (pattern line, matching transaction); a line matching 0 or >1 transactions is visible."""
    con = duckdb.connect()
    con.register("pl", lines_df)
    q = f"""
      SELECT p.scenario_id, p.pattern_line, t.txn_id
      FROM (SELECT scenario_id, pattern_line,
                   TRY_STRPTIME(trim(timestamp), '%Y/%m/%d %H:%M') AS ts,
                   trim(from_bank) fb, trim(sender_account) sa, trim(to_bank) tb, trim(receiver_account) ra,
                   TRY_CAST(amount_received AS DOUBLE) ar, trim(receiving_currency) rc,
                   TRY_CAST(amount_paid AS DOUBLE) ap, trim(payment_currency) pc,
                   trim(payment_format) pf, TRY_CAST(is_laundering AS INTEGER) il FROM pl) p
      LEFT JOIN read_parquet('{txn_parquet}') t
        ON t.timestamp=p.ts AND t.from_bank=p.fb AND t.sender_account=p.sa AND t.to_bank=p.tb
       AND t.receiver_account=p.ra AND t.amount_received=p.ar AND t.receiving_currency=p.rc
       AND t.amount_paid=p.ap AND t.payment_currency=p.pc AND t.payment_format=p.pf
       AND t.is_laundering=p.il
    """
    return con.execute(q).df()
