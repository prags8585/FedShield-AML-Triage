"""The Multi-GNN input adapter must reproduce IBM's format_kaggle_files.py exactly.

`official_reference` is a line-for-line port of the official loop (dict ids by first appearance, '%f' amounts, seconds since the
first day's midnight + 10, stable sort by Timestamp); the adapter works on the cleaned Parquet with DuckDB. Both outputs are parsed
and compared value by value.
"""
import csv
import io
from datetime import datetime

import pandas as pd

from fedshield.data.clean import clean_transactions

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("make_multignn_input", Path(__file__).resolve().parents[1] / "scripts" / "make_multignn_input.py")
adapter = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(adapter)

HEADER = "Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,Amount Paid,Payment Currency,Payment Format,Is Laundering"
ROWS = [  # deliberately: unsorted times, ties in one minute, padded bank codes, account shared by two banks, tiny Bitcoin amounts
    "2022/09/01 00:20,010,8000EBD30,010,8000EBD30,3697.34,US Dollar,3697.34,US Dollar,Reinvestment,0",
    "2022/09/01 00:06,021174,800737690,012,80011F990,2848.96,Euro,2848.96,Euro,ACH,1",
    "2022/09/01 00:06,0010,8000AAAA0,010,8000EBD30,0.00000123,Bitcoin,0.00000123,Bitcoin,Bitcoin,0",
    "2022/09/01 00:00,03208,8000F4580,001,8000F5340,0.01,US Dollar,0.01,US Dollar,Cheque,0",
    "2022/09/01 00:06,012,80011F990,021174,800737690,5738987.96,Yuan,5738987.96,Yuan,ACH,1",
    "2022/09/02 23:59,001,8000F5340,03208,8000F4580,1234567890.126,Euro,1234567890.125,US Dollar,Wire,0",
    "2022/09/01 00:00,00220,8007A5B70,0220,8007A5B70,100,US Dollar,100,US Dollar,Cash,0",
    "2022/09/03 07:30,01490,81211BC00,0142574,81211BC00,12.5,Euro,12.5,Euro,Credit Card,0",
]


def official_reference(raw_csv):
    rows = list(csv.reader(open(raw_csv)))[1:]
    currency, fmt, account = {}, {}, {}

    def gv(name, coll):
        if name not in coll:
            coll[name] = len(coll)
        return coll[name]

    first, lines = None, []
    for i, r in enumerate(rows):
        ts_s, from_bank, from_acct, to_bank, to_acct, amt_recv, rcur, amt_paid, pcur, pfmt, lab = r
        dt = datetime.strptime(ts_s, "%Y/%m/%d %H:%M")
        if first is None:
            first = datetime(dt.year, dt.month, dt.day).timestamp() - 10
        ts = dt.timestamp() - first
        cur1, cur2 = gv(rcur, currency), gv(pcur, currency)
        f = gv(pfmt, fmt)
        fid, tid = gv(from_bank + from_acct, account), gv(to_bank + to_acct, account)
        lines.append("%d,%d,%d,%d,%f,%d,%f,%d,%d,%d" % (i, fid, tid, ts, float(amt_paid), cur2, float(amt_recv), cur1, f, int(lab)))
    df = pd.read_csv(io.StringIO(adapter.HEADER + "\n" + "\n".join(lines)))
    return df.sort_values("Timestamp", kind="stable").reset_index(drop=True)


def test_adapter_matches_official_script(tmp_path):
    raw = tmp_path / "raw.csv"
    raw.write_text(HEADER + "\n" + "\n".join(ROWS) + "\n")
    clean_transactions(raw, tmp_path / "clean.parquet")
    out = tmp_path / "formatted_transactions.csv"
    adapter.build(tmp_path / "clean.parquet", out)
    got = pd.read_csv(out)
    want = official_reference(raw)
    assert list(got.columns) == list(want.columns)
    pd.testing.assert_frame_equal(got, want, check_exact=True)
    assert got["Amount Received"].min() == 0.000001          # 0.00000123 is rounded to 6 decimals, as in the official pipeline


def test_limit_keeps_only_first_rows(tmp_path):
    raw = tmp_path / "raw.csv"
    raw.write_text(HEADER + "\n" + "\n".join(ROWS) + "\n")
    clean_transactions(raw, tmp_path / "clean.parquet")
    adapter.build(tmp_path / "clean.parquet", tmp_path / "f.csv", limit=3)
    got = pd.read_csv(tmp_path / "f.csv")
    assert len(got) == 3 and set(got.EdgeID) == {0, 1, 2}
