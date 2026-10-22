import pandas as pd
import pytest

from fedshield.data.clean import clean_transactions
from fedshield.data.patterns import link_to_transactions, parse_patterns

HEADER = "Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,Amount Paid,Payment Currency,Payment Format,Is Laundering\n"
ROWS = ("2022/09/01 00:20,010,8000EBD30,010,8000EBD30,3697.34,US Dollar,3697.34,US Dollar,Reinvestment,0\n"
        "2022/09/01 00:06,021174,800737690,012,80011F990,2848.96,Euro,2848.96,Euro,ACH,1\n"
        "2022/09/01 00:06,021174,800737690,012,80011F990,2848.96,Euro,2848.96,Euro,ACH,1\n")
PAT = ("BEGIN LAUNDERING ATTEMPT - FAN-OUT:  Max 16-degree Fan-Out\n"
       "2022/09/01 00:06,021174,800737690,012,80011F990,2848.96,Euro,2848.96,Euro,ACH,1\n"
       "END LAUNDERING ATTEMPT - FAN-OUT\n")


def test_clean_keeps_text_ids_and_all_rows(tmp_path):
    csv = tmp_path / "t.csv"
    csv.write_text(HEADER + ROWS)
    stats = clean_transactions(csv, tmp_path / "t.parquet")
    df = pd.read_parquet(tmp_path / "t.parquet")
    assert stats["input_rows"] == stats["output_rows"] == 3
    assert df.loc[0, "from_bank"] == "010"          # raw padded code preserved
    assert df.loc[0, "from_bank_id"] == "10"        # canonical key strips padding ('010' == '0010' == bank 10)
    assert df["timestamp"].notna().all() and df["is_laundering"].tolist() == [0, 1, 1]


def test_pattern_parse_and_link(tmp_path):
    csv, pat = tmp_path / "t.csv", tmp_path / "p.txt"
    csv.write_text(HEADER + ROWS)
    pat.write_text(PAT)
    clean_transactions(csv, tmp_path / "t.parquet")
    scen, lines = parse_patterns(pat)
    assert scen.loc[0, "type"] == "FAN-OUT" and scen.loc[0, "n_lines"] == 1
    link = link_to_transactions(lines, tmp_path / "t.parquet")
    assert len(link) == 2 and link["txn_id"].notna().all()   # duplicate row -> visible as 2 matches


def test_pattern_malformed(tmp_path):
    pat = tmp_path / "p.txt"
    pat.write_text("BEGIN LAUNDERING ATTEMPT - CYCLE: x\n")
    with pytest.raises(ValueError):
        parse_patterns(pat)
