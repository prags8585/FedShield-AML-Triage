"""D1 (Final): pseudo-branch clients = region groups derived from bank names.

Bank names look like 'Germany Bank #945' (country-coded banks) or 'National Bank of Laramie'
(unnamed pattern = US/domestic). Three clients: US-domestic, Europe, RestOfWorld.
Branches are SIMULATED from bank names in a synthetic dataset; they are not observed branches.
"""
import re

import pandas as pd

CLIENT_NAMES = {0: "US-domestic", 1: "Europe", 2: "RestOfWorld"}
EUROPE = {"Germany", "Switzerland", "France", "UK", "Italy", "Spain", "Netherlands", "Belgium",
          "Greece", "Portugal", "Austria", "Ireland", "Finland", "Russia"}
_PAT = re.compile(r"^(.*) Bank #\d+$")
US_REGION = "US/other(named)"


def region_of(bank_name: str) -> str:
    m = _PAT.match(bank_name)
    return m.group(1) if m else US_REGION


def client_of_region(region: str) -> int:
    if region == US_REGION:
        return 0
    return 1 if region in EUROPE else 2


def build_bank_clients(accounts: pd.DataFrame) -> pd.DataFrame:
    """accounts: columns bank_id, bank_name. Returns one row per bank with its client."""
    b = accounts[["bank_id", "bank_name"]].drop_duplicates()
    if not b.bank_id.is_unique:
        raise ValueError("a bank_id maps to more than one bank_name")
    b = b.assign(region=b.bank_name.map(region_of))
    b["client_id"] = b.region.map(client_of_region).astype("int8")
    b["client_name"] = b.client_id.map(CLIENT_NAMES)
    return b.reset_index(drop=True)
