"""Build manifest + cleaned Parquet + scenario tables for HI-Small (Steps 1.1-1.4).
Usage: python scripts/build_data.py
"""
import json
import time

from fedshield.data.clean import clean_accounts, clean_transactions
from fedshield.data.ingest import DATASET, RAW_FILES, write_manifest
from fedshield.data.patterns import link_to_transactions, parse_patterns
from fedshield.utils.config import get_paths
from fedshield.utils.logging import get_logger

log = get_logger("build_data")


def main():
    P = get_paths()
    raw, interim = P["raw_dir"], P["interim_dir"]
    interim.mkdir(parents=True, exist_ok=True)

    t = time.time()
    m = write_manifest(raw, P["manifest_dir"] / f"{DATASET}_manifest.json")
    log.info("manifest written (%.0fs): %s", time.time() - t, [(f["file"], f["lines"]) for f in m["files"]])

    t = time.time()
    s = clean_transactions(raw / RAW_FILES[0], interim / "transactions_cleaned.parquet")
    log.info("transactions cleaned (%.0fs): %s", time.time() - t, s)
    a = clean_accounts(raw / RAW_FILES[1], interim / "accounts.parquet")
    log.info("accounts cleaned: %s", a)

    scen, lines = parse_patterns(raw / RAW_FILES[2])
    link = link_to_transactions(lines, interim / "transactions_cleaned.parquet")
    scen.to_parquet(interim / "scenarios.parquet", index=False)
    link.to_parquet(interim / "scenario_txn_links.parquet", index=False)
    per_line = link.groupby("pattern_line")["txn_id"].agg(lambda x: x.notna().sum())
    summary = {"scenarios": len(scen), "pattern_lines": len(lines),
               "lines_matching_0_txns": int((per_line == 0).sum()),
               "lines_matching_1_txn": int((per_line == 1).sum()),
               "lines_matching_gt1_txns": int((per_line > 1).sum())}
    log.info("patterns: %s", summary)
    with open(interim / "build_summary.json", "w") as f:
        json.dump({"clean": s, "accounts": a, "patterns": summary}, f, indent=2, default=int)


if __name__ == "__main__":
    main()
