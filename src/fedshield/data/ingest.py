"""Step 1.1: verify raw files and write the data manifest (immutable raw data)."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

DATASET = "HI-Small"
RAW_FILES = [f"{DATASET}_Trans.csv", f"{DATASET}_accounts.csv", f"{DATASET}_Patterns.txt"]
EXPECTED_HEADER = ["Timestamp", "From Bank", "Account", "To Bank", "Account",
                   "Amount Received", "Receiving Currency", "Amount Paid",
                   "Payment Currency", "Payment Format", "Is Laundering"]


def sha256_file(path, chunk=1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def count_lines(path) -> int:
    n = 0
    with open(path, "rb") as f:
        while block := f.read(1 << 22):
            n += block.count(b"\n")
    return n


def build_manifest(raw_dir) -> dict:
    raw_dir = Path(raw_dir)
    files = []
    for name in RAW_FILES:
        p = raw_dir / name
        if not p.exists():
            raise FileNotFoundError(p)
        files.append({"file": name, "bytes": p.stat().st_size,
                      "lines": count_lines(p), "sha256": sha256_file(p)})
    with open(raw_dir / RAW_FILES[0]) as f:
        header = f.readline().strip().split(",")
    if header != EXPECTED_HEADER:
        raise ValueError(f"Unexpected transaction header: {header}")
    return {"dataset": DATASET, "license": "CDLA-Sharing-1.0 (data)",
            "source": "https://github.com/IBM/AML-Data",
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "files": files}


def write_manifest(raw_dir, out_path) -> dict:
    m = build_manifest(raw_dir)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(m, f, indent=2)
    return m
