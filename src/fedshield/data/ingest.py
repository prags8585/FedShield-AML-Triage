"""Step 1.1: verify raw files and write the data manifest (immutable raw data)."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_DATASET = "HI-Medium"


def raw_files(dataset: str):
    return [f"{dataset}_Trans.csv", f"{dataset}_accounts.csv", f"{dataset}_Patterns.txt"]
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


def build_manifest(raw_dir, dataset: str = DEFAULT_DATASET) -> dict:
    raw_dir = Path(raw_dir)
    files = []
    for name in raw_files(dataset):
        p = raw_dir / name
        if not p.exists():
            raise FileNotFoundError(p)
        files.append({"file": name, "bytes": p.stat().st_size,
                      "lines": count_lines(p), "sha256": sha256_file(p)})
    with open(raw_dir / raw_files(dataset)[0]) as f:
        header = f.readline().strip().split(",")
    if header != EXPECTED_HEADER:
        raise ValueError(f"Unexpected transaction header: {header}")
    return {"dataset": dataset, "license": "CDLA-Sharing-1.0 (data)",
            "source": "https://github.com/IBM/AML-Data",
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "files": files}


def write_manifest(raw_dir, out_path, dataset: str = DEFAULT_DATASET) -> dict:
    """Write the raw-file manifest. If a manifest already exists and describes the same files (size, line count, SHA-256),
    it is left untouched, so re-running the pipeline does not dirty Git with a new timestamp."""
    m = build_manifest(raw_dir, dataset)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        old = json.load(open(out_path))
        if old.get("dataset") == m["dataset"] and old.get("files") == m["files"]:
            return old
    with open(out_path, "w") as f:
        json.dump(m, f, indent=2)
    return m
