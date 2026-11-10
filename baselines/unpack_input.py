"""Unpack the downloaded GIN input (formatted_transactions.csv.gz) and verify its checksum.

    python baselines/unpack_input.py <dir with the .gz and .meta.json> [--out data/multignn/Medium_HI]
The .gz and formatted_transactions.csv.meta.json come from the private GitHub release `gin-input-v1`.
"""
import argparse
import gzip
import hashlib
import json
import shutil
from pathlib import Path


def sha256(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("--out", default="data/multignn/Medium_HI")
a = ap.parse_args()
src, out = Path(a.src), Path(a.out)
out.mkdir(parents=True, exist_ok=True)
meta = json.loads((src / "formatted_transactions.csv.meta.json").read_text())
dest = out / "formatted_transactions.csv"
with gzip.open(src / "formatted_transactions.csv.gz", "rb") as fi, open(dest, "wb") as fo:
    shutil.copyfileobj(fi, fo, 1 << 22)
ok = sha256(dest) == meta["sha256"]
shutil.copy(src / "formatted_transactions.csv.meta.json", out / "formatted_transactions.csv.meta.json")
print(f"{dest}: {dest.stat().st_size:,} bytes, {meta['rows']:,} rows, {meta['nodes']:,} nodes; checksum {'OK' if ok else 'MISMATCH'}")
raise SystemExit(0 if ok else 1)
