"""Make a small, valid sample of the official input (every k-th transaction) for a 2-minute smoke test of the official code.

    python baselines/make_sample.py --src data/multignn/Medium_HI/formatted_transactions.csv --out data/multignn_sample/Medium_HI/formatted_transactions.csv --every 50
Rows keep their original timestamps, so the sample still spans all days (the official split is by day).
"""
import argparse
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--every", type=int, default=50)
a = ap.parse_args()
df = pd.read_csv(a.src)
s = df[df["EdgeID"] % a.every == 0]
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
s.to_csv(a.out, index=False)
print(f"sample: {len(s):,} of {len(df):,} rows, {int(s['Is Laundering'].sum()):,} laundering, written to {a.out}")
