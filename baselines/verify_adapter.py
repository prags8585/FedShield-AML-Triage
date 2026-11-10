"""Check that scripts/make_multignn_input.py reproduces the OFFICIAL formatting script on real raw data.

    python baselines/verify_adapter.py [--rows 300000]

Runs the unmodified baselines/multi_gnn/format_kaggle_files.py on the first N raw rows, runs our adapter on the same N rows of the
frozen dataset, and compares every value. The official script needs the `datatable` package; where it cannot be imported (e.g.
Apple-silicon Macs) a small pandas stand-in (baselines/tools/datatable_shim) is used for the few calls the script makes.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

from fedshield.utils.config import get_paths

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=300000)
    ap.add_argument("--dataset", default="HI-Medium")
    ap.add_argument("--version", default="hi-medium-v1")
    a = ap.parse_args()
    P = get_paths()
    raw = P["raw_dir"] / f"{a.dataset}_Trans.csv"
    parquet = P["processed_dir"] / a.version / "transactions_v1.parquet"
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        sample = td / "sample_Trans.csv"
        with open(raw) as fin, open(sample, "w") as fout:
            for i, line in enumerate(fin):
                if i > a.rows:
                    break
                fout.write(line)
        shutil.copy(ROOT / "baselines" / "multi_gnn" / "format_kaggle_files.py", td / "format_kaggle_files.py")
        env = dict(os.environ)
        try:
            import datatable  # noqa: F401
            real = True
        except ImportError:
            real = False
            env["PYTHONPATH"] = str(ROOT / "baselines" / "tools" / "datatable_shim") + os.pathsep + env.get("PYTHONPATH", "")
        print(f"official script on the first {a.rows:,} raw rows (datatable: {'real library' if real else 'pandas stand-in'}) ...", flush=True)
        subprocess.run([sys.executable, "format_kaggle_files.py", str(sample)], cwd=td, env=env, check=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / "make_multignn_input.py"), "--parquet", str(parquet), "--out", str(td / "adapter.csv"),
                        "--limit", str(a.rows)], check=True, cwd=ROOT)
        o, m = pd.read_csv(td / "formatted_transactions.csv"), pd.read_csv(td / "adapter.csv")
    same_cols = list(o.columns) == list(m.columns)
    bad = {c: int((o[c].values != m[c].values).sum()) for c in o.columns} if same_cols and len(o) == len(m) else "shape mismatch"
    ok = same_cols and len(o) == len(m) and o.equals(m)
    print(f"rows official/adapter: {len(o):,}/{len(m):,}; mismatching values per column: {bad}")
    print("RESULT:", "IDENTICAL to the official output" if ok else "DIFFERENT, do not use the adapter")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
