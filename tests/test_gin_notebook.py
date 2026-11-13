"""Executes notebooks/03_gin_100epoch_run.ipynb end to end with a FAKE trainer (no GPU, no real data) to prove every cell works:
launch in the background, live monitoring, result, comparison, backup zip. The real run uses the same cells with the real trainer."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
FAKE_MAIN = '''
import argparse, time
from datetime import datetime
ap = argparse.ArgumentParser()
for a in ("--data", "--model", "--seed", "--n_epochs"): ap.add_argument(a)
for f in ("--testing", "--save_model", "--unique_name"): ap.add_argument(f, action="store_true")
a = ap.parse_args()
ts = lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S,%f")[:-3]
for e in range(int(a.n_epochs)):
    time.sleep(1.2)
    v = 0.30 + 0.02 * e
    print(f"{ts()} [INFO ] Train F1: {v - 0.05:.4f}", flush=True)
    print(f"{ts()} [INFO ] Validation F1: {v:.4f}", flush=True)
    print(f"{ts()} [INFO ] Test F1: {v + 0.01:.4f}", flush=True)
'''


def test_notebook_runs_end_to_end(tmp_path):
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_gin_notebook.py")], check=True, capture_output=True)
    nb = nbformat.read(ROOT / "notebooks" / "03_gin_100epoch_run.ipynb", 4)
    fake = tmp_path / "fake_multi"
    fake.mkdir()
    (fake / "main.py").write_text(FAKE_MAIN)
    shutil.copy(ROOT / "baselines" / "multi_gnn" / "model_settings.json", fake / "model_settings.json")
    data = tmp_path / "data" / "Medium_HI"
    data.mkdir(parents=True)
    (data / "formatted_transactions.csv").write_text("EdgeID\n")
    run = "gin_nb_test"
    out = ROOT / "results" / "runs" / run
    shutil.rmtree(out, ignore_errors=True)
    env = {"FEDSHIELD_MULTIGNN_DIR": str(fake), "FEDSHIELD_REQUIRE_GPU": "0", "FEDSHIELD_NB_EPOCHS": "4", "FEDSHIELD_NB_POLL": "1",
           "FEDSHIELD_NB_VERIFY": "0", "FEDSHIELD_NB_RUN": run, "FEDSHIELD_NB_DATA": str(tmp_path / "data"),
           "FEDSHIELD_NB_SAMPLER": "0", "FEDSHIELD_NB_EVAL": "0"}
    os.environ.update(env)
    try:
        NotebookClient(nb, timeout=180, kernel_name="python3", resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
        errors = [o for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if o.output_type == "error"]
        assert not errors, errors
        text = "\n".join(o.get("text", "") + str(o.get("data", {}).get("text/plain", "")) for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []))
        assert "FINISHED" in text and "4 / 4" in text
        pngs = sum(1 for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if "image/png" in o.get("data", {}))
        assert pngs >= 2                                                   # live view + comparison chart
        assert (ROOT / f"{run}_results.zip").exists()
    finally:
        shutil.rmtree(out, ignore_errors=True)
        (ROOT / f"{run}_results.zip").unlink(missing_ok=True)
        for k in env:
            os.environ.pop(k, None)
