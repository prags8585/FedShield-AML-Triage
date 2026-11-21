"""Executes notebooks/04_gin_seeds_3_4_5_run.ipynb end to end with a FAKE trainer: launch of the sequential seeds, live view, results (with the
earlier seeds 1-2 from the repository), dot chart, evidence table, backup zip."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
from test_gin_notebook import FAKE_MAIN  # noqa: E402


def test_seeds_notebook_runs_end_to_end(tmp_path):
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_gin_seeds_notebook.py")], check=True, capture_output=True)
    nb = nbformat.read(ROOT / "notebooks" / "04_gin_seeds_3_4_5_run.ipynb", 4)
    fake = tmp_path / "fake_multi"
    fake.mkdir()
    (fake / "main.py").write_text(FAKE_MAIN)
    shutil.copy(ROOT / "baselines" / "multi_gnn" / "model_settings.json", fake / "model_settings.json")
    data = tmp_path / "data" / "Medium_HI"
    data.mkdir(parents=True)
    (data / "formatted_transactions.csv").write_text("EdgeID\n")
    run = "gin_nb_seeds_test"
    out = ROOT / "results" / "runs" / run
    shutil.rmtree(out, ignore_errors=True)
    env = {"FEDSHIELD_MULTIGNN_DIR": str(fake), "FEDSHIELD_REQUIRE_GPU": "0", "FEDSHIELD_NB_EPOCHS": "100", "FEDSHIELD_NB_POLL": "2", "FEDSHIELD_NB_SEEDS": "3,4",
           "FEDSHIELD_NB_VERIFY": "0", "FEDSHIELD_NB_RUN": run, "FEDSHIELD_NB_DATA": str(tmp_path / "data"), "FEDSHIELD_NB_SAMPLER": "0", "FEDSHIELD_NB_EVAL": "0"}
    # the fake trainer needs few epochs: patch EPOCHS in the notebook's launch only through the env (fake trainer honours --n_epochs)
    env["FEDSHIELD_NB_EPOCHS"] = "3"
    os.environ.update(env)
    try:
        NotebookClient(nb, timeout=400, kernel_name="python3", resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
        errors = [o for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if o.output_type == "error"]
        assert not errors, errors
        text = "\n".join(str(o.get("text", "")) + str(o.get("data", {}).get("text/plain", "")) for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []))
        assert text.count("finished") >= 2 and "3 / 3" in text
        pngs = sum(1 for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if "image/png" in o.get("data", {}))
        assert pngs >= 3                                                   # live view, dot chart (needs the earlier seeds), comparison
        assert "earlier run" in text and "this notebook" in text           # seeds 1-2 from the repo next to the new seeds
        assert (ROOT / f"{run}_results.zip").exists()
        for s in (3, 4):
            assert (out / f"seed_{s}" / "metrics.json").exists()
    finally:
        shutil.rmtree(out, ignore_errors=True)
        (ROOT / f"{run}_results.zip").unlink(missing_ok=True)
        for k in env:
            os.environ.pop(k, None)
