"""Executes notebooks/05_fed_transformer_run.ipynb from top to bottom on made-up cases (CPU, one seed, two rounds)."""
from pathlib import Path

import pytest

pytest.importorskip("torch")
nbformat = pytest.importorskip("nbformat")
nbclient = pytest.importorskip("nbclient")

from test_fed_transformer import make_npz  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_notebook_runs(tmp_path, monkeypatch):
    data = make_npz(tmp_path / "d.npz")
    for k, v in {"FEDSHIELD_REPO": ROOT, "FEDSHIELD_NB_DATA": data, "FEDSHIELD_NB_OUT": tmp_path / "out", "FEDSHIELD_NB_SEEDS": "0",
                 "FEDSHIELD_NB_ROUNDS": "2", "FEDSHIELD_REQUIRE_GPU": "0", "FEDSHIELD_NB_POLL": "1"}.items():
        monkeypatch.setenv(k, str(v))
    zip_path = ROOT / "fed_transformer_results.zip"
    existed = zip_path.exists()
    nb = nbformat.read(ROOT / "notebooks" / "05_fed_transformer_run.ipynb", as_version=4)
    nbclient.NotebookClient(nb, timeout=600, kernel_name="python3").execute(cwd=str(ROOT))
    assert (tmp_path / "out" / "results.md").exists() and (tmp_path / "out" / "fedavg" / "seed_0" / "comms_log.json").exists()
    if not existed:
        zip_path.unlink()
