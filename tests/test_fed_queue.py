"""The unattended queue: graph model, feature removal, skew, waiting, retry-and-continue on failure, summary, and notebook 06."""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from fedshield.data.views import DROP_GROUPS, Cases                  # noqa: E402
from fedshield.models.case_graph import CaseGraphNet                 # noqa: E402
from test_chain_seed import _server                                  # noqa: E402
from test_fed_transformer import make_npz                            # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_graph_model_ignores_padding_and_order(tmp_path):
    v = Cases(make_npz(tmp_path / "d.npz")).view("train")
    torch.manual_seed(0)
    m = CaseGraphNet(1, 1, d=8, layers=2).eval()
    cont, cat, mask = (torch.from_numpy(x[:8].copy()) for x in (v.cont, v.cat, v.mask))
    a = m(cont, cat, mask)
    cont2, cat2 = cont.clone(), cat.clone()
    cont2[~mask] = 99.0
    cat2[..., 4:][~mask] = 3                                         # junk in padded positions
    assert torch.allclose(a, m(cont2, cat2, mask), atol=1e-5)
    n = int(mask[0].sum())
    flip = torch.arange(mask.shape[1])
    flip[:n] = torch.arange(n - 1, -1, -1)
    assert torch.allclose(a[:1], m(cont[:1, flip], cat[:1, flip], mask[:1, flip]), atol=1e-5)   # a graph has no edge order


def test_dropping_a_group_zeroes_it(tmp_path):
    data = make_npz(tmp_path / "d.npz")
    full, cut = Cases(data).view("train"), Cases(data, drop=("amounts", "accounts")).view("train")
    for g in ("amounts", "accounts"):
        cont_cols, cat_cols = DROP_GROUPS[g]
        assert not cut.cont[..., list(cont_cols)].any() and not cut.cat[..., list(cat_cols)].any() if cat_cols else not cut.cont[..., list(cont_cols)].any()
    assert np.array_equal(full.cont[..., 2], cut.cont[..., 2])


def test_skew_changes_only_training(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_fed_transformer as r
    c = Cases(make_npz(tmp_path / "d.npz"))
    a, b = r.Party("x", c, 1, "cpu", ("train", "val")), r.Party("x", c, 1, "cpu", ("train", "val"), "label")
    assert b.views["train"].y.sum() < a.views["train"].y.sum() and (b.views["train"].y == 0).sum() == (a.views["train"].y == 0).sum()
    assert len(a.views["val"]) == len(b.views["val"])


def test_queue_runs_every_step_and_survives_a_failure(tmp_path):
    data, box = make_npz(tmp_path / "d.npz"), []
    srv = _server(box)
    runs = tmp_path / "runs"
    dummy = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)", "fed_launcher_stand_in"])       # a "main run" still going
    (runs / "fed_transformer").mkdir(parents=True)
    (runs / "fed_transformer" / "launch.json").write_text(json.dumps({"pid": dummy.pid}))
    (runs / "study").mkdir()
    (runs / "study" / "without_time").write_text("a file where a folder is needed: this step must fail")
    t0 = time.time()
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "fed_queue.py"), "--data", str(data), "--runs", str(runs), "--seeds", "0", "--rounds", "1",
                        "--device", "cpu", "--topic", "t", "--ntfy-url", f"http://127.0.0.1:{srv.server_address[1]}", "--wait-seconds", "1", "--alert-every", "5"],
                       capture_output=True, text=True, timeout=600)
    srv.shutdown()
    assert r.returncode == 0, r.stdout + r.stderr
    assert time.time() - t0 > 4
    status = json.loads((runs / "queue" / "status.json").read_text())
    assert status["failed_steps"] == ["study/without_time"] and status["runs_done"] == status["runs_expected"] - 3
    texts = [b for _, b in box]
    assert any("Waiting for the main run" in t for t in texts) and texts[-1].startswith("QUEUE FINISHED")
    assert "skew_label" in (runs / "all_experiments.md").read_text()              # the step after the failed one still ran
    assert (tmp_path / "fed_all_results.zip").exists() and (runs / "fed_transformer" / "results.md").exists()


def test_notebook_06_starts_and_reports(tmp_path, monkeypatch):
    nbformat, nbclient = pytest.importorskip("nbformat"), pytest.importorskip("nbclient")
    data = make_npz(tmp_path / "d.npz")
    for k, v in {"FEDSHIELD_REPO": ROOT, "FEDSHIELD_NB_DATA": data, "FEDSHIELD_NB_RUNS": tmp_path / "runs", "FEDSHIELD_NB_SEEDS": "0",
                 "FEDSHIELD_NB_EXTRA": "--rounds 1 --device cpu --only study/graph_model", "FEDSHIELD_REQUIRE_GPU": "0"}.items():
        monkeypatch.setenv(k, str(v))
    nb = nbformat.read(ROOT / "notebooks" / "06_fed_queue_run.ipynb", as_version=4)
    nbclient.NotebookClient(nb, timeout=300, kernel_name="python3").execute(cwd=str(ROOT))
    for _ in range(120):
        if (tmp_path / "runs" / "queue" / "status.json").exists():
            break
        time.sleep(1)
    assert json.loads((tmp_path / "runs" / "queue" / "status.json").read_text())["ok"]
