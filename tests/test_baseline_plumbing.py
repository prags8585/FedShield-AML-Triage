"""End-to-end test of the baseline glue (launcher, per-seed runner, log parsing, aggregation) with a FAKE trainer.

The real trainer (IBM's main.py) needs PyTorch/PyG and a GPU; here a tiny script prints the same log lines, so everything around it
is tested before lab time is spent: parallel seeds, per-seed folders and configs, log -> metrics.json, aggregation vs the paper.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAKE_MAIN = '''
import argparse, time
from datetime import datetime
ap = argparse.ArgumentParser()
for a in ("--data", "--model", "--seed", "--n_epochs"): ap.add_argument(a)
ap.add_argument("--testing", action="store_true")
ap.add_argument("--save_model", action="store_true")
ap.add_argument("--unique_name", action="store_true")
a = ap.parse_args()
import os
assert os.path.exists("data_config.json") and os.path.exists("model_settings.json")
seed, epochs = int(a.seed), int(a.n_epochs)
ts = lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S,%f")[:-3]
for e in range(epochs):
    time.sleep(0.05)
    val = 0.40 + 0.01 * e + 0.001 * seed          # improves every epoch
    print(f"{ts()} [INFO ] Train F1: {val - 0.1:.4f}", flush=True)
    print(f"{ts()} [INFO ] Validation F1: {val:.4f}", flush=True)
    print(f"{ts()} [INFO ] Test F1: {val + 0.02:.4f}", flush=True)
'''


def test_fake_trainer_end_to_end(tmp_path):
    fake = tmp_path / "fake_multi"
    fake.mkdir()
    (fake / "main.py").write_text(FAKE_MAIN)
    shutil.copy(ROOT / "baselines" / "multi_gnn" / "model_settings.json", fake / "model_settings.json")
    data = tmp_path / "data" / "Medium_HI"
    data.mkdir(parents=True)
    (data / "formatted_transactions.csv").write_text("EdgeID\n")
    out = tmp_path / "runs"
    env = {"FEDSHIELD_MULTIGNN_DIR": str(fake), "FEDSHIELD_REQUIRE_GPU": "0", "PATH": "/usr/bin:/bin"}
    r = subprocess.run([sys.executable, str(ROOT / "baselines" / "run_seeds.py"), "--data-dir", str(tmp_path / "data"), "--seeds", "1", "2", "3",
                        "--parallel", "2", "--epochs", "5", "--out-root", str(out), "--stagger-seconds", "0"],
                       env={**__import__("os").environ, **env}, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    for s in (1, 2, 3):
        m = json.loads((out / f"seed_{s}" / "metrics.json").read_text())
        assert m["finished"] and m["epochs_completed"] == 5 and m["seed"] == s
        assert abs(m["official_rule"]["test_f1"] - (0.40 + 0.04 + 0.001 * s + 0.02)) < 1e-9      # last epoch improved on validation
        assert (out / f"seed_{s}" / "data_config.json").exists() and (out / f"seed_{s}" / "model_settings.json").exists()
    table = tmp_path / "gin_repro.md"
    a = subprocess.run([sys.executable, str(ROOT / "baselines" / "aggregate_gin.py"), "--out-root", str(out), "--table-out", str(table)],
                       capture_output=True, text=True)
    assert a.returncode == 1                                  # ~46% is far from the published 42.20: the gate must say NO
    assert "NO" in table.read_text() and (out / "summary.json").exists()
    again = subprocess.run([sys.executable, str(ROOT / "baselines" / "run_gin.py"), "--data-dir", str(tmp_path / "data"), "--seed", "1",
                            "--out-root", str(out)], env={**__import__("os").environ, **env}, capture_output=True, text=True)
    assert "already finished" in again.stdout                 # finished seeds are skipped on re-run
