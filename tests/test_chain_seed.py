"""Tests baselines/chain_seed.py with a fake trainer: it must WAIT while the first seed's process is alive, then start the second seed in its own folder
without touching the first, and send the phone alerts (captured by a local HTTP server instead of ntfy.sh)."""
import json
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
from test_gin_notebook import FAKE_MAIN  # noqa: E402


def _server(box):
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            box.append((self.path, self.rfile.read(int(self.headers["Content-Length"])).decode()))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *a):
            pass
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_chain_waits_then_starts_second_seed(tmp_path):
    fake = tmp_path / "fake_multi"
    fake.mkdir()
    (fake / "main.py").write_text(FAKE_MAIN)
    shutil.copy(ROOT / "baselines" / "multi_gnn" / "model_settings.json", fake / "model_settings.json")
    data = tmp_path / "data" / "Medium_HI"
    data.mkdir(parents=True)
    (data / "formatted_transactions.csv").write_text("EdgeID\n")
    out = tmp_path / "out"
    (out / "seed_1").mkdir(parents=True)
    seed1_files = {"metrics.json": "{}"}

    # a stand-in for the running first seed: its command line contains "run_gin", it ends after 6 s and then writes finished metrics
    metrics1 = out / "seed_1" / "metrics.json"
    dummy = subprocess.Popen([sys.executable, "-c", "import time, json, sys; time.sleep(6); open(sys.argv[1], 'w').write(json.dumps({'finished': True, 'epochs_completed': 100}))",
                              str(metrics1), "run_gin_stand_in"])
    (out / "launch.json").write_text(json.dumps({"pid": dummy.pid, "command": ["x", "--sampler-workers", "0", "--eval-workers", "0"]}))

    box = []
    srv = _server(box)
    env = {**__import__("os").environ, "FEDSHIELD_MULTIGNN_DIR": str(fake), "FEDSHIELD_REQUIRE_GPU": "0"}
    t0 = time.time()
    r = subprocess.run([sys.executable, str(ROOT / "baselines" / "chain_seed.py"), "--seed", "2", "--epochs", "3", "--out-root", str(out), "--data-dir", str(tmp_path / "data"),
                        "--topic", "t-test", "--ntfy-url", f"http://127.0.0.1:{srv.server_address[1]}", "--progress-every", "1", "--check-seconds", "1"],
                       env=env, capture_output=True, text=True, timeout=240)
    srv.shutdown()
    assert r.returncode == 0, r.stdout + r.stderr
    assert time.time() - t0 > 6                                           # it waited for the first seed
    started = json.loads((out / "launch_seed2.json").read_text())
    assert started["command"][started["command"].index("--sampler-workers") + 1] == "0"                   # copied from seed 1
    m2 = json.loads((out / "seed_2" / "metrics.json").read_text())
    assert m2["finished"] and m2["epochs_completed"] == 3 and m2["seed"] == 2
    assert json.loads(metrics1.read_text()) == {"finished": True, "epochs_completed": 100}                  # seed 1 untouched
    texts = [b for _, b in box]
    assert any("Chain armed" in t for t in texts)
    assert any("Seed 1 FINISHED" in t and "Starting seed 2" in t for t in texts)
    assert any("epoch 1 done" in t for t in texts) and any("Seed 2 FINISHED" in t for t in texts)
    assert all(p == "/t-test" for p, _ in box)

    again = subprocess.run([sys.executable, str(ROOT / "baselines" / "chain_seed.py"), "--seed", "2", "--out-root", str(out), "--check-seconds", "1"],
                           env=env, capture_output=True, text=True, timeout=60)
    assert "refusing to overwrite" in again.stdout                        # a second start never overwrites seed 2


def test_dry_run_changes_nothing(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "baselines" / "chain_seed.py"), "--dry-run", "--out-root", str(tmp_path / "o"), "--data-dir", str(tmp_path)],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and "waits for" in r.stdout and not (tmp_path / "o").exists()


def test_workers_are_copied_from_the_first_seed(tmp_path):
    out = tmp_path / "o"
    out.mkdir()
    (out / "launch.json").write_text(json.dumps({"pid": 1, "command": ["x", "--sampler-workers", "7", "--eval-workers", "3"]}))
    r = subprocess.run([sys.executable, str(ROOT / "baselines" / "chain_seed.py"), "--dry-run", "--out-root", str(out), "--data-dir", str(tmp_path)],
                       capture_output=True, text=True, timeout=60)
    assert "--sampler-workers 7 --eval-workers 3" in r.stdout
