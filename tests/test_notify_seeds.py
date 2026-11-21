"""baselines/notify_seeds.py with fake seeds: progress, per-seed finish and 'all done' alerts, captured by a local HTTP server instead of ntfy.sh."""
import json
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
from test_gin_notebook import FAKE_MAIN  # noqa: E402


def test_alerts_for_two_seeds(tmp_path):
    box = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            box.append(self.rfile.read(int(self.headers["Content-Length"])).decode())
            self.send_response(200)
            self.end_headers()

        def log_message(self, *a):
            pass
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    fake = tmp_path / "fake"
    fake.mkdir()
    (fake / "main.py").write_text(FAKE_MAIN)
    shutil.copy(ROOT / "baselines" / "multi_gnn" / "model_settings.json", fake / "model_settings.json")
    (tmp_path / "data" / "Medium_HI").mkdir(parents=True)
    (tmp_path / "data" / "Medium_HI" / "formatted_transactions.csv").write_text("EdgeID\n")
    out = tmp_path / "out"
    out.mkdir()
    env = {**__import__("os").environ, "FEDSHIELD_MULTIGNN_DIR": str(fake), "FEDSHIELD_REQUIRE_GPU": "0"}
    runner = subprocess.Popen([sys.executable, str(ROOT / "baselines" / "run_seeds.py"), "--data-dir", str(tmp_path / "data"), "--seeds", "3", "4", "--parallel", "1",
                               "--epochs", "3", "--out-root", str(out), "--stagger-seconds", "0"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    (out / "launch_seeds.json").write_text(json.dumps({"pid": runner.pid}))
    r = subprocess.run([sys.executable, str(ROOT / "baselines" / "notify_seeds.py"), "--out-root", str(out), "--seeds", "3", "4", "--topic", "t",
                        "--ntfy-url", f"http://127.0.0.1:{srv.server_address[1]}", "--progress-every", "1", "--check-seconds", "1"],
                       env=env, capture_output=True, text=True, timeout=240)
    runner.wait(timeout=60)
    srv.shutdown()
    assert r.returncode == 0, r.stdout + r.stderr
    assert any("Watching seeds 3, 4" in t for t in box)
    assert any("Seed 3: epoch 1 done" in t for t in box)
    assert any("Seed 3 FINISHED" in t and "1/2" in t for t in box)
    assert any("Seed 4 FINISHED" in t and "2/2" in t for t in box)
    assert any("ALL 2 SEEDS DONE" in t for t in box)
