"""The background launcher: alerts (captured by a local HTTP server instead of ntfy.sh), status file, resume, and a STOPPED alert on failure."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")

from test_chain_seed import _server          # noqa: E402
from test_fed_transformer import make_npz    # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def run(tmp_path, data, box_url, *extra):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "fed_launcher.py"), "--data", str(data), "--out", str(tmp_path / "out"), "--seeds", "0",
                           "--settings", "centralized", "fedavg", "--rounds", "2", "--device", "cpu", "--topic", "t-test", "--ntfy-url", box_url, *extra],
                          capture_output=True, text=True, timeout=300)


def test_alerts_status_resume_and_failure(tmp_path):
    data, box = make_npz(tmp_path / "d.npz"), []
    srv = _server(box)
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    r = run(tmp_path, data, url)
    assert r.returncode == 0, r.stdout + r.stderr
    texts = [b for _, b in box]
    assert texts[0].startswith("Started: 2") and "1/2 runs done" in texts[1] and "ALL DONE: 2/2" in texts[-1] and len(texts) == 4
    assert json.loads((tmp_path / "out" / "status.json").read_text())["ok"]
    box.clear()
    assert run(tmp_path, data, url).returncode == 0                      # second start: everything skipped
    assert len(box) == 2 and "ALL DONE: 2/2" in box[-1][1]
    box.clear()
    assert run(tmp_path, tmp_path / "missing.npz", url, "--seeds", "7").returncode != 0
    srv.shutdown()
    assert box[-1][1].startswith("STOPPED") and not json.loads((tmp_path / "out" / "status.json").read_text())["ok"]
