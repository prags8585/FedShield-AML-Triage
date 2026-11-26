#!/usr/bin/env python
"""Runs the whole Transformer experiment as one background job with phone alerts (started by notebook 05; can also be run by hand).

    python scripts/fed_launcher.py --topic <ntfy topic>

Runs the reference models, then run_fed_transformer.py, as child processes; everything they print goes to <out>/run.log. Alerts (ntfy.sh): start,
every <alert-every> finished runs, all done, and STOPPED with the last error line if a child fails. <out>/status.json records the outcome.
Finished runs are skipped, so starting it again after a stop continues where it left off.
"""
import argparse
import json
import os
import subprocess
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = ["centralized", "fedavg", "fedprox", "local", "centralized_fragments"]


def keep_awake():
    """Windows: ask the OS not to sleep while this process lives (no admin rights needed)."""
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data" / "views" / "case_sequences_v1.npz"))
    ap.add_argument("--out", default=str(ROOT / "results" / "runs" / "fed_transformer"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--settings", nargs="+", default=SETTINGS)
    ap.add_argument("--rounds", type=int)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--topic", default="")
    ap.add_argument("--alert-every", type=int, default=1, help="send an alert after every this many finished runs")
    ap.add_argument("--ntfy-url", default="https://ntfy.sh")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "status.json").unlink(missing_ok=True)
    total = len(a.seeds) * len(a.settings)
    log = open(out / "run.log", "a", encoding="utf-8")

    def say(line):
        log.write(line.rstrip("\n") + "\n")
        log.flush()

    def alert(text):
        say(f"{datetime.now():%Y-%m-%d %H:%M:%S}  alert: {text}")
        if a.topic:
            try:
                req = urllib.request.Request(f"{a.ntfy_url.rstrip('/')}/{a.topic}", data=text.encode("ascii", "replace"),
                                             headers={"Title": "FedShield Transformer"}, method="POST")
                urllib.request.urlopen(req, timeout=20).read()
            except Exception as e:                       # a network problem must never stop the training
                say(f"could not send the alert ({e})")

    def child(cmd, finished):
        p = subprocess.Popen([sys.executable, "-u", *cmd], cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace", env=dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1"))
        last = ""
        for line in p.stdout:
            say(line)
            last = line.strip() or last
            if line.startswith("DONE") or "already finished" in line:
                finished.append(line)
                if line.startswith("DONE") and len(finished) % a.alert_every == 0:
                    alert(f"{len(finished)}/{total} runs done. {line[5:].strip()}")
        if p.wait() != 0:
            raise RuntimeError(f"{Path(cmd[0]).name} ended with code {p.returncode}: {last[:200]}")

    keep_awake()
    finished = []
    common = ["--data", a.data, "--out", a.out, "--seeds", *map(str, a.seeds)]
    try:
        alert(f"Started: {total} Transformer runs ({len(a.settings)} settings x {len(a.seeds)} seeds). Alert every {a.alert_every} finished run(s).")
        child([str(ROOT / "scripts" / "run_case_baselines.py"), *common], [])
        extra = (["--rounds", str(a.rounds)] if a.rounds else []) + ["--device", a.device]
        child([str(ROOT / "scripts" / "run_fed_transformer.py"), *common, "--settings", *a.settings, *extra], finished)
        done = len(list(out.glob("[!b]*/seed_*/metrics.json")))
        (out / "status.json").write_text(json.dumps({"ok": True, "runs_done": done, "runs_expected": total, "ended": datetime.now().isoformat(timespec="seconds")}), encoding="utf-8")
        alert(f"ALL DONE: {done}/{total} Transformer runs finished.")
    except BaseException as e:
        (out / "status.json").write_text(json.dumps({"ok": False, "error": str(e), "ended": datetime.now().isoformat(timespec="seconds")}), encoding="utf-8")
        alert(f"STOPPED after {len(finished)}/{total} runs: {e}. Check the PC.")
        raise


if __name__ == "__main__":
    main()
