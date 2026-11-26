#!/usr/bin/env python
"""Writes notebooks/06_fed_queue_run.ipynb: start the unattended experiment queue on the lab PC and watch it."""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Experiment queue (unattended)
1 main Transformer run, 2 graph model on the same cases, 3 removing feature groups, 4 federated settings and unequal branches. A **hidden
background process** (`scripts/fed_queue.py`) does the work and sends phone alerts, so the page can be closed. Safe to run again: a queue that
is going is left alone and finished runs are skipped. It also continues the run of notebook 05 (waiting for it first if it is still going).
""")
code("""
import json, os, subprocess, sys
from datetime import datetime
from pathlib import Path
import psutil, torch
from IPython.display import Markdown, display

REPO = next(p for p in ([Path(os.environ["FEDSHIELD_REPO"])] if os.environ.get("FEDSHIELD_REPO") else [Path.cwd(), *Path.cwd().parents])
            if (p / "scripts" / "fed_queue.py").exists())
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]
import fed_queue

TOPIC = os.environ.get("FEDSHIELD_NB_TOPIC", "")      # phone alerts: put your ntfy topic between the LAST pair of quotes
ALERT_EVERY = 5                                       # alert after every this many finished runs, plus after every step
SEEDS = [int(x) for x in os.environ.get("FEDSHIELD_NB_SEEDS", "0,1,2,3,4").split(",")]
RUNS = Path(os.environ.get("FEDSHIELD_NB_RUNS", REPO / "results" / "runs"))
DATA = Path(os.environ.get("FEDSHIELD_NB_DATA", REPO / "data" / "views" / "case_sequences_v1.npz"))
EXTRA = os.environ.get("FEDSHIELD_NB_EXTRA", "").split()
assert DATA.exists(), f"missing {DATA}"
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
assert gpu or os.environ.get("FEDSHIELD_REQUIRE_GPU", "1") == "0", "PyTorch cannot see a GPU"
print(f"{datetime.now():%Y-%m-%d %H:%M} | GPU {gpu} | torch {torch.__version__} | phone alerts {'on' if TOPIC else 'OFF'}")
for i, (folder, extra, settings) in enumerate(fed_queue.steps(), 1):
    print(f"{i:2d}. {folder:28s} {len(settings) * len(SEEDS):3d} runs  {' '.join(extra)}")
""")
md("## Start")
code("""
QDIR = RUNS / "queue"
LAUNCH = QDIR / "launch.json"


def is_alive():
    try:
        p = psutil.Process(json.loads(LAUNCH.read_text())["pid"])
        return p.is_running() and p.status() != psutil.STATUS_ZOMBIE and "fed_queue" in " ".join(p.cmdline())
    except (psutil.Error, OSError, ValueError, KeyError):
        return False


def start():
    if is_alive():
        return print("The queue is already running, pid", json.loads(LAUNCH.read_text())["pid"])
    QDIR.mkdir(parents=True, exist_ok=True)
    (QDIR / "status.json").unlink(missing_ok=True)
    cmd = [sys.executable, str(REPO / "scripts" / "fed_queue.py"), "--data", str(DATA), "--runs", str(RUNS), "--seeds", *map(str, SEEDS),
           "--alert-every", str(ALERT_EVERY), *EXTRA] + (["--topic", TOPIC] if TOPIC else [])
    kw = dict(cwd=REPO, stdin=subprocess.DEVNULL, stdout=open(QDIR / "queue.out", "a"), stderr=subprocess.STDOUT,
              env=dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1"))
    if os.name == "nt":
        kw["creationflags"] = 0x08000000 | 0x00000200        # no console window that could be closed by accident
    else:
        kw["start_new_session"] = True
    p = subprocess.Popen(cmd, **kw)
    LAUNCH.write_text(json.dumps({"pid": p.pid, "started": datetime.now().isoformat(timespec="seconds")}))
    print(f"queue started {datetime.now():%Y-%m-%d %H:%M:%S}, pid {p.pid}")


start()
""")
md("## Status (run this cell any time, also on Monday)")
code("""
log = QDIR / "queue.log"
print(f"{datetime.now():%a %d %b %H:%M} | queue {'running' if is_alive() else 'not running'}")
for folder, _, settings in fed_queue.steps():
    n = sum((RUNS / folder / s / f"seed_{k}" / "metrics.json").exists() for s in settings for k in SEEDS)
    print(f"{folder:28s} {n:3d} / {len(settings) * len(SEEDS)}")
if (QDIR / "status.json").exists():
    print((QDIR / "status.json").read_text())
print(chr(10).join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-6:]) if log.exists() else "no log yet")
""")
md("## Results so far")
code("""
fed_queue.summary(RUNS)
display(Markdown((RUNS / "all_experiments.md").read_text(encoding="utf-8")))
""")
md("## Stop on purpose")
code("""
def stop_queue():
    if is_alive():
        root = psutil.Process(json.loads(LAUNCH.read_text())["pid"])
        for p in [*root.children(recursive=True), root]:
            p.kill()
        print("stopped")
# stop_queue()      # remove the leading '#' to stop
""")

nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
out = Path(__file__).resolve().parents[1] / "notebooks" / "06_fed_queue_run.ipynb"
nbf.write(nb, out)
print("wrote", out)
