#!/usr/bin/env python
"""Writes notebooks/05_fed_transformer_run.ipynb (run in Colab connected to the lab GPU, or in any Jupyter started from the project's environment)."""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Federated Temporal Transformer: AML case benchmark (HI-Medium)
Trains the Transformer **centralized**, **local only**, **federated (FedAvg, FedProx)** and on pooled-but-split cases, 5 seeds each, next to three
gradient-boosting reference models. Training runs in a **hidden background process** (`scripts/fed_launcher.py`) with phone alerts:
this notebook starts and watches it, so closing the page does not stop the training. A case is a laundering scheme (positive) or a matched benign neighbourhood (negative); a branch only sees the
transactions its own banks sent. Safe to run again: finished runs are skipped. Choices (stopping round, score threshold, how branch scores are
combined) use validation only.
""")
code("""
import hashlib, json, os, subprocess, sys, shutil, time
from datetime import datetime
from pathlib import Path
import pandas as pd
from IPython.display import Markdown, display


def find_repo():
    here = [Path.cwd(), *Path.cwd().parents]
    for p in [Path(os.environ["FEDSHIELD_REPO"])] if os.environ.get("FEDSHIELD_REPO") else here:
        if (p / "scripts" / "run_fed_transformer.py").exists():
            return p
    raise RuntimeError("Open this notebook from inside the FedShield repository (folder with scripts/run_fed_transformer.py).")


REPO = find_repo()
sys.path.insert(0, str(REPO / "src"))
from fedshield.eval import report

SEEDS = [int(x) for x in os.environ.get("FEDSHIELD_NB_SEEDS", "0,1,2,3,4").split(",")]
SETTINGS = ["centralized", "fedavg", "fedprox", "local", "centralized_fragments"]
ROUNDS = os.environ.get("FEDSHIELD_NB_ROUNDS")                       # None = the value in configs/fed_transformer.yaml
DATA = Path(os.environ.get("FEDSHIELD_NB_DATA", REPO / "data" / "views" / "case_sequences_v1.npz"))
OUT = Path(os.environ.get("FEDSHIELD_NB_OUT", REPO / "results" / "runs" / "fed_transformer"))
TOPIC = os.environ.get("FEDSHIELD_NB_TOPIC", "")                     # phone alerts: put your ntfy topic between the LAST pair of quotes
ALERT_EVERY = 1                                                      # alert after every this many finished runs (25 runs in total)
POLL_SECONDS = int(os.environ.get("FEDSHIELD_NB_POLL", 30))
print("repository", REPO, "| seeds", SEEDS, "| output", OUT, "| phone alerts", "on" if TOPIC else "OFF")
""")
md("## 1. Machine and data")
code("""
import torch
gpu = torch.cuda.is_available()
display(pd.DataFrame({"item": ["python", "torch", "GPU", "started"], "value": [sys.version.split()[0], torch.__version__,
        torch.cuda.get_device_name(0) if gpu else "none", f"{datetime.now():%Y-%m-%d %H:%M}"]}))
if os.environ.get("FEDSHIELD_REQUIRE_GPU", "1") != "0":
    assert gpu, "PyTorch cannot see a GPU: start Jupyter from the .venv-gpu environment (baselines/lab_notebook.ps1)."
assert DATA.exists(), f"missing {DATA}: put case_sequences_v1.npz into data/views/"
meta_file = DATA.with_suffix(".meta.json")
sha = hashlib.sha256(DATA.read_bytes()).hexdigest()
meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
if meta:
    assert meta["sha256"] == sha, "the data file differs from the one that was built; copy it again"
display(pd.DataFrame(list({**meta, "sha256": sha, "checksum matches build record": bool(meta)}.items()), columns=["data", "value"]))
""")
md("## 2. Settings (configs/fed_transformer.yaml)")
code("""print((REPO / "configs" / "fed_transformer.yaml").read_text())""")
md("""
## 3. Start the training
One hidden background process runs the three reference models and then every setting for every seed. Safe to run twice: a job that is going is left
alone, and finished runs are skipped.
""")
code("""
import psutil
LAUNCH = OUT / "launch.json"


def is_alive():
    if not LAUNCH.exists():
        return False
    try:
        p = psutil.Process(json.loads(LAUNCH.read_text())["pid"])
        return p.is_running() and p.status() != psutil.STATUS_ZOMBIE and "fed_launcher" in " ".join(p.cmdline())
    except (psutil.Error, ValueError, KeyError):
        return False


def all_done():
    return all((OUT / s / f"seed_{k}" / "metrics.json").exists() for s in SETTINGS for k in SEEDS)


def launch():
    if is_alive():
        return print("The job is already running (pid", json.loads(LAUNCH.read_text())["pid"], "). Use the next cell to watch it.")
    status = OUT / "status.json"
    if all_done() and status.exists() and json.loads(status.read_text())["ok"]:
        return print("All runs are already finished.")
    OUT.mkdir(parents=True, exist_ok=True)
    status.unlink(missing_ok=True)
    cmd = [sys.executable, str(REPO / "scripts" / "fed_launcher.py"), "--data", str(DATA), "--out", str(OUT), "--seeds", *map(str, SEEDS),
           "--settings", *SETTINGS, "--alert-every", str(ALERT_EVERY)] + (["--topic", TOPIC] if TOPIC else []) + (["--rounds", ROUNDS] if ROUNDS else [])
    if os.environ.get("FEDSHIELD_REQUIRE_GPU", "1") == "0":
        cmd += ["--device", "cpu"]
    kw = dict(cwd=REPO, stdin=subprocess.DEVNULL, stdout=open(OUT / "launcher.out", "a"), stderr=subprocess.STDOUT,
              env=dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1"))
    if os.name == "nt":
        kw["creationflags"] = 0x08000000 | 0x00000200        # CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP: no window that could be closed by accident
    else:
        kw["start_new_session"] = True
    proc = subprocess.Popen(cmd, **kw)
    LAUNCH.write_text(json.dumps({"pid": proc.pid, "started": datetime.now().isoformat(timespec="seconds"), "command": [c if c != TOPIC or not TOPIC else "<topic>" for c in cmd]}, indent=2))
    print(f"started at {datetime.now():%Y-%m-%d %H:%M:%S}, pid {proc.pid}")


launch()
""")
md("""
## 4. Watch
One cell per run: **done** (with its validation AUPRC), **running** (latest round) or **waiting**. It refreshes until the job ends.
**Stopping this cell does not stop the training.** After a disconnect, reconnect and run all cells again.
""")
code("""
import re
from IPython.display import clear_output


def snapshot():
    text = (OUT / "run.log").read_text(encoding="utf-8", errors="replace") if (OUT / "run.log").exists() else ""
    rounds = {}
    for m in re.finditer(r"^(\\w+) seed (\\d+) (.*?)(?:round|epoch) (\\d+):.*?validation AUPRC ([0-9.]+)", text, re.M):
        rounds[m[1], int(m[2])] = f"running: {m[3]}round {m[4]}, validation {m[5]}"
    table = {}
    for s in SETTINGS:
        for k in SEEDS:
            f = OUT / s / f"seed_{k}" / "metrics.json"
            if f.exists():
                table.setdefault(f"seed {k}", {})[s] = f"done {json.loads(f.read_text())['val_auprc']:.4f}"
            else:
                table.setdefault(f"seed {k}", {})[s] = rounds.get((s, k), "waiting") if is_alive() else "not finished"
    n = sum((OUT / s / f"seed_{k}" / "metrics.json").exists() for s in SETTINGS for k in SEEDS)
    print(f"{datetime.now():%a %d %b %H:%M:%S} | {n} of {len(SETTINGS) * len(SEEDS)} runs finished | job {'running' if is_alive() else 'not running'}")
    display(pd.DataFrame(table).T)
    print(chr(10).join(text.splitlines()[-5:]))


try:
    while True:
        clear_output(wait=True)
        snapshot()
        if (OUT / "status.json").exists() or not is_alive():
            break
        time.sleep(POLL_SECONDS)
    status = json.loads((OUT / "status.json").read_text()) if (OUT / "status.json").exists() else {"ok": False, "error": "the job ended without a status (see launcher.out)"}
    assert status["ok"], f"the job stopped: {status.get('error')}. Last lines are in {OUT / 'run.log'}"
    print("finished:", status)
except KeyboardInterrupt:
    print("Stopped watching. The training continues in the background; run the cell again to watch.")
""")

md("## 5. Results (test split)")
code("""
runs = report.write(OUT, OUT / "results.md", OUT / "results.png")
display(Markdown((OUT / "results.md").read_text(encoding="utf-8")))
""")
code("""
fig = report.figure(runs)
display(fig)
import matplotlib.pyplot as plt
plt.close(fig)
""")
md("## 6. Learning curves (validation, one line per setting, first seed)")
code("""
fig, ax = plt.subplots(figsize=(9, 4.2), dpi=130)
for name, color in (("centralized", "#2a78d6"), ("centralized_fragments", "#8a8f98"), ("fedavg", "#eb6834"), ("fedprox", "#1baf7a")):
    f = OUT / name / f"seed_{SEEDS[0]}" / "history.json"
    if f.exists():
        h = json.loads(f.read_text())
        ax.plot([x["round"] for x in h], [x["val_auprc"] for x in h], color=color, linewidth=2, label=name)
ax.set_xlabel("round / epoch"); ax.set_ylabel("case-level AUPRC (validation)"); ax.legend(frameon=False)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
display(fig); plt.close(fig)
""")
md("""
## 7. Evidence
What left each branch in the federated runs (only weight tensors and scalar numbers; the server refuses anything else), and one row per run.
""")
code("""
f = OUT / "fedavg" / f"seed_{SEEDS[0]}" / "comms_log.json"
display(pd.DataFrame(json.loads(f.read_text())).head(6))
rows = []
for m in sorted(OUT.glob("*/seed_*/metrics.json")):
    r, d = json.loads(m.read_text()), m.parent
    info = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
    rows.append({"setting": r["setting"], "seed": r["seed"], "rounds": r.get("rounds_run"), "seconds": r.get("train_seconds"), "GPU": info.get("gpu_name"),
                 "finished": f"{datetime.fromtimestamp(m.stat().st_mtime):%m-%d %H:%M}", "metrics sha256": hashlib.sha256(m.read_bytes()).hexdigest()[:16]})
pd.set_option("display.max_rows", 100)
display(pd.DataFrame(rows))
""")
md("## 8. Back up")
code("""
z = shutil.make_archive(str(REPO / "fed_transformer_results"), "zip", OUT)
print(z, f"({Path(z).stat().st_size / 2**20:.1f} MB)")
""")

md("## Stop on purpose\nRun `stop_run()` to end the background job; finished runs stay finished.")
code("""
def stop_run():
    if not is_alive():
        return print("nothing is running")
    root = psutil.Process(json.loads(LAUNCH.read_text())["pid"])
    for p in [*root.children(recursive=True), root]:
        p.kill()
    print("stopped")
# stop_run()      # remove the leading '#' to stop the job
""")

nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
out = Path(__file__).resolve().parents[1] / "notebooks" / "05_fed_transformer_run.ipynb"
nbf.write(nb, out)
print("wrote", out, f"({len(cells)} cells)")
