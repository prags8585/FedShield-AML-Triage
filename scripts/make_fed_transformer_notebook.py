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
gradient-boosting reference models. A case is a laundering scheme (positive) or a matched benign neighbourhood (negative); a branch only sees the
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
TOPIC = os.environ.get("FEDSHIELD_NB_TOPIC", "")                     # optional phone alert per finished run: your ntfy topic between the quotes
print("repository", REPO, "| seeds", SEEDS, "| output", OUT)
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
md("## 3. Reference models (CPU, about a minute)")
code("""
def stream(cmd, show=lambda line: True, on_line=None):
    p = subprocess.Popen([sys.executable, "-u", *cmd], cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                         env=dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1"))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "run.log", "a", encoding="utf-8") as log:
        for line in p.stdout:
            log.write(line); log.flush()
            if show(line):
                print(line, end="", flush=True)
            if on_line:
                on_line(line)
    assert p.wait() == 0, f"the command failed; see {OUT / 'run.log'}"


stream([str(REPO / "scripts" / "run_case_baselines.py"), "--data", str(DATA), "--out", str(OUT), "--seeds", *map(str, SEEDS)])
""")
md("""
## 4. Train the Transformer
One line is printed every 5th round and one when a run finishes (every round is in `run.log`). If the page disconnects, reconnect and run all
cells again: finished runs are skipped.
""")
code("""
import re, urllib.request


def alert(line):
    if TOPIC and line.startswith("DONE"):
        try:
            urllib.request.urlopen(urllib.request.Request(f"https://ntfy.sh/{TOPIC}", data=line.strip().encode()), timeout=10)
        except Exception as e:
            print("alert not sent:", e)


every5 = lambda line: line.startswith(("DONE", "device")) or "already finished" in line or "Error" in line or bool(re.search(r"(round|epoch) (1|\\d*[05]):", line))
cmd = [str(REPO / "scripts" / "run_fed_transformer.py"), "--data", str(DATA), "--out", str(OUT), "--seeds", *map(str, SEEDS), "--settings", *SETTINGS]
if ROUNDS:
    cmd += ["--rounds", ROUNDS]
stream(cmd, show=every5, on_line=alert)
alert("DONE: all Transformer runs finished")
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

nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
out = Path(__file__).resolve().parents[1] / "notebooks" / "05_fed_transformer_run.ipynb"
nbf.write(nb, out)
print("wrote", out, f"({len(cells)} cells)")
