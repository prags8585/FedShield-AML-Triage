"""Builds notebooks/03_gin_100epoch_run.ipynb: one notebook that launches, monitors and reports the 100-epoch GIN baseline run.

Usage: python scripts/make_gin_notebook.py
The notebook is NOT executed here (it is meant to be run on the GPU machine, e.g. in Colab with a local runtime).
tests/test_gin_notebook.py executes it end to end with a fake trainer to prove every cell works.
"""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md("""
# FedShield: GIN baseline on AML **HI-Medium**, 100 epochs, seed 1
*DATA 298A, Group 5. Reproduction of the published GIN result (Egressy et al., AAAI 2024, Table 2) with the authors' own code.*

**What this notebook does.** It checks the machine and the data, starts the training run in the background, shows the progress live
(table and learning curve), and at the end reports the result next to the published number. Code, outputs and charts are all in this one file.

| | |
|---|---|
| Model | GIN (graph isomorphism network with edge features), 2 layers, hidden size 66, 38,535 parameters |
| Code | IBM Multi-GNN, unmodified (`baselines/multi_gnn/`, commit `252b025`, Apache-2.0) |
| Data | IBM AMLworld **HI-Medium**: 31,898,238 transactions, 35,230 laundering (0.11%), split by whole days into 61% / 17% / 22% |
| Task | classify each transaction as laundering or not; metric = **minority-class F1** on the test days |
| Run | one seed (1), 100 epochs, one epoch = one pass over the training graph + a full validation and test evaluation |
| Target | **42.20 ± 0.44 %** test F1 (the paper: 5 seeds, 100 epochs). A reproduction checkpoint, not a success threshold for FedShield itself |

**How it is run.** The training is a *separate background process*. This notebook only starts it and reads its log (`train.log`),
so closing the browser tab, or interrupting a cell here, does **not** stop the training. Re-run the monitoring cell at any time.

**Honest limits.** One seed gives one number, not a mean ± standard deviation. The F1 on test days moves by about ±1.5 points from epoch to epoch,
so the epoch is chosen on *validation* F1 (never on test F1), exactly as the official code does.
""")

md("## 1. Setup and settings")
code("""
import json, os, platform, shutil, subprocess, sys, time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import psutil
from IPython.display import Markdown, clear_output, display


def find_repo(start=Path.cwd()):
    for p in [start, *start.parents]:
        if (p / "baselines" / "run_gin.py").exists():
            return p
    raise RuntimeError("Open this notebook from inside the FedShield repository (folder with baselines/run_gin.py).")


REPO = find_repo()
sys.path.insert(0, str(REPO / "src"))
from fedshield.baselines import report                      # charts and tables, built from the training log
from fedshield.baselines.gin import TARGET_MEAN, TARGET_STD, epoch_seconds, official_best

# ---- the settings of this run (change only if you know why) ----
SEED = 1
EPOCHS = int(os.environ.get("FEDSHIELD_NB_EPOCHS", 100))
RUN_NAME = os.environ.get("FEDSHIELD_NB_RUN", "gin_100ep")
DATA_DIR = Path(os.environ.get("FEDSHIELD_NB_DATA", REPO / "data" / "multignn"))
CORES = os.cpu_count() or 8
# Parallel neighbour sampling: the official loader samples every batch on ONE cpu core while the GPU waits.
# These workers only speed that part up; the algorithm and the statistics of the training are unchanged.
SAMPLER_WORKERS = int(os.environ.get("FEDSHIELD_NB_SAMPLER", max(4, min(12, CORES // 3))))     # training loader
EVAL_WORKERS = int(os.environ.get("FEDSHIELD_NB_EVAL", max(2, min(6, CORES // 5))))            # validation / test loaders
POLL_SECONDS = int(os.environ.get("FEDSHIELD_NB_POLL", 300))                                   # refresh period of the live view
FORCE_RESTART = False                                                                          # True: archive an interrupted run and start over

OUT_ROOT = REPO / "results" / "runs" / RUN_NAME
RUN_DIR = OUT_ROOT / f"seed_{SEED}"
STATE = OUT_ROOT / "launch.json"
display(pd.DataFrame({"setting": ["repository", "run name", "seed", "epochs", "data folder", "cpu cores", "sampling workers (train / eval)", "refresh every"],
                      "value": [REPO, RUN_NAME, SEED, EPOCHS, DATA_DIR, CORES, f"{SAMPLER_WORKERS} / {EVAL_WORKERS}", f"{POLL_SECONDS} s"]}))
""")

md("""
## 2. The machine
The run must use the GPU. This cell lists the hardware and software, and **stops** if PyTorch cannot run a real operation on the GPU
(the official code would otherwise fall back to the CPU without saying so).
""")
code("""
info = {"python": sys.version.split()[0], "python executable": sys.executable, "operating system": platform.platform(),
        "cpu cores": CORES, "RAM": f"{psutil.virtual_memory().total / 2**30:.0f} GB"}
gpu_ok = False
try:
    import torch
    info["torch"] = f"{torch.__version__} (CUDA {torch.version.cuda})"
    gpu_ok = torch.cuda.is_available()
    if gpu_ok:
        p = torch.cuda.get_device_properties(0)
        info["GPU"] = f"{p.name}, {p.total_memory / 2**30:.0f} GB"
except ImportError:
    info["torch"] = "NOT INSTALLED"
try:
    import torch_geometric
    info["PyTorch Geometric"] = torch_geometric.__version__
except ImportError:
    info["PyTorch Geometric"] = "NOT INSTALLED"
display(pd.DataFrame(list(info.items()), columns=["item", "value"]))

if os.environ.get("FEDSHIELD_REQUIRE_GPU", "1") != "0":
    assert gpu_ok, "PyTorch cannot see a GPU. Start Jupyter from the .venv-gpu environment (see docs/gin_100ep_notebook.md)."
    _ = (torch.zeros(8, device="cuda") + 1).sum().item()                       # a real CUDA operation
    print("GPU check passed: a real CUDA operation ran on", torch.cuda.get_device_name(0))
    print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
""")

md("""
## 3. The data
The input is the file the official code expects, `formatted_transactions.csv`, built from our frozen dataset `hi-medium-v1` by
`scripts/make_multignn_input.py` (a line-for-line port of the official formatter, checked against the official script on 300,000 real rows).
Its SHA-256 must match the one recorded when it was built.
""")
code("""
import hashlib
csv = DATA_DIR / "Medium_HI" / "formatted_transactions.csv"
meta_path = csv.with_name(csv.name + ".meta.json")
assert csv.exists(), f"missing {csv}. Download gin-input-v1 from the GitHub release and run: lab_run.ps1 -Stage unpack"
meta = json.loads(meta_path.read_text()) if meta_path.exists() else None
rows = [("file", csv), ("size", f"{csv.stat().st_size / 2**30:.2f} GB")]
if meta:
    rows += [("transactions", f"{meta['rows']:,}"), ("accounts (nodes)", f"{meta['nodes']:,}")]
    if os.environ.get("FEDSHIELD_NB_VERIFY", "1") == "1":
        h, t0 = hashlib.sha256(), time.time()
        with open(csv, "rb") as f:
            while chunk := f.read(1 << 22):
                h.update(chunk)
        ok = h.hexdigest() == meta["sha256"]
        rows.append(("SHA-256 matches the build record", f"{'YES' if ok else 'NO'} ({time.time() - t0:.0f} s)"))
        assert ok, "the data file is corrupted or incomplete; unpack it again"
display(pd.DataFrame(rows, columns=["item", "value"]))
""")

md("""
## 4. The model and its settings
These are the authors' hyperparameters for GIN (`baselines/multi_gnn/model_settings.json`); we change none of them.
The loss is weighted cross-entropy: a laundering transaction counts 6.275 times as much as a normal one, because only 0.11% are laundering.
""")
code("""
settings = json.loads((REPO / "baselines" / "multi_gnn" / "model_settings.json").read_text())["gin"]["params"]
display(pd.DataFrame(list(settings.items()), columns=["hyperparameter", "value"]))
""")

md("""
## 5. Start the run
This cell starts the training in the background (`baselines/run_gin.py` -> the official `main.py`) and returns immediately.
It is safe to run twice: if a run is already going or finished, it does nothing. If a previous attempt was interrupted, it refuses to
overwrite the old log; set `FORCE_RESTART = True` in section 1 to archive it and start again.
""")
code("""
def is_alive():
    if not STATE.exists():
        return False
    try:
        p = psutil.Process(json.loads(STATE.read_text())["pid"])
        return p.is_running() and p.status() != psutil.STATUS_ZOMBIE and "run_gin" in " ".join(p.cmdline())
    except (psutil.Error, ValueError, KeyError):
        return False


def is_finished():
    m = RUN_DIR / "metrics.json"
    return m.exists() and bool(json.loads(m.read_text()).get("finished"))


def launch():
    global OUT_ROOT
    if is_finished():
        return print("This run is already finished:", RUN_DIR / "metrics.json")
    if is_alive():
        return print("A run is already going (pid", json.loads(STATE.read_text())["pid"], "). Use the monitoring cell below.")
    if OUT_ROOT.exists() and any(OUT_ROOT.iterdir()):
        if not FORCE_RESTART:
            n = len(report.epochs_from_log(RUN_DIR))
            return print(f"A previous attempt exists in {OUT_ROOT} ({n} epochs, not running, not finished). "
                         f"Set FORCE_RESTART = True in section 1 and run this cell again to archive it and start over.")
        shutil.move(str(OUT_ROOT), f"{OUT_ROOT}_interrupted_{datetime.now():%Y%m%d_%H%M%S}")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(REPO / "baselines" / "run_gin.py"), "--data-dir", str(DATA_DIR), "--seed", str(SEED), "--epochs", str(EPOCHS),
           "--out-root", str(OUT_ROOT), "--sampler-workers", str(SAMPLER_WORKERS), "--eval-workers", str(EVAL_WORKERS)]
    kw = dict(cwd=REPO, stdout=open(OUT_ROOT / "launcher.out", "w"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
              env=dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1"))
    if os.name == "nt":
        kw["creationflags"] = 0x08000000 | 0x00000200        # CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP: no console window that could be closed by accident
    else:
        kw["start_new_session"] = True
    proc = subprocess.Popen(cmd, **kw)
    STATE.write_text(json.dumps({"pid": proc.pid, "started": datetime.now().isoformat(timespec="seconds"), "command": cmd}, indent=2))
    print(f"started at {datetime.now():%Y-%m-%d %H:%M:%S}, pid {proc.pid}")
    print("command:", " ".join(cmd))


launch()
""")

md("""
## 6. Watch the run
`snapshot()` shows the state of the run once: status, progress, speed, estimated finish, the learning curve and the latest epochs.
The next cell calls it in a loop and refreshes every few minutes until the run ends. **Stopping that cell does not stop the training.**
""")
code("""
def snapshot(last=12):
    ep = report.epochs_from_log(RUN_DIR)
    alive, done = is_alive(), is_finished()
    secs = epoch_seconds(ep)
    med = sorted(secs)[len(secs) // 2] if secs else None
    log = RUN_DIR / "train.log"
    started = json.loads(STATE.read_text())["started"] if STATE.exists() else "-"
    eta = "-"
    if med and len(ep) < EPOCHS:
        eta = f"{datetime.now() + timedelta(seconds=med * (EPOCHS - len(ep))):%a %d %b, %H:%M}"
    status = "FINISHED" if done else "RUNNING" if alive else "NOT RUNNING (stopped before the end)"
    display(pd.DataFrame({"": ["status", "epochs completed", "median time per epoch", "started", "estimated finish", "log last written", "now"],
                          " ": [status, f"{len(ep)} / {EPOCHS}", "-" if med is None else f"{med / 60:.1f} min", started, eta,
                                "-" if not log.exists() else f"{datetime.fromtimestamp(log.stat().st_mtime):%H:%M:%S}", f"{datetime.now():%H:%M:%S}"]}))
    fig = report.curve_figure(ep, f"GIN on AML Medium HI: seed {SEED}, {len(ep)} of {EPOCHS} epochs")
    display(fig)
    report.plt.close(fig)
    if ep:
        display(report.epoch_table(ep).tail(last).set_index("epoch"))
    if not alive and not done:
        tail = lambda p: "\\n".join(p.read_text(errors="replace").splitlines()[-15:]) if p.exists() else "(no file)"
        print("The run is not running. Last lines of the launcher output:\\n" + tail(OUT_ROOT / "launcher.out"))
    return alive, done


_ = snapshot()
""")
code("""
# Live view: refreshes until the run ends. Interrupt the kernel (stop button) to stop WATCHING; the training keeps running.
try:
    while True:
        clear_output(wait=True)
        alive, done = snapshot()
        if done or not alive:
            break
        time.sleep(POLL_SECONDS)
except KeyboardInterrupt:
    print("Stopped watching. The training continues in the background; run the cell again to watch.")
""")

md("""
## 7. Result
The reported epoch is chosen on **validation** F1. Two selection rules are shown: the official one (the code's own `best_test_f1`,
which takes the *last* epoch that improved on the best validation F1) and the plain "highest validation F1". Neither looks at test F1.
""")
code("""
ep = report.epochs_from_log(RUN_DIR)
display(report.selection_summary(ep))
display(report.epoch_table(ep).set_index("epoch"))                 # every epoch, with timings
sel = official_best(ep)
if sel:
    gap = 100 * sel[2] - TARGET_MEAN
    display(Markdown(f"After **{len(ep)} of {EPOCHS} epochs** the validation-selected epoch is **{sel[0] + 1}**, with test minority-class F1 "
                     f"**{100 * sel[2]:.2f} %**. The published value is {TARGET_MEAN} ± {TARGET_STD} % (5 seeds, 100 epochs): "
                     f"this run is {abs(gap):.2f} points {'above' if gap > 0 else 'below'} it. "
                     + ("" if is_finished() else "*The run has not finished: this is the best so far.*")))
""")

md("""
## 8. Against the earlier 25-epoch run
The first run (RTX 5090, 25 epochs, same seed and settings) is saved in `results/baselines/gin_25ep_seed1/`.
This chart shows whether the longer run goes beyond it.
""")
code("""
ref_dir = REPO / "results" / "baselines" / "gin_25ep_seed1"
runs = {f"this run ({RUN_NAME})": report.epochs_from_log(RUN_DIR)}
if (ref_dir / "train.log").exists():
    runs["25-epoch run"] = report.epochs_from_log(ref_dir)
fig = report.compare_figure(runs)
display(fig)
report.plt.close(fig)
""")

md("""
## 9. Second seed (started automatically)
`baselines/chain_seed.py` waits for seed 1 to end and then starts seed 2 with the same settings in `results/runs/{run}/seed_2/` (seed 1 is never touched).
This section compares the seeds that exist. The paper reports a mean over 5 seeds; with two seeds the spread is only a rough indication.
""".replace("{run}", "gin_100ep"))
code("""
rows, runs = [], {}
for d in sorted(OUT_ROOT.glob("seed_*")):
    ep = report.epochs_from_log(d)
    runs[f"seed {d.name[5:]}"] = ep
    ob = official_best(ep)
    rows.append({"seed": int(d.name[5:]), "epochs completed": len(ep), "selected epoch": None if ob is None else ob[0] + 1,
                 "validation F1 %": None if ob is None else round(100 * ob[1], 2), "test F1 %": None if ob is None else round(100 * ob[2], 2)})
display(pd.DataFrame(rows).set_index("seed"))
done = [r["test F1 %"] for r in rows if r["epochs completed"] >= EPOCHS]
if len(done) >= 2:
    import numpy as np
    display(Markdown(f"Over {len(done)} finished seeds: mean test F1 **{np.mean(done):.2f} %**, sample standard deviation {np.std(done, ddof=1):.2f}. "
                     f"Published: {TARGET_MEAN} ± {TARGET_STD} % (5 seeds)."))
if len(runs) >= 2:
    fig = report.compare_figure(runs, title="Seeds compared")
    display(fig)
    report.plt.close(fig)
""")

md("""
## 10. The code behind the charts
Charts and tables are computed from `train.log` only; this is the function that draws the learning curve.
""")
code("""
import inspect
print(inspect.getsource(report.curve_figure))
""")

md("""
## 11. Back up the results
Zips the run folder (log, metrics, settings, checkpoint; a few MB) so it can be uploaded to Drive or GitHub.
The checkpoint is saved whenever validation F1 improves, so training could later be continued from it.
""")
code("""
zip_path = shutil.make_archive(str(REPO / f"{RUN_NAME}_results"), "zip", OUT_ROOT)
print(zip_path, f"({Path(zip_path).stat().st_size / 2**20:.1f} MB)")
""")

md("""
## Notes
- **Stopping the run on purpose.** Run `stop_run()` below. It ends the training and its worker processes; the log and checkpoint stay on disk.
- **If the PC restarts or the session is signed out,** the training stops. The log stays; section 5 refuses to overwrite it unless `FORCE_RESTART = True`.
- **One seed.** The published number is a mean over 5 seeds. A single seed can differ from that mean by about ±1 point just by chance.
""")
code("""
def stop_run():
    if not STATE.exists():
        return print("nothing to stop")
    try:
        root = psutil.Process(json.loads(STATE.read_text())["pid"])
        for p in [*root.children(recursive=True), root]:
            p.kill()
        print("stopped")
    except psutil.Error as e:
        print("not running:", e)
# stop_run()      # remove the leading '#' to stop the run
""")

nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
out = Path(__file__).resolve().parents[1] / "notebooks" / "03_gin_100epoch_run.ipynb"
nbf.write(nb, out)
print("wrote", out, f"({len(cells)} cells)")
