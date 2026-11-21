"""Builds notebooks/04_gin_seeds_3_4_5_run.ipynb: one notebook that launches, monitors and reports GIN seeds 3, 4 and 5 (100 epochs each, one after another).

Usage: python scripts/make_gin_seeds_notebook.py
Not executed here: it is meant to be run on the GPU machine (e.g. in Colab with a local runtime). tests/test_gin_seeds_notebook.py executes it with a fake trainer.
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
# FedShield: GIN baseline on AML **HI-Medium**, seeds 3, 4 and 5 (100 epochs each)
*DATA 298A, Group 5. Completing the 5-seed protocol of the published GIN result (Egressy et al., AAAI 2024, Table 2) with the authors' own code.*

**Why this notebook.** The paper averages **5 seeds**. Seeds 1 and 2 were run earlier (`results/baselines/gin_100ep_2seeds/`: test F1 42.79 % and 46.77 %).
This notebook runs the remaining three, **one after another**, and keeps all code, outputs and charts in one place as the record of the run.

| | |
|---|---|
| Model | GIN (graph isomorphism network with edge features), 2 layers, hidden size 66, 38,535 parameters |
| Code | IBM Multi-GNN, unmodified (`baselines/multi_gnn/`, commit `252b025`, Apache-2.0). Only neighbour *sampling* is spread over several CPU processes to keep the GPU busy |
| Data | IBM AMLworld **HI-Medium**: 31,898,238 transactions, 35,230 laundering (0.11 %), split by whole days into 61 % / 17 % / 22 % |
| Metric | minority-class F1 on the test days, at the epoch chosen on **validation** F1 (the official rule) |
| Run | seeds 3, 4, 5, 100 epochs each, **sequentially** (one run needs most of the GPU memory and the CPU cores); about 36 hours per seed |
| Target | **42.20 ± 0.44 %** (5 seeds in the paper) |

**How it is run.** The training is a *separate hidden background process*. This notebook only starts it and reads its logs, so closing the browser tab or stopping a cell here does **not** stop the training.
Re-run the monitoring cell at any time.

**Honest limits.** Epoch-to-epoch test F1 moves by about ±3 to 4 points, so a single epoch picked on validation is an optimistic number; the results section also shows the mean of the last 20 epochs.
The earlier seeds used 10 + 6 sampling workers; here the worker count is chosen from the core count. That changes only the speed, not the algorithm.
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
from fedshield.baselines import report                      # charts and tables, built from the training logs
from fedshield.baselines.gin import TARGET_MEAN, TARGET_STD, aggregate, epoch_seconds, official_best

# ---- the settings of this run ----
SEEDS = [int(x) for x in os.environ.get("FEDSHIELD_NB_SEEDS", "3,4,5").split(",")]
EPOCHS = int(os.environ.get("FEDSHIELD_NB_EPOCHS", 100))
RUN_NAME = os.environ.get("FEDSHIELD_NB_RUN", "gin_100ep_seeds345")
DATA_DIR = Path(os.environ.get("FEDSHIELD_NB_DATA", REPO / "data" / "multignn"))
CORES = os.cpu_count() or 8
# Parallel neighbour sampling: the official loader samples every batch on ONE cpu core while the GPU waits. More workers = faster epochs, same algorithm.
SAMPLER_WORKERS = int(os.environ.get("FEDSHIELD_NB_SAMPLER", max(4, min(12, CORES * 3 // 8))))    # training loader
EVAL_WORKERS = int(os.environ.get("FEDSHIELD_NB_EVAL", max(2, min(10, CORES // 3))))              # validation / test loaders (about half of every epoch)
TOPIC = os.environ.get("FEDSHIELD_NB_TOPIC", "")      # optional phone alerts via ntfy.sh: put your secret topic name between the quotes, e.g. TOPIC = "fedshield-abc123"
ALERT_EVERY = 10                                       # phone alert every this many epochs (plus one per finished seed)
POLL_SECONDS = int(os.environ.get("FEDSHIELD_NB_POLL", 300))                                       # refresh period of the live view
FORCE_RESTART = False                                  # True: archive seeds that were interrupted and start them again

OUT_ROOT = REPO / "results" / "runs" / RUN_NAME
LAUNCH = OUT_ROOT / "launch_seeds.json"
display(pd.DataFrame({"setting": ["repository", "run name", "seeds (in this order)", "epochs per seed", "data folder", "cpu cores", "sampling workers (train / eval)", "phone alerts", "refresh every"],
                      "value": [REPO, RUN_NAME, SEEDS, EPOCHS, DATA_DIR, CORES, f"{SAMPLER_WORKERS} / {EVAL_WORKERS}", "on" if TOPIC else "off", f"{POLL_SECONDS} s"]}))
""")

md("""
## 2. The machine
The run must use the GPU. This cell lists the hardware and software and **stops** if PyTorch cannot run a real operation on the GPU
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
    assert gpu_ok, "PyTorch cannot see a GPU. Start Jupyter from the .venv-gpu environment (see docs/gin_seeds345.md)."
    _ = (torch.zeros(8, device="cuda") + 1).sum().item()                       # a real CUDA operation
    print("GPU check passed: a real CUDA operation ran on", torch.cuda.get_device_name(0))
    print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
""")

md("""
## 3. The data
The input is the file the official code expects, `formatted_transactions.csv`, built from our frozen dataset `hi-medium-v1`
(`scripts/make_multignn_input.py`, a line-for-line port of the official formatter). Its SHA-256 must match the one recorded when it was built.
""")
code("""
import hashlib
csv = DATA_DIR / "Medium_HI" / "formatted_transactions.csv"
meta_path = csv.with_name(csv.name + ".meta.json")
assert csv.exists(), f"missing {csv}. Copy formatted_transactions.csv into data/multignn/Medium_HI/ (see docs/gin_seeds345.md)"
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
        assert ok, "the data file is corrupted or incomplete; copy it again"
display(pd.DataFrame(rows, columns=["item", "value"]))
""")

md("""
## 4. The model and its settings
The authors' hyperparameters for GIN (`baselines/multi_gnn/model_settings.json`); none is changed. The loss is weighted cross-entropy:
a laundering transaction counts 6.275 times as much as a normal one, because only 0.11 % are laundering.
""")
code("""
settings = json.loads((REPO / "baselines" / "multi_gnn" / "model_settings.json").read_text())["gin"]["params"]
display(pd.DataFrame(list(settings.items()), columns=["hyperparameter", "value"]))
""")

md("""
## 5. Start the run
One background process (`baselines/run_seeds.py`) runs the seeds one after another, each as its own `run_gin.py` -> official `main.py`, each in its own folder `results/runs/<run>/seed_<n>/`.
If a phone-alert topic is set in section 1, a second small process sends status messages. Safe to run twice: a run that is going, or seeds that are finished, are left alone.
A seed that was interrupted is never overwritten silently: set `FORCE_RESTART = True` in section 1 to archive it and start it again.
""")
code("""
def spawn(cmd, out_file):
    kw = dict(cwd=REPO, stdout=open(out_file, "a"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
              env=dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1"))
    if os.name == "nt":
        kw["creationflags"] = 0x08000000 | 0x00000200        # CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP: no console window that could be closed by accident
    else:
        kw["start_new_session"] = True
    return subprocess.Popen(cmd, **kw)


def is_alive():
    if not LAUNCH.exists():
        return False
    try:
        p = psutil.Process(json.loads(LAUNCH.read_text())["pid"])
        return p.is_running() and p.status() != psutil.STATUS_ZOMBIE and "run_seeds" in " ".join(p.cmdline())
    except (psutil.Error, ValueError, KeyError):
        return False


def seed_done(s):
    m = OUT_ROOT / f"seed_{s}" / "metrics.json"
    return m.exists() and bool(json.loads(m.read_text()).get("finished"))


def launch():
    todo = [s for s in SEEDS if not seed_done(s)]
    if not todo:
        return print("All seeds are already finished.")
    if is_alive():
        return print("A run is already going (pid", json.loads(LAUNCH.read_text())["pid"], "). Use the monitoring cells below.")
    for s in todo:
        d = OUT_ROOT / f"seed_{s}"
        if (d / "train.log").exists():
            if not FORCE_RESTART:
                return print(f"Seed {s} has an interrupted log in {d} ({len(report.epochs_from_log(d))} epochs). "
                             f"Set FORCE_RESTART = True in section 1 and run this cell again to archive it and start over.")
            shutil.move(str(d), f"{d}_interrupted_{datetime.now():%Y%m%d_%H%M%S}")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(REPO / "baselines" / "run_seeds.py"), "--data-dir", str(DATA_DIR), "--seeds", *map(str, todo), "--parallel", "1",
           "--epochs", str(EPOCHS), "--out-root", str(OUT_ROOT), "--sampler-workers", str(SAMPLER_WORKERS), "--eval-workers", str(EVAL_WORKERS), "--stagger-seconds", "0"]
    proc = spawn(cmd, OUT_ROOT / "run_seeds.out")
    LAUNCH.write_text(json.dumps({"pid": proc.pid, "started": datetime.now().isoformat(timespec="seconds"), "seeds": todo, "command": cmd}, indent=2))
    print(f"started at {datetime.now():%Y-%m-%d %H:%M:%S}, pid {proc.pid}, seeds {todo} one after another")
    print("command:", " ".join(cmd))
    if TOPIC:
        w = spawn([sys.executable, str(REPO / "baselines" / "notify_seeds.py"), "--out-root", str(OUT_ROOT), "--seeds", *map(str, SEEDS), "--topic", TOPIC, "--progress-every", str(ALERT_EVERY)],
                  OUT_ROOT / "notify_seeds.log")
        print("phone alerts started, pid", w.pid)


launch()
""")

md("""
## 6. Watch the run
`snapshot()` shows the state once: one line per seed, the memory in use, the estimated finish of the whole job, the learning curve of the seed that is running now and its latest epochs.
The next cell calls it in a loop and refreshes every few minutes until everything ends. **Stopping that cell does not stop the training.**
""")
code("""
def gpu_memory():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split(",")
        return f"{int(out[0]) / 1024:.1f} / {int(out[1]) / 1024:.0f} GB, {int(out[2])} % busy"
    except Exception:
        return "n/a"


def snapshot(last=10):
    rows, per = [], {}
    alive = is_alive()
    for s in SEEDS:
        d = OUT_ROOT / f"seed_{s}"
        ep = report.epochs_from_log(d)
        per[s] = ep
        started = (d / "train.log").exists()
        status = "finished" if seed_done(s) else ("running" if started and alive else ("STOPPED" if started else "waiting"))
        ob, secs = official_best(ep), epoch_seconds(ep)
        rows.append({"seed": s, "status": status, "epochs": f"{len(ep)} / {EPOCHS}", "min per epoch": None if not secs else round(sorted(secs)[len(secs) // 2] / 60, 1),
                     "selected epoch so far": None if ob is None else ob[0] + 1, "validation F1 %": None if ob is None else round(100 * ob[1], 2),
                     "test F1 %": None if ob is None else round(100 * ob[2], 2)})
    display(pd.DataFrame(rows).set_index("seed"))
    all_secs = [x for e in per.values() for x in epoch_seconds(e)]
    left = sum(EPOCHS - len(e) for s, e in per.items() if not seed_done(s))
    eta = "-"
    if all_secs and left:
        med = sorted(all_secs)[len(all_secs) // 2]
        not_started = sum(1 for s in SEEDS if not (OUT_ROOT / f"seed_{s}" / "train.log").exists())
        eta = f"{datetime.now() + timedelta(seconds=med * left + 240 * not_started):%a %d %b, %H:%M}"
    display(pd.DataFrame({"": ["launcher", "estimated finish of all seeds", "RAM in use", "GPU memory", "now"],
                          " ": ["running" if alive else "not running", eta, f"{psutil.virtual_memory().used / 2**30:.0f} / {psutil.virtual_memory().total / 2**30:.0f} GB",
                                gpu_memory(), f"{datetime.now():%a %d %b %H:%M:%S}"]}))
    active = next((s for s in SEEDS if per[s] and not seed_done(s)), next((s for s in reversed(SEEDS) if per[s]), None))
    if active is not None:
        fig = report.curve_figure(per[active], f"GIN on AML Medium HI: seed {active}, {len(per[active])} of {EPOCHS} epochs")
        display(fig)
        report.plt.close(fig)
        display(report.epoch_table(per[active]).tail(last).set_index("epoch"))
    done = all(seed_done(s) for s in SEEDS)
    if not alive and not done:
        tail = lambda p: chr(10).join(p.read_text(errors="replace").splitlines()[-12:]) if p.exists() else "(no file)"
        print("The launcher is not running and not all seeds finished. Last lines of run_seeds.out:" + chr(10) + tail(OUT_ROOT / "run_seeds.out"))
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
## 7. Results
The reported epoch of each seed is chosen on **validation** F1 (the official rule); the test F1 at that epoch is the published kind of number.
Seeds 1 and 2 come from the earlier run (`results/baselines/gin_100ep_2seeds/`, loaded from the repository). The second table shows the mean test F1 of the last 20 epochs,
which is less affected by picking one lucky epoch.
""")
code("""
import numpy as np
ref_dir = REPO / "results" / "baselines" / "gin_100ep_2seeds"
runs = {}                                                  # seed -> (epochs, where it came from)
for sd in sorted(ref_dir.glob("seed_*")):
    runs[int(sd.name[5:])] = (report.epochs_from_log(sd), "earlier run")
for s in SEEDS:
    if seed_done(s):
        runs[s] = (report.epochs_from_log(OUT_ROOT / f"seed_{s}"), "this notebook")
rows, points, test_sel = [], {}, []
for s in sorted(runs):
    ep, src = runs[s]
    if len(ep) < EPOCHS:
        continue
    ob = official_best(ep)
    late = [100 * e["test_f1"] for e in ep[-20:]]
    rows.append({"seed": s, "from": src, "selected epoch": ob[0] + 1, "validation F1 %": round(100 * ob[1], 2), "test F1 % (selected epoch)": round(100 * ob[2], 2),
                 "mean test F1 %, last 20 epochs": round(float(np.mean(late)), 2), "spread between epochs (std)": round(float(np.std(late)), 2)})
    points[s] = (100 * ob[2], float(np.mean(late)))
    test_sel.append(100 * ob[2])
table = pd.DataFrame(rows).set_index("seed")
display(table)
if len(test_sel) >= 2:
    agg = aggregate(test_sel)
    display(Markdown(f"**{agg['n_seeds']} finished seeds: mean test F1 {agg['mean']:.2f} %, sample standard deviation {agg['std_sample']:.2f}** "
                     f"(published {TARGET_MEAN} ± {TARGET_STD} %). Gap to the published mean: {agg['gap_to_target']:+.2f} points. "
                     f"Mean of the late-training averages: **{np.mean([p[1] for p in points.values()]):.2f} %**."
                     + ("" if agg["n_seeds"] >= 5 else f" *Only {agg['n_seeds']} of the 5 seeds are finished.*")))
if points:
    fig = report.seed_dots_figure(points)
    display(fig)
    report.plt.close(fig)
""")
code("""
fig = report.compare_figure({f"seed {s}": report.epochs_from_log(OUT_ROOT / f"seed_{s}") for s in SEEDS if (OUT_ROOT / f"seed_{s}" / "train.log").exists()},
                            title="Seeds of this notebook compared")
display(fig)
report.plt.close(fig)
""")

md("""
## 8. Evidence that the runs happened
For every seed: the raw log (line count, first and last epoch time, a checksum so later changes would show), the exit code written by the launcher, the GPU it ran on,
and the saved checkpoint. The same files are in `results/runs/<run>/seed_<n>/`.
""")
code("""
ev = []
for s in SEEDS:
    d = OUT_ROOT / f"seed_{s}"
    log = d / "train.log"
    ep = report.epochs_from_log(d)
    m = json.loads((d / "metrics.json").read_text()) if (d / "metrics.json").exists() else {}
    ck = d / "models" / "checkpoint_True.tar"
    ev.append({"seed": s, "train.log lines": len(log.read_text(errors="replace").splitlines()) if log.exists() else 0,
               "first epoch ended": ep[0]["t_end"].strftime("%Y-%m-%d %H:%M") if ep else "-", "last epoch ended": ep[-1]["t_end"].strftime("%Y-%m-%d %H:%M") if ep else "-",
               "return code": m.get("return_code"), "GPU": m.get("gpu"), "train.log sha256": hashlib.sha256(log.read_bytes()).hexdigest()[:16] if log.exists() else "-",
               "checkpoint (KB)": round(ck.stat().st_size / 1024) if ck.exists() else None})
display(pd.DataFrame(ev).set_index("seed"))
""")

md("""
## 9. The code behind the charts
Charts and tables are computed from the `train.log` files only; this is the function that draws the dot chart.
""")
code("""
import inspect
print(inspect.getsource(report.seed_dots_figure))
""")

md("""
## 10. Back up the results
Zips the whole run folder (logs, metrics, settings, checkpoints; a few MB per seed) so it can be uploaded to Drive.
""")
code("""
zip_path = shutil.make_archive(str(REPO / f"{RUN_NAME}_results"), "zip", OUT_ROOT)
print(zip_path, f"({Path(zip_path).stat().st_size / 2**20:.1f} MB)")
""")

md("""
## Notes
- **Stopping on purpose.** Run `stop_run()` below. It ends the launcher, the running seed and its workers; the logs and checkpoints stay.
- **If the PC restarts or the session is signed out,** the training stops. Finished seeds stay finished. Run section 5 again: seeds that finished are skipped, and an interrupted seed is archived (with `FORCE_RESTART = True`) and restarted from epoch 0.
- **Time.** About 36 hours per seed on an RTX 4090 at the earlier speed. If the machine is only available for part of that, the seeds that finished are valid results; report the number of finished seeds.
""")
code("""
def stop_run():
    if not LAUNCH.exists():
        return print("nothing to stop")
    try:
        root = psutil.Process(json.loads(LAUNCH.read_text())["pid"])
        for p in [*root.children(recursive=True), root]:
            p.kill()
        print("stopped")
    except psutil.Error as e:
        print("not running:", e)
# stop_run()      # remove the leading '#' to stop the run
""")

nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
out = Path(__file__).resolve().parents[1] / "notebooks" / "04_gin_seeds_3_4_5_run.ipynb"
nbf.write(nb, out)
print("wrote", out, f"({len(cells)} cells)")
