"""Run ONE seed of the official GIN baseline (IBM Multi-GNN, plain GIN, no adaptations) and save its results.

    python baselines/run_gin.py --data-dir /data/amldata --data-name Medium_HI --seed 0 [--epochs 100] [--out-root results/runs/gin_repro]
    python baselines/run_gin.py --out-root results/runs/gin_repro --seed 0 --parse-only      # refresh metrics.json from a (running) log

`--data-dir/<data-name>/formatted_transactions.csv` is produced by scripts/make_multignn_input.py.
The official code is run unmodified from baselines/multi_gnn/, inside a per-run directory that holds the two JSON files it
reads from the current directory. Everything lands in <out-root>/seed_<seed>/ : train.log, metrics.json, config files.
"""
import argparse
import json
import os
import threading
import shutil
import subprocess
import sys
import time
from pathlib import Path

from fedshield.baselines.gin import summarize
from fedshield.utils.io import git_commit

ROOT = Path(__file__).resolve().parents[1]
MULTI = Path(os.environ.get("FEDSHIELD_MULTIGNN_DIR") or ROOT / "baselines" / "multi_gnn")   # override only used by the plumbing test


def gpu_info():
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], text=True).strip()
        return out.splitlines()[0]
    except Exception:
        return "no NVIDIA GPU visible"


def require_gpu():
    """Training must run on the GPU: abort if CUDA is not usable (the official code would otherwise silently fall back to the CPU).
    Also runs one real CUDA operation, which fails with 'no kernel image' when PyTorch is too old for the GPU (e.g. RTX 50-series)."""
    if os.environ.get("FEDSHIELD_REQUIRE_GPU", "1") == "0":      # only the plumbing test turns this off
        return
    try:
        import torch
        assert torch.cuda.is_available(), "torch.cuda.is_available() is False"
        _ = (torch.zeros(8, device="cuda") + 1).sum().item()
        print(f"GPU OK: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GB), torch {torch.__version__}, cuda {torch.version.cuda}", flush=True)
    except Exception as e:
        sys.exit(f"GPU REQUIRED but not usable: {e}\nFix the PyTorch install (see baselines/lab_setup.ps1); the baseline must not run on the CPU.")


def keep_awake():
    """Windows: ask the OS not to sleep while this process lives (no admin rights needed)."""
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
        except Exception:
            pass


def watch_memory(proc, out):
    """Track the peak resident memory (GB) of the training process (needs psutil; silently skipped if missing)."""
    try:
        import psutil
    except ImportError:
        return
    p = psutil.Process(proc.pid)
    while proc.poll() is None:
        try:
            out["peak_rss_gb"] = max(out.get("peak_rss_gb", 0.0), p.memory_info().rss / 2**30)
        except Exception:
            pass
        time.sleep(20)


def finalize(run_dir: Path, extra=None):
    log = run_dir / "train.log"
    m = summarize(log.read_text() if log.exists() else "", extra)
    (run_dir / "metrics.json").write_text(json.dumps(m, indent=2))
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir")
    ap.add_argument("--data-name", default="Medium_HI")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--out-root", default=str(ROOT / "results" / "runs" / "gin_repro"))
    ap.add_argument("--w-ce2", type=float, default=None, help="override the minority-class loss weight (hyperparameter tuning only)")
    ap.add_argument("--sampler-workers", type=int, default=0, help="parallel neighbour-sampling workers (0 = the official single-process loader)")
    ap.add_argument("--eval-workers", type=int, default=0, help="sampling workers for the validation/test loaders")
    ap.add_argument("--gpu-fraction", type=float, default=None, help="cap this run's GPU memory, e.g. 0.45")
    ap.add_argument("--parse-only", action="store_true")
    ap.add_argument("--force", action="store_true", help="re-run even if this seed already has a finished metrics.json")
    a = ap.parse_args()

    run_dir = Path(a.out_root) / f"seed_{a.seed}"
    if a.parse_only:
        m = finalize(run_dir)
        print(json.dumps({k: m[k] for k in ("epochs_completed", "official_rule", "argmax_val_rule", "median_epoch_seconds")}, indent=2))
        return
    if not a.data_dir:
        sys.exit("--data-dir is required")
    data_file = Path(a.data_dir) / a.data_name / "formatted_transactions.csv"
    if not data_file.exists():
        sys.exit(f"missing {data_file} (build it with scripts/make_multignn_input.py)")
    old = run_dir / "metrics.json"
    if old.exists() and not a.force and json.loads(old.read_text()).get("finished"):
        print(f"seed {a.seed} already finished: {old} (use --force to re-run)")
        return

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "models").mkdir(exist_ok=True)
    (run_dir / "data_config.json").write_text(json.dumps(
        {"paths": {"aml_data": str(Path(a.data_dir).resolve()), "model_to_load": "", "model_to_save": str((run_dir / "models").resolve())}}, indent=2))
    settings = json.loads((MULTI / "model_settings.json").read_text())
    if a.w_ce2 is not None:
        settings["gin"]["params"]["w_ce2"] = a.w_ce2
    (run_dir / "model_settings.json").write_text(json.dumps(settings, indent=2))

    require_gpu()
    use_wrapper = a.sampler_workers > 0 or a.eval_workers > 0 or a.gpu_fraction is not None
    entry = ROOT / "baselines" / "fast_main.py" if use_wrapper else MULTI / "main.py"
    cmd = [sys.executable, "-u", str(entry), "--data", a.data_name, "--model", "gin", "--seed", str(a.seed),
           "--n_epochs", str(a.epochs), "--testing",
           "--save_model", "--unique_name"]          # checkpoint (weights + optimizer) whenever validation F1 improves: small, and resumable
    env = dict(os.environ, WANDB_MODE="disabled", PYTHONUNBUFFERED="1", FEDSHIELD_SAMPLER_WORKERS=str(a.sampler_workers), FEDSHIELD_EVAL_WORKERS=str(a.eval_workers))
    if a.gpu_fraction is not None:
        env["FEDSHIELD_GPU_FRACTION"] = str(a.gpu_fraction)
    extra = {"seed": a.seed, "epochs_requested": a.epochs, "command": " ".join(cmd), "gpu": gpu_info(), "git_commit": git_commit(),
             "gin_params": settings["gin"]["params"], "sampler_workers": a.sampler_workers, "eval_workers": a.eval_workers, "checkpoint": str(run_dir / "models" / "checkpoint_True.tar"), "gpu_fraction": a.gpu_fraction, "data_file": str(data_file),
             "data_meta": json.loads((data_file.parent / (data_file.name + ".meta.json")).read_text()) if (data_file.parent / (data_file.name + ".meta.json")).exists() else None,
             "paper_target": "GIN, AML Medium HI, minority-class F1 42.20 +/- 0.44 (Egressy et al. 2024, Table 2)"}
    t0 = time.time()
    print("running:", extra["command"], f"(cwd {run_dir}, log {run_dir / 'train.log'})", flush=True)
    keep_awake()
    mem = {}
    with open(run_dir / "train.log", "w") as logf:
        proc = subprocess.Popen(cmd, cwd=run_dir, env=env, stdout=logf, stderr=subprocess.STDOUT)
        threading.Thread(target=watch_memory, args=(proc, mem), daemon=True).start()
        rc = proc.wait()
    extra.update({"return_code": rc, "finished": rc == 0, "wall_seconds": time.time() - t0, "peak_rss_gb": round(mem.get("peak_rss_gb", 0.0), 1) or None})
    m = finalize(run_dir, extra)
    print(f"seed {a.seed}: return code {rc}, {m['epochs_completed']} epochs, official-rule test F1 = "
          f"{None if not m['official_rule'] else round(100 * m['official_rule']['test_f1'], 2)}%  (median epoch {m['median_epoch_seconds']} s)")
    sys.exit(rc)


if __name__ == "__main__":
    main()
