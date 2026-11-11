"""Run several seeds of the GIN baseline, K at a time, and wait for all of them.

    python baselines/run_seeds.py --data-dir data/multignn --seeds 1 2 3 4 5 --parallel 5 [--epochs 100] [--out-root results/runs/gin_repro]

Each seed is a separate `baselines/run_gin.py` process with its own folder; their console output goes to <out-root>/seed_<s>.out.
Safe to re-run: seeds that already finished are skipped. Keep this window open (lock the screen, do not sign out).
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", required=True)
ap.add_argument("--data-name", default="Medium_HI")
ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
ap.add_argument("--parallel", type=int, default=5)
ap.add_argument("--epochs", type=int, default=100)
ap.add_argument("--out-root", default=str(ROOT / "results" / "runs" / "gin_repro"))
ap.add_argument("--sampler-workers", type=int, default=0)
ap.add_argument("--eval-workers", type=int, default=0)
ap.add_argument("--gpu-fraction", type=float, default=None)
ap.add_argument("--stagger-seconds", type=int, default=60, help="delay between process starts so they do not all load the data at once")
a = ap.parse_args()

out = Path(a.out_root)
out.mkdir(parents=True, exist_ok=True)
pending, running, results = list(a.seeds), {}, {}
while pending or running:
    while pending and len(running) < a.parallel:
        s = pending.pop(0)
        cmd = [sys.executable, str(ROOT / "baselines" / "run_gin.py"), "--data-dir", a.data_dir, "--data-name", a.data_name,
               "--seed", str(s), "--epochs", str(a.epochs), "--out-root", a.out_root, "--sampler-workers", str(a.sampler_workers), "--eval-workers", str(a.eval_workers)]
        if a.gpu_fraction is not None:
            cmd += ["--gpu-fraction", str(a.gpu_fraction)]
        running[s] = subprocess.Popen(cmd, stdout=open(out / f"seed_{s}.out", "w"), stderr=subprocess.STDOUT)
        print(time.strftime("%H:%M:%S"), f"started seed {s} (pid {running[s].pid}); {len(running)} running, {len(pending)} waiting", flush=True)
        time.sleep(a.stagger_seconds)
    for s, p in list(running.items()):
        if p.poll() is not None:
            results[s] = p.returncode
            del running[s]
            print(time.strftime("%H:%M:%S"), f"seed {s} finished with return code {p.returncode}", flush=True)
    time.sleep(15)
print("all seeds done:", results)
sys.exit(0 if all(v == 0 for v in results.values()) else 1)
