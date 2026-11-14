"""Wait for one GIN seed to end, then start the next seed by itself, and keep sending phone alerts (ntfy.sh) for it.

Meant for unattended nights/weekends on the lab PC. It never touches the seed that is already running: the new seed gets its own folder
(results/runs/<run>/seed_<n>), its own launch file and its own log.

    python baselines/chain_seed.py --seed 2 --topic <secret-topic> --detach         # start it hidden in the background (Windows: no window to close)
    python baselines/chain_seed.py --seed 2 --dry-run                               # only show what it would do

What it does:
 1. waits until seed <after-seed> (default: 1) has finished (metrics.json says finished) or its process has disappeared;
 2. starts seed <seed> with the same settings (sampling workers copied from the first run), 100 epochs, as a hidden background process;
 3. sends an alert every <progress-every> epochs, when the new seed finishes, and if it stops early.
If the first seed stopped early the new seed is started anyway (an idle GPU over a weekend helps nobody) and the alert says so.
A restart or sign-out of the PC stops everything, this script included.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fedshield.baselines.gin import TARGET_MEAN, official_best, parse_log   # noqa: E402


def log(msg):
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}", flush=True)


def pid_alive(launch_file):
    try:
        p = psutil.Process(json.loads(launch_file.read_text())["pid"])
        return p.is_running() and p.status() != psutil.STATUS_ZOMBIE and "run_gin" in " ".join(p.cmdline())
    except (psutil.Error, OSError, ValueError, KeyError):
        return False


def is_finished(seed_dir):
    try:
        return bool(json.loads((seed_dir / "metrics.json").read_text()).get("finished"))
    except (OSError, ValueError):
        return False


def epochs_of(seed_dir):
    f = seed_dir / "train.log"
    return parse_log(f.read_text(errors="replace")) if f.exists() else []


def workers_of(launch_file):
    """Sampling workers used by the first seed (read from its launch command), so the second seed runs at the same speed."""
    try:
        cmd = json.loads(launch_file.read_text())["command"]
        return int(cmd[cmd.index("--sampler-workers") + 1]), int(cmd[cmd.index("--eval-workers") + 1])
    except (OSError, ValueError, KeyError, IndexError):
        return None


def summary(ep):
    ob = official_best(ep)
    return "no epoch yet" if ob is None else f"best validation epoch {ob[0] + 1}, test F1 {100 * ob[2]:.1f}% (paper {TARGET_MEAN}%)"


class Alerts:
    def __init__(self, topic, url):
        self.topic, self.url = topic, url.rstrip("/")

    def send(self, text):
        log("alert: " + text)
        if not self.topic:
            return
        try:
            req = urllib.request.Request(f"{self.url}/{self.topic}", data=text.encode("ascii", "replace"),
                                         headers={"Title": "FedShield GIN run"}, method="POST")
            urllib.request.urlopen(req, timeout=20).read()
        except Exception as e:                       # a network problem must never stop the chain
            log(f"could not send the alert ({e})")


def detached_kwargs(out_file):
    kw = dict(cwd=ROOT, stdin=subprocess.DEVNULL, stdout=out_file, stderr=subprocess.STDOUT,
              env=dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1"))
    if os.name == "nt":
        kw["creationflags"] = 0x08000000 | 0x00000200      # CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP
    else:
        kw["start_new_session"] = True
    return kw


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--after-seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--run-name", default="gin_100ep")
    ap.add_argument("--out-root", default=None, help="default: results/runs/<run-name>")
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "multignn"))
    ap.add_argument("--topic", default=None, help="ntfy.sh topic for phone alerts (omit for no alerts)")
    ap.add_argument("--ntfy-url", default="https://ntfy.sh")
    ap.add_argument("--progress-every", type=int, default=3)
    ap.add_argument("--check-seconds", type=int, default=60)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--detach", action="store_true", help="run this script as a hidden background process and return")
    a = ap.parse_args()

    out = Path(a.out_root) if a.out_root else ROOT / "results" / "runs" / a.run_name
    prev_dir, new_dir = out / f"seed_{a.after_seed}", out / f"seed_{a.seed}"
    prev_launch = out / "launch.json" if (a.after_seed == 1 and (out / "launch.json").exists()) else out / f"launch_seed{a.after_seed}.json"
    new_launch = out / f"launch_seed{a.seed}.json"
    cores = os.cpu_count() or 8
    sw, ew = workers_of(prev_launch) or (max(4, min(12, cores // 3)), max(2, min(6, cores // 5)))
    cmd = [sys.executable, str(ROOT / "baselines" / "run_gin.py"), "--data-dir", a.data_dir, "--seed", str(a.seed), "--epochs", str(a.epochs),
           "--out-root", str(out), "--sampler-workers", str(sw), "--eval-workers", str(ew)]

    if a.dry_run:
        print(f"waits for: {prev_dir} (process file: {prev_launch}, exists: {prev_launch.exists()}, finished: {is_finished(prev_dir)})")
        print(f"then runs: {' '.join(cmd)}")
        print(f"results in: {new_dir}; alerts: {'topic ' + a.topic if a.topic else 'none'} every {a.progress_every} epochs")
        print(f"data file present: {(Path(a.data_dir) / 'Medium_HI' / 'formatted_transactions.csv').exists()}")
        return
    if a.detach:
        out.mkdir(parents=True, exist_ok=True)
        args = [x for x in sys.argv[1:] if x != "--detach"]
        p = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), *args], **detached_kwargs(open(out / f"chain_seed{a.seed}.log", "a")))
        print(f"chain started in the background (pid {p.pid}); its log: {out / f'chain_seed{a.seed}.log'}")
        return

    if new_launch.exists() or (new_dir / "train.log").exists():
        return log(f"seed {a.seed} already has files in {new_dir}; refusing to overwrite. Nothing to do.")
    alerts = Alerts(a.topic, a.ntfy_url)
    log(f"waiting for seed {a.after_seed} in {prev_dir}")
    alerts.send(f"Chain armed: seed {a.seed} will start automatically when seed {a.after_seed} ends.")
    reason = None
    while reason is None:
        if is_finished(prev_dir):
            reason = "finished"
        elif (prev_launch.exists() or (prev_dir / "train.log").exists()) and not pid_alive(prev_launch):
            time.sleep(20)                                    # the final files are written just before the process exits
            reason = "finished" if is_finished(prev_dir) else "stopped"
        else:
            time.sleep(a.check_seconds)
    prev_ep = epochs_of(prev_dir)
    time.sleep(10)                                            # let the GPU memory be released
    if reason == "finished":
        alerts.send(f"Seed {a.after_seed} FINISHED: {len(prev_ep)} epochs, {summary(prev_ep)}. Starting seed {a.seed} now.")
    else:
        alerts.send(f"Seed {a.after_seed} STOPPED EARLY after {len(prev_ep)} epochs ({summary(prev_ep)}). Starting seed {a.seed} anyway.")

    out.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(cmd, **detached_kwargs(open(out / f"launcher_seed{a.seed}.out", "w")))
    new_launch.write_text(json.dumps({"pid": proc.pid, "started": datetime.now().isoformat(timespec="seconds"), "command": cmd}, indent=2))
    log(f"seed {a.seed} started, pid {proc.pid}")

    last_sent = 0
    while True:
        time.sleep(a.check_seconds)
        ep = epochs_of(new_dir)
        if is_finished(new_dir):
            return alerts.send(f"Seed {a.seed} FINISHED: {len(ep)} epochs, {summary(ep)}.")
        if not pid_alive(new_launch):
            time.sleep(20)
            if is_finished(new_dir):
                continue
            return alerts.send(f"Seed {a.seed} STOPPED before the end: {len(ep)} epochs completed ({summary(ep)}). Check the PC.")
        if len(ep) >= last_sent + a.progress_every:
            last_sent = len(ep) // a.progress_every * a.progress_every
            e = ep[-1]
            alerts.send(f"Seed {a.seed}: epoch {len(ep)} done. Validation F1 {100 * e['val_f1']:.1f}%, test F1 {100 * e['test_f1']:.1f}%.")


if __name__ == "__main__":
    main()
