"""Phone alerts (ntfy.sh) for a multi-seed GIN run started by baselines/run_seeds.py. It only READS files; it never touches the training.

    python baselines/notify_seeds.py --out-root results/runs/gin_100ep_seeds345 --seeds 3 4 5 --topic <secret-topic> [--progress-every 3]

Sends: a start message, a progress line every <progress-every> epochs of the running seed, one message per finished seed, one when all seeds are done,
and one if the launcher (run_seeds.py, whose process id is in <out-root>/launch_seeds.json) disappears before all seeds finished.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chain_seed import Alerts, epochs_of, is_finished, log, summary   # noqa: E402


def launcher_alive(launch_file):
    try:
        p = psutil.Process(json.loads(launch_file.read_text())["pid"])
        return p.is_running() and p.status() != psutil.STATUS_ZOMBIE and "run_seeds" in " ".join(p.cmdline())
    except (psutil.Error, OSError, ValueError, KeyError):
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--topic", required=True)
    ap.add_argument("--ntfy-url", default="https://ntfy.sh")
    ap.add_argument("--progress-every", type=int, default=3)
    ap.add_argument("--check-seconds", type=int, default=60)
    a = ap.parse_args()
    out = Path(a.out_root)
    launch = out / "launch_seeds.json"
    alerts = Alerts(a.topic, a.ntfy_url)
    alerts.send(f"Watching seeds {', '.join(map(str, a.seeds))} in {out.name}: alerts every {a.progress_every} epochs, per finished seed, and if the run stops.")
    announced, last_sent, dead_ticks = set(), {s: 0 for s in a.seeds}, 0
    while True:
        done = 0
        for s in a.seeds:
            d = out / f"seed_{s}"
            ep = epochs_of(d)
            if is_finished(d):
                done += 1
                if s not in announced:
                    announced.add(s)
                    alerts.send(f"Seed {s} FINISHED: {len(ep)} epochs, {summary(ep)}. Seeds done: {done}/{len(a.seeds)}.")
            elif len(ep) >= last_sent[s] + a.progress_every:
                last_sent[s] = len(ep) // a.progress_every * a.progress_every
                e = ep[-1]
                alerts.send(f"Seed {s}: epoch {len(ep)} done. Validation F1 {100 * e['val_f1']:.1f}%, test F1 {100 * e['test_f1']:.1f}%.")
        if done == len(a.seeds):
            return alerts.send(f"ALL {done} SEEDS DONE.")
        if launch.exists() and not launcher_alive(launch):
            dead_ticks += 1
            if dead_ticks >= 2:                       # gone twice in a row: the run really stopped
                prog = ", ".join(f"seed {s}: {len(epochs_of(out / f'seed_{s}'))} epochs" for s in a.seeds)
                return alerts.send(f"STOPPED before all seeds finished ({done}/{len(a.seeds)} done; {prog}). Check the PC.")
            time.sleep(20)
            continue
        dead_ticks = 0
        time.sleep(a.check_seconds)


if __name__ == "__main__":
    main()
