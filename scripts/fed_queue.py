#!/usr/bin/env python
"""Unattended queue for the lab PC: the main run, then the graph model, the feature-removal study and the federated-settings study.

    python scripts/fed_queue.py --topic <ntfy topic>          (notebook 06 starts it as a hidden background process)

If the main run of notebook 05 is still going, the queue first waits for it; the main step then only runs whatever is not finished.
A step that fails is tried once more and then skipped, so one failure does not stop the rest. Finished runs are never repeated: starting the
queue again continues where it stopped. After every step the summary table and a zip of all results are rewritten.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from fed_launcher import SETTINGS, keep_awake          # noqa: E402
from fedshield.eval.report import mean_ci              # noqa: E402

FED = ["local", "fedavg", "fedprox"]


def steps():
    """(folder under the runs directory, extra arguments of run_fed_transformer.py, settings)"""
    out = [("fed_transformer", [], SETTINGS),
           ("study/graph_model", ["--model", "graph"], ["centralized", "fedavg", "fedprox", "local"])]
    out += [(f"study/without_{g}", ["--drop", g], ["centralized", "fedavg", "local"]) for g in ("amounts", "accounts", "branches", "time")]
    out += [(f"study/local_epochs_{n}", ["--set", f"local_epochs={n}"], ["fedavg"]) for n in (3, 5)]
    out += [(f"study/fedprox_mu_{m}", ["--set", f"fedprox_mu={m}"], ["fedprox"]) for m in (0.001, 0.1, 1.0)]
    out += [(f"study/skew_{k}", ["--skew", k], FED) for k in ("type", "label")]
    return out


def summary(runs_dir):
    """One row per (experiment, setting): test AUPRC and recall at the 1 % budget, mean ± 95 % interval over seeds."""
    groups = {}
    for f in sorted([*runs_dir.glob("fed_transformer/*/seed_*/metrics.json"), *runs_dir.glob("study/*/*/seed_*/metrics.json")]):
        r = json.loads(f.read_text(encoding="utf-8"))
        if "test" in r and "val_auprc" in r:          # the gradient-boosting references have their own table
            groups.setdefault((f.parents[2].name, r["setting"]), []).append(r)
    fmt = lambda v: f"{mean_ci(v)[0]:.3f}" + (f" ± {mean_ci(v)[1]:.3f}" if len(v) > 1 else "")
    lines = ["# All experiments (test split, mean ± 95 % interval over seeds)", "",
             "`fed_transformer` is the main run. Baseline gradient-boosting rows are in `fed_transformer/results.md`.", "",
             "| experiment | setting | seeds | validation AUPRC | test AUPRC | recall @1% | F1 |", "|---|---|---|---|---|---|---|"]
    for (name, setting), rs in groups.items():
        lines.append(f"| {name} | {setting} | {len(rs)} | {np.mean([r['val_auprc'] for r in rs]):.3f} | {fmt([r['test']['auprc'] for r in rs])} | "
                     f"{fmt([r['test']['recall@1.0%'] for r in rs])} | {fmt([r['test']['f1'] for r in rs])} |")
    (runs_dir / "all_experiments.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return groups


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data" / "views" / "case_sequences_v1.npz"))
    ap.add_argument("--runs", default=str(ROOT / "results" / "runs"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--rounds", type=int)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--topic", default="")
    ap.add_argument("--alert-every", type=int, default=5)
    ap.add_argument("--ntfy-url", default="https://ntfy.sh")
    ap.add_argument("--only", nargs="*", help="run only these step folders")
    ap.add_argument("--wait-seconds", type=int, default=60)
    a = ap.parse_args(argv)
    runs = Path(a.runs)
    qdir = runs / "queue"
    qdir.mkdir(parents=True, exist_ok=True)
    (qdir / "status.json").unlink(missing_ok=True)
    log = open(qdir / "queue.log", "a", encoding="utf-8")
    plan = [s for s in steps() if not a.only or s[0] in a.only]
    total = sum(len(s[2]) for s in plan) * len(a.seeds)

    def say(line):
        log.write(line.rstrip("\n") + "\n")
        log.flush()

    def alert(text):
        say(f"{datetime.now():%Y-%m-%d %H:%M:%S}  alert: {text}")
        if a.topic:
            try:
                req = urllib.request.Request(f"{a.ntfy_url.rstrip('/')}/{a.topic}", data=text.encode("ascii", "replace"),
                                             headers={"Title": "FedShield queue"}, method="POST")
                urllib.request.urlopen(req, timeout=20).read()
            except Exception as e:
                say(f"could not send the alert ({e})")

    def count():
        return sum((runs / d / s / f"seed_{k}" / "metrics.json").exists() for d, _, ss in plan for s in ss for k in a.seeds)

    def main_run_alive():
        try:
            p = psutil.Process(json.loads((runs / "fed_transformer" / "launch.json").read_text())["pid"])
            return p.is_running() and p.status() != psutil.STATUS_ZOMBIE and "fed_launcher" in " ".join(p.cmdline())
        except (psutil.Error, OSError, ValueError, KeyError):
            return False

    def child(cmd):
        p = subprocess.Popen([sys.executable, "-u", *cmd], cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace", env=dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1"))
        last = ""
        for line in p.stdout:
            say(line)
            last = line.strip() or last
            if line.startswith("DONE"):
                n = count()
                if n % a.alert_every == 0:
                    alert(f"{n}/{total} runs done. Latest: {line[5:].split(':')[0].strip()}")
        if p.wait() != 0:
            raise RuntimeError(f"{Path(cmd[0]).name} ended with code {p.returncode}: {last[:200]}")

    keep_awake()
    alert(f"Queue started: {len(plan)} steps, {total} runs ({count()} already done). Alert every {a.alert_every} runs and after each step.")
    if main_run_alive():
        alert("Waiting for the main run (notebook 05) to finish first.")
        while main_run_alive():
            time.sleep(a.wait_seconds)
    failed = []
    for n, (folder, extra, settings) in enumerate(plan, 1):
        common = ["--data", a.data, "--seeds", *map(str, a.seeds), "--out", str(runs / folder)]
        cmd = [str(ROOT / "scripts" / "run_fed_transformer.py"), *common, "--settings", *settings, "--device", a.device, *extra]
        cmd += ["--rounds", str(a.rounds)] if a.rounds else []
        for attempt in (1, 2):
            try:
                say(f"{datetime.now():%Y-%m-%d %H:%M:%S}  step {n}/{len(plan)} {folder} (attempt {attempt})")
                if folder == "fed_transformer":
                    child([str(ROOT / "scripts" / "run_case_baselines.py"), *common])
                child(cmd)
                alert(f"Step {n}/{len(plan)} finished: {folder}. {count()}/{total} runs done.")
                break
            except Exception as e:
                alert(f"Step {folder} failed (attempt {attempt}): {e}")
                if attempt == 2:
                    failed.append(folder)
                else:
                    time.sleep(a.wait_seconds)
        try:
            summary(runs)
            if folder == "fed_transformer":
                from fedshield.eval import report
                report.write(runs / folder, runs / folder / "results.md", runs / folder / "results.png")
            shutil.make_archive(str(runs.parent / "fed_all_results"), "zip", runs, ".") if not a.only else None
        except Exception as e:
            say(f"summary/backup after {folder} failed: {e}")
    done = count()
    (qdir / "status.json").write_text(json.dumps({"ok": not failed and done == total, "runs_done": done, "runs_expected": total, "failed_steps": failed,
                                                  "ended": datetime.now().isoformat(timespec="seconds")}), encoding="utf-8")
    alert(f"QUEUE FINISHED: {done}/{total} runs done." + (f" Failed steps: {', '.join(failed)}." if failed else " No failed steps."))


if __name__ == "__main__":
    main()
