"""Parse the training log of IBM's Multi-GNN code and reproduce its headline metric.

The official code logs `Train F1`, `Validation F1` and `Test F1` every epoch and reports `best_test_f1` to wandb (which we switch
off with --testing). We recompute it from the log with the same rule as `train_homo`:

    best_val = 0
    epoch 0:                      best_test = test_f1(0)             (best_val is NOT updated at epoch 0)
    epoch k > 0 and val_f1 > best_val:  best_val = val_f1; best_test = test_f1(k)

so the reported number is the test F1 of the last epoch that improved on the best validation F1 seen from epoch 1 on.
"""
import re
from datetime import datetime

import numpy as np

LINE = re.compile(r"^(?P<ts>\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+)\s+\[[A-Z ]+\]\s+(?P<msg>.*)$")
F1 = re.compile(r"^(Train|Validation|Test) F1: (?P<v>[0-9.]+)$")
TARGET_MEAN, TARGET_STD = 42.20, 0.44          # Egressy et al. 2024, Table 2, GIN, AML Medium HI (minority-class F1, %)


def parse_log(text: str):
    """Return one dict per COMPLETED epoch: {epoch, train_f1, val_f1, test_f1, t_end}. Incomplete trailing epochs are dropped."""
    epochs, cur = [], {}
    for raw in text.splitlines():
        m = LINE.match(raw.strip())
        if not m:
            continue
        f = F1.match(m.group("msg").strip())
        if not f:
            continue
        key = {"Train": "train_f1", "Validation": "val_f1", "Test": "test_f1"}[f.group(1)]
        cur[key] = float(f.group("v"))
        cur["t_end"] = datetime.strptime(m.group("ts"), "%Y-%m-%d %H:%M:%S,%f")
        if key == "test_f1":                       # the official loop logs train, validation, test in this order
            if {"train_f1", "val_f1"} <= cur.keys():
                epochs.append({"epoch": len(epochs), **cur})
            cur = {}
    return epochs


def official_best(epochs):
    """Test F1 under the official `best_test_f1` rule (see module docstring). Returns (epoch, val_f1, test_f1) or None."""
    best_val, best = 0.0, None
    for e in epochs:
        if e["epoch"] == 0:
            best = e
        elif e["val_f1"] > best_val:
            best_val, best = e["val_f1"], e
    return None if best is None else (best["epoch"], best["val_f1"], best["test_f1"])


def argmax_val(epochs):
    """Stricter alternative: test F1 at the epoch with the highest validation F1 over all epochs."""
    if not epochs:
        return None
    e = max(epochs, key=lambda x: x["val_f1"])
    return (e["epoch"], e["val_f1"], e["test_f1"])


def epoch_seconds(epochs):
    """Wall-clock seconds per epoch (differences between consecutive epoch-end timestamps)."""
    t = [e["t_end"] for e in epochs]
    return [(b - a).total_seconds() for a, b in zip(t, t[1:])]


def summarize(text: str, extra=None):
    ep = parse_log(text)
    ob, am = official_best(ep), argmax_val(ep)
    secs = epoch_seconds(ep)
    out = {"epochs_completed": len(ep),
           "official_rule": None if ob is None else {"epoch": ob[0], "val_f1": ob[1], "test_f1": ob[2]},
           "argmax_val_rule": None if am is None else {"epoch": am[0], "val_f1": am[1], "test_f1": am[2]},
           "median_epoch_seconds": float(np.median(secs)) if secs else None,
           "per_epoch": [{k: (v.isoformat() if k == "t_end" else v) for k, v in e.items()} for e in ep]}
    out.update(extra or {})
    return out


def aggregate(test_f1_percent):
    """Mean and standard deviation (both ddof conventions) over seeds, and the comparison with the published target."""
    x = np.asarray(test_f1_percent, dtype=float)
    mean, sd0 = float(x.mean()), float(x.std(ddof=0))
    sd1 = float(x.std(ddof=1)) if len(x) > 1 else float("nan")
    lo, hi = TARGET_MEAN - TARGET_STD, TARGET_MEAN + TARGET_STD
    return {"n_seeds": len(x), "mean": mean, "std_population": sd0, "std_sample": sd1, "target": f"{TARGET_MEAN} +/- {TARGET_STD}",
            "within_published_range": bool(lo <= mean <= hi), "gap_to_target": mean - TARGET_MEAN}
