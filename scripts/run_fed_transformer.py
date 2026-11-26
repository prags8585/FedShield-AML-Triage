#!/usr/bin/env python
"""Train and evaluate the Temporal Transformer in one or more settings (steps 3A.3 - 3A.6).

    python scripts/run_fed_transformer.py --settings centralized centralized_fragments local fedavg fedprox --seeds 0 1 2 3 4

Settings
  centralized            one model, sees every case in full (upper bound)
  centralized_fragments  one model, data pooled but each branch's part of a case is a separate example (isolates the cost of split visibility)
  local                  one model per branch, trained on that branch's fragments only
  fedavg / fedprox       one shared model, trained on the branches' fragments; only weights and scalar numbers reach the server
Each run goes to <out>/<setting>/seed_<s>/ (config, history, metrics, scores, model). A finished run is skipped unless --force.
--no-test skips the test split completely (use it for any tuning).
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fedshield.data.views import CLIENTS, DROP_GROUPS, Cases                                                    # noqa: E402
from fedshield.eval.metrics import AGGREGATIONS, aggregate_scores, evaluate                        # noqa: E402
from fedshield.federated.core import ClientUpdate, Server, predict, to_device, train_epoch         # noqa: E402
from fedshield.models.fed_transformer import CaseTransformer                                       # noqa: E402
from fedshield.models.case_graph import CaseGraphNet                                              # noqa: E402
from fedshield.utils.config import load_config                                                     # noqa: E402
from fedshield.utils.seed import set_seed                                                          # noqa: E402
from fedshield.utils.io import save_run_metadata                                                   # noqa: E402

SETTINGS = ("centralized", "centralized_fragments", "local", "fedavg", "fedprox")
MODELS = {"transformer": CaseTransformer, "graph": CaseGraphNet}
SKEWS = ("none", "type", "label")


def skew_train(cases, view, client, skew, seed=0):
    """Make the branches' TRAINING data more unequal (validation and test are never changed).
    type:  each branch learns only from its own share of the scheme types (type number modulo 3 = branch).
    label: Europe and RestOfWorld keep a random 10 % of their positive training fragments."""
    pos = view.y == 1
    if skew == "type":
        drop = pos & (cases.a["scenario_type"][view.case] % 3 != client)
    elif client == 0:
        return view
    else:
        drop = pos & (np.random.default_rng(seed + client).random(len(view)) >= 0.1)
    return view.subset(~drop)


class Party:
    """The data one training party holds: its train and validation view on the device."""

    def __init__(self, name, cases, client, device, splits, skew="none"):
        self.name, self.client = name, client
        self.views = {s: cases.view(s, client) for s in splits}
        if skew != "none" and client is not None:
            self.views["train"] = skew_train(cases, self.views["train"], client, skew)
        self.data = {s: to_device(v, device) for s, v in self.views.items()}
        self.n = len(self.views["train"])

    def val_ap(self, model):
        return float(average_precision_score(self.views["val"].y, predict(model, self.data["val"])))


def case_scores(cases, parts):
    """parts: list of (view, probabilities). Returns (case index, fragment case, prob, weight) over all fragments."""
    case = np.concatenate([v.case for v, _ in parts])
    prob = np.concatenate([p for _, p in parts])
    weight = np.concatenate([v.mask.sum(1) for v, _ in parts]).astype(float)
    return case, prob, weight


def combine(cases, split, parts, how):
    case, prob, weight = case_scores(cases, parts)
    idx = cases.indices(split)
    s = aggregate_scores(cases.n_cases, case, prob, weight, how)[idx]
    assert not np.isnan(s).any(), "some cases were not scored by any party"
    return idx, s


def run(cases, cfg, setting, seed, out, device, test=True, log=print, model_name="transformer", skew="none"):
    tc = cfg["train"]
    set_seed(seed)
    rng = np.random.default_rng(seed)
    splits = ("train", "val") + (("test",) if test else ())
    new_model = lambda: MODELS[model_name](cases.n_currencies, cases.n_formats, **cfg["model"]).to(device)
    new_opt = lambda m: torch.optim.AdamW(m.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    if setting == "centralized":
        parties = [Party("all (full cases)", cases, None, device, splits)]
    else:
        parties = [Party(CLIENTS[k], cases, k, device, splits, skew) for k in range(len(CLIENTS))]

    val_idx = cases.indices("val")

    def global_val(model_for):
        """Case-level validation AUPRC with the best aggregation rule (the same rule list for every setting)."""
        parts = [(p.views["val"], predict(model_for(i), p.data["val"])) for i, p in enumerate(parties)]
        best = max(((float(average_precision_score(cases.label[val_idx], combine(cases, "val", parts, h)[1])), h) for h in AGGREGATIONS), key=lambda t: t[0])
        return best

    t0, history, comms = time.time(), [], []
    if setting == "centralized_fragments":       # pool the three fragment sets into one training party
        pooled = tuple(torch.cat([p.data["train"][k] for p in parties]) for k in range(4))
    if setting == "local":
        models, best_states = [new_model() for _ in parties], [None] * len(parties)
        for i, p in enumerate(parties):
            opt, best, bad = new_opt(models[i]), -1.0, 0
            for r in range(1, tc["max_rounds"] + 1):
                loss = train_epoch(models[i], p.data["train"], opt, rng, tc["batch_size"], tc["pos_weight"])
                ap = p.val_ap(models[i])              # early stopping uses only this branch's own validation data
                history.append({"party": p.name, "round": r, "loss": loss, "val_auprc": ap})
                log(f"{setting} seed {seed} {p.name} epoch {r}: loss {loss:.4f}  own validation AUPRC {ap:.4f}")
                if ap > best:
                    best, bad, best_states[i] = ap, 0, copy.deepcopy(models[i].state_dict())
                else:
                    bad += 1
                if bad >= tc["patience"]:
                    break
            models[i].load_state_dict(best_states[i])
    else:
        model = new_model()
        server = Server(model) if setting in ("fedavg", "fedprox") else None
        opts = None if server else new_opt(model)
        workers = [new_model() for _ in parties] if server else None
        best, bad, best_state, best_round = -1.0, 0, None, 0
        for r in range(1, tc["max_rounds"] + 1):
            if server:
                glob, updates = server.broadcast(), []
                for p, w in zip(parties, workers):
                    w.load_state_dict(glob)
                    gp = [q.detach().clone() for q in w.parameters()]
                    opt = new_opt(w)                      # a fresh optimiser every round: nothing but weights is carried over
                    for _ in range(tc["local_epochs"]):
                        loss = train_epoch(w, p.data["train"], opt, rng, tc["batch_size"], tc["pos_weight"], gp, tc["fedprox_mu"] if setting == "fedprox" else 0.0)
                    updates.append(server.receive(ClientUpdate(p.name, {k: v.detach().clone() for k, v in w.state_dict().items()}, p.n, {"loss": loss})))
                server.aggregate(updates)
                loss = float(np.average([u.scalars["loss"] for u in updates], weights=[u.n_samples for u in updates]))
            else:
                data = parties[0].data["train"] if setting == "centralized" else pooled
                loss = train_epoch(model, data, opts, rng, tc["batch_size"], tc["pos_weight"])
            ap, how = global_val(lambda i: model)
            history.append({"party": "global", "round": r, "loss": loss, "val_auprc": ap, "aggregation": how})
            log(f"{setting} seed {seed} round {r}: loss {loss:.4f}  validation AUPRC {ap:.4f} ({how})")
            if ap > best:
                best, bad, best_state, best_round = ap, 0, copy.deepcopy(model.state_dict()), r
            else:
                bad += 1
            if bad >= tc["patience"]:
                break
        model.load_state_dict(best_state)
        models = [model] * len(parties)
        if server:
            comms = server.log

    _, how = global_val(lambda i: models[i])
    result = {"setting": setting, "seed": seed, "model": model_name, "dropped_features": list(cases.drop), "train_skew": skew,
              "train_settings": dict(tc), "train_positives": {p.name: int(p.views["train"].y.sum()) for p in parties},
              "aggregation": "full case" if setting == "centralized" else how,
              "rounds_run": max(h["round"] for h in history), "train_seconds": round(time.time() - t0, 1), "parties": [p.name for p in parties]}
    run_dir = Path(out) / setting / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    scores = {}
    split_scores = {s: [(p.views[s], predict(models[i], p.data[s])) for i, p in enumerate(parties)] for s in splits if s != "train"}
    val_scores = combine(cases, "val", split_scores["val"], how)[1]
    scores["val"] = val_scores
    result["val_auprc"] = float(average_precision_score(cases.label[val_idx], val_scores))
    if test:
        idx, s = combine(cases, "test", split_scores["test"], how)
        scores["test"] = s
        result["test"] = evaluate(cases.label[val_idx], val_scores, cases.label[idx], s, cases.a["scenario_type"][idx], cases.a["scenario_types"], cases.a["structuring_like"][idx])
        if setting != "centralized":              # each branch judged only on what it can see: the plain local-vs-federated comparison
            result["per_branch"] = {}
            for i, p in enumerate(parties):
                (vv, vp), (tv, tp) = split_scores["val"][i], split_scores["test"][i]
                m = evaluate(vv.y, vp, tv.y, tp)
                result["per_branch"][p.name] = {k: m[k] for k in ("n_cases", "positives", "auprc", "f1", "precision@1.0%", "recall@1.0%")}
        # latency per case: every fragment of one case scored one after another (as a single scorer would), 200 test cases, first 10 dropped
        times = []
        for c in cases.indices("test")[:210]:
            frags = [(i, int(j)) for i, p in enumerate(parties) for j in np.flatnonzero(p.views["test"].case == c)]
            t = time.perf_counter()
            for i, j in frags:
                predict(models[i], tuple(x[j:j + 1] for x in parties[i].data["test"]))
            times.append((time.perf_counter() - t) * 1000)
        result["latency_ms"] = {"p50": float(np.percentile(times[10:], 50)), "p95": float(np.percentile(times[10:], 95)), "device": str(device)}
    for i, m in enumerate(models if setting == "local" else models[:1]):
        torch.save({k: v.cpu() for k, v in m.state_dict().items()}, run_dir / (f"model_{parties[i].name}.pt" if setting == "local" else "model.pt"))
    np.savez_compressed(run_dir / "scores.npz", **{f"{k}_score": v for k, v in scores.items()}, **{f"{k}_case": cases.indices(k) for k in scores})
    (run_dir / "history.json").write_text(json.dumps(history, indent=1))
    if comms:
        (run_dir / "comms_log.json").write_text(json.dumps(comms, indent=1))
    save_run_metadata(run_dir, cfg, seed, {"setting": setting, "device": str(device), "torch": torch.__version__,
                                           "gpu_name": torch.cuda.get_device_name(0) if str(device).startswith("cuda") else None})
    (run_dir / "metrics.json").write_text(json.dumps(result, indent=2))     # written last: marks the run as finished
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/fed_transformer.yaml")
    ap.add_argument("--data")
    ap.add_argument("--settings", nargs="+", choices=SETTINGS, default=list(SETTINGS))
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--out", default=str(ROOT / "results" / "runs" / "fed_transformer"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--rounds", type=int)
    ap.add_argument("--set", nargs="*", default=[], help="override train settings, e.g. --set pos_weight=30 lr=0.0005")
    ap.add_argument("--no-test", action="store_true")
    ap.add_argument("--model", choices=sorted(MODELS), default="transformer")
    ap.add_argument("--drop", nargs="*", default=[], choices=sorted(DROP_GROUPS), help="remove these feature groups")
    ap.add_argument("--skew", choices=SKEWS, default="none", help="make the branches' training data more unequal")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.rounds:
        cfg["train"]["max_rounds"] = a.rounds
    for kv in a.set:
        k, v = kv.split("=")
        cfg["train"][k] = type(cfg["train"][k])(v)
    device = a.device if a.device != "auto" else ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    data = Path(a.data or cfg["data"])
    cases = Cases(data if data.is_absolute() else ROOT / data, drop=a.drop)
    print(f"device {device}; {cases.n_cases:,} cases, longest {cases.max_len} transactions", flush=True)
    for seed in a.seeds if a.seeds is not None else cfg["seeds"]:
        for setting in a.settings:
            done = Path(a.out) / setting / f"seed_{seed}" / "metrics.json"
            if done.exists() and not a.force:
                print(f"{setting} seed {seed}: already finished, skipped", flush=True)
                continue
            r = run(cases, cfg, setting, seed, a.out, device, test=not a.no_test, log=lambda m: print(m, flush=True), model_name=a.model, skew=a.skew)
            msg = f"DONE {setting} seed {seed} in {r['train_seconds']:.0f} s: validation AUPRC {r['val_auprc']:.4f}"
            if "test" in r:
                t = r["test"]
                msg += f" | test AUPRC {t['auprc']:.4f}  F1 {t['f1']:.4f}  recall@1% {t['recall@1.0%']:.4f}"
            print(msg, flush=True)


if __name__ == "__main__":
    main()
