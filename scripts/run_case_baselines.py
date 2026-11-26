#!/usr/bin/env python
"""Mandatory reference models for the case benchmark (rule R12), scored by the same harness as the Transformer. CPU only, about a minute.

    python scripts/run_case_baselines.py

cross_branch   gradient boosting on the cross-branch spread alone
all_shape      gradient boosting on every shape descriptor (counts, duration, total amount)
case_summaries gradient boosting on mean / max / min / std of the per-transaction features the Transformer sees, plus the shape descriptors.
               This is the strong "no deep learning, data pooled" reference: a sequence model shows value only by beating it.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fedshield.data.views import SHAPE_FEATURES, Cases        # noqa: E402
from fedshield.eval.metrics import evaluate                   # noqa: E402

NAMES = ("cross_branch", "all_shape", "case_summaries")


def features(cases, name, split):
    idx = cases.indices(split)
    shape = cases.a["shape"][idx]
    if name == "cross_branch":
        return shape[:, [SHAPE_FEATURES.index("n_clients"), SHAPE_FEATURES.index("cross_client_share")]]
    if name == "all_shape":
        return shape
    v = cases.view(split)
    assert (v.case == idx).all()
    m, n = v.mask[..., None], v.mask.sum(1)[:, None]
    mean = (v.cont * m).sum(1) / n
    std = np.sqrt((((v.cont - mean[:, None]) ** 2) * m).sum(1) / n)
    return np.hstack([mean, np.where(m, v.cont, -np.inf).max(1), np.where(m, v.cont, np.inf).min(1), std, shape])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data" / "views" / "case_sequences_v1.npz"))
    ap.add_argument("--out", default=str(ROOT / "results" / "runs" / "fed_transformer"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    a = ap.parse_args(argv)
    cases = Cases(a.data)
    iv, it = cases.indices("val"), cases.indices("test")
    for name in NAMES:
        tr, va, te = (features(cases, name, s) for s in ("train", "val", "test"))
        for seed in a.seeds:
            d = Path(a.out) / f"baseline_{name}" / f"seed_{seed}"
            if (d / "metrics.json").exists():
                continue
            # column subsampling makes the seeds differ; without it this model is deterministic
            model = HistGradientBoostingClassifier(random_state=seed, max_iter=100, max_features=0.8).fit(tr, cases.label[cases.indices("train")])
            pv, pt = model.predict_proba(va)[:, 1], model.predict_proba(te)[:, 1]
            t = evaluate(cases.label[iv], pv, cases.label[it], pt, cases.a["scenario_type"][it], cases.a["scenario_types"], cases.a["structuring_like"][it])
            d.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(d / "scores.npz", val_score=pv, val_case=iv, test_score=pt, test_case=it)
            (d / "metrics.json").write_text(json.dumps({"setting": f"baseline_{name}", "seed": seed, "test": t}, indent=2))
            print(f"{name} seed {seed}: test AUPRC {t['auprc']:.4f}  recall@1% {t['recall@1.0%']:.4f}", flush=True)


if __name__ == "__main__":
    main()
