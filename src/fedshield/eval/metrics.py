"""Case-level metrics (rules D4 and D7): AUPRC, minority-class F1, precision / recall at a review budget, calibration, false-positive rate.

Everything that is "chosen" (the F1 threshold, the calibration map, the rule that turns fragment scores into a case score) is chosen on
validation and then applied unchanged to test.
"""
import math

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve

BUDGETS = (1.0, 0.5, 2.0)          # percent of ranked cases; the first one is the primary budget
AGGREGATIONS = ("max", "mean", "weighted", "noisy_or")


def aggregate_scores(n_cases, case, prob, weight, how):
    """Turn the scores of a case's fragments into one case score. Cases without any scored fragment get NaN."""
    seen = np.bincount(case, minlength=n_cases)
    if how == "max":
        out = np.full(n_cases, -np.inf)
        np.maximum.at(out, case, prob)
    elif how == "mean":
        out = np.bincount(case, prob, n_cases) / np.maximum(seen, 1)
    elif how == "weighted":
        out = np.bincount(case, prob * weight, n_cases) / np.maximum(np.bincount(case, weight, n_cases), 1e-12)
    elif how == "noisy_or":
        out = -np.expm1(np.bincount(case, np.log1p(-np.clip(prob, 0, 1 - 1e-7)), n_cases))
    else:
        raise ValueError(how)
    return np.where(seen > 0, out, np.nan)


def top_budget(score, pct, seed=0):
    """Boolean mask of the cases an analyst reviews: the top pct % by score (ties broken at random, fixed seed)."""
    k = max(1, math.ceil(len(score) * pct / 100))
    order = np.lexsort((np.random.default_rng(seed).random(len(score)), -score))
    mask = np.zeros(len(score), bool)
    mask[order[:k]] = True
    return mask


def best_f1_threshold(y, score):
    p, r, t = precision_recall_curve(y, score)
    f = 2 * p * r / np.maximum(p + r, 1e-12)
    return float(t[int(np.argmax(f[:-1]))])


def threshold_metrics(y, score, threshold):
    pred = score >= threshold
    tp, fp, fn = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum()), int((~pred & (y == 1)).sum())
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"f1": 2 * prec * rec / max(prec + rec, 1e-12), "precision": prec, "recall": rec, "fpr": fp / max(int((y == 0).sum()), 1)}


def ece(y, prob, bins=15):
    """Expected calibration error with equal-count bins (equal-width bins would put almost every case into the first one)."""
    order = np.argsort(prob, kind="stable")
    return float(sum(abs(y[i].mean() - prob[i].mean()) * len(i) for i in np.array_split(order, bins) if len(i)) / len(y))


def platt(val_y, val_score, score):
    """Logistic recalibration on the logit of the score, fitted on validation."""
    logit = lambda s: np.log(np.clip(s, 1e-7, 1 - 1e-7) / (1 - np.clip(s, 1e-7, 1 - 1e-7))).reshape(-1, 1)
    m = LogisticRegression(C=1e6, max_iter=1000).fit(logit(val_score), val_y)
    return m.predict_proba(logit(score))[:, 1]


def evaluate(val_y, val_score, y, score, scenario_type=None, type_names=(), structuring=None):
    """All metrics for one set of case scores (test), with every choice fitted on validation."""
    thr = best_f1_threshold(val_y, val_score)
    out = {"n_cases": int(len(y)), "positives": int(y.sum()), "base_rate": float(y.mean()),
           "auprc": float(average_precision_score(y, score)), "threshold_from_validation": thr, **threshold_metrics(y, score, thr),
           "ece_raw": ece(y, score), "ece_platt": ece(y, platt(val_y, val_score, score))}
    for b in BUDGETS:
        m = top_budget(score, b)
        out[f"precision@{b}%"] = float(y[m].mean())
        out[f"recall@{b}%"] = float(y[m].sum() / max(y.sum(), 1))
    if scenario_type is not None:
        m = top_budget(score, BUDGETS[0])
        out["recall@1%_by_type"] = {str(n): float(m[(scenario_type == i) & (y == 1)].mean()) for i, n in enumerate(type_names)
                                    if ((scenario_type == i) & (y == 1)).any()}
    if structuring is not None and (structuring & (y == 1)).any():
        out["recall@1%_structuring_like"] = float(top_budget(score, BUDGETS[0])[structuring & (y == 1)].mean())
    return out
