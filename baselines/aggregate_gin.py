"""Aggregate the finished seeds of the GIN reproduction and compare with the published number.

    python baselines/aggregate_gin.py [--out-root results/runs/gin_repro]
Writes <out-root>/summary.json and results/tables/gin_repro.md; exits 1 if the mean is outside the published range.
"""
import argparse
import json
import sys
from pathlib import Path

from fedshield.baselines.gin import TARGET_MEAN, TARGET_STD, aggregate

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default=str(ROOT / "results" / "runs" / "gin_repro"))
    ap.add_argument("--table-out", default=str(ROOT / "results" / "tables" / "gin_repro.md"))
    a = ap.parse_args()
    runs = sorted(Path(a.out_root).glob("seed_*/metrics.json"))
    rows = []
    for p in runs:
        m = json.loads(p.read_text())
        if m.get("finished") and m.get("official_rule"):
            rows.append((m["seed"], m["epochs_completed"], m["official_rule"]["epoch"], 100 * m["official_rule"]["val_f1"],
                         100 * m["official_rule"]["test_f1"], 100 * m["argmax_val_rule"]["test_f1"], m.get("median_epoch_seconds")))
    if not rows:
        sys.exit("no finished seeds found")
    agg = aggregate([r[4] for r in rows])
    summary = {"seeds": [r[0] for r in rows], "test_f1_percent_official_rule": [round(r[4], 2) for r in rows], **agg}
    (Path(a.out_root) / "summary.json").write_text(json.dumps(summary, indent=2))
    md = ["# GIN baseline reproduction (AML Medium HI)", "",
          f"Published (Egressy et al. 2024, Table 2): minority-class F1 **{TARGET_MEAN} +/- {TARGET_STD}**.", "",
          "| Seed | Epochs | Best epoch | Val F1 (%) | Test F1 (%), official rule | Test F1 (%), argmax-val rule | Median epoch (s) |", "|---|---|---|---|---|---|---|"]
    md += [f"| {r[0]} | {r[1]} | {r[2]} | {r[3]:.2f} | {r[4]:.2f} | {r[5]:.2f} | {r[6]:.0f} |" for r in rows]
    md += ["", f"**Mean {agg['mean']:.2f}%**, std {agg['std_population']:.2f} (population) / {agg['std_sample']:.2f} (sample) over {agg['n_seeds']} seeds.",
           f"Gap to the published mean: {agg['gap_to_target']:+.2f} points. Within the published range ({TARGET_MEAN - TARGET_STD:.2f} to {TARGET_MEAN + TARGET_STD:.2f}): "
           f"**{'YES' if agg['within_published_range'] else 'NO'}**."]
    out = Path(a.table_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(md) + "\n")
    print("\n".join(md))
    sys.exit(0 if agg["within_published_range"] else 1)


if __name__ == "__main__":
    main()
