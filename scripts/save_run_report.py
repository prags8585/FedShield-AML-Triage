"""Write a learning-curve PNG, an epoch table and a results block for a finished (or running) GIN run.

    python scripts/save_run_report.py results/baselines/gin_25ep_seed1 --title "GIN on AML Medium HI: seed 1, 25 epochs"
Reads <run_dir>/train.log; writes learning_curve.png, epochs.md and results.md next to it.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from fedshield.baselines.report import curve_figure, epoch_table, epochs_from_log, results_markdown, to_markdown

ap = argparse.ArgumentParser()
ap.add_argument("run_dir")
ap.add_argument("--title", default="GIN on AML Medium HI")
a = ap.parse_args()
d = Path(a.run_dir)
ep = epochs_from_log(d)
if not ep:
    raise SystemExit(f"no completed epochs in {d / 'train.log'}")
curve_figure(ep, a.title).savefig(d / "learning_curve.png", bbox_inches="tight")
(d / "epochs.md").write_text(to_markdown(epoch_table(ep)) + "\n")
(d / "results.md").write_text(results_markdown(d.name, ep) + "\n")
print(f"{len(ep)} epochs -> {d / 'learning_curve.png'}, epochs.md, results.md")
