"""Summarise the finished seeds of a GIN run folder: curves, a per-seed table, the 2+-seed mean, and the epoch-noise figures.

    python scripts/summarize_gin_seeds.py results/baselines/gin_100ep_2seeds results/baselines/gin_100ep_seeds345 --out results/baselines/gin_100ep_5seeds
Reads <dir>/seed_*/train.log; writes <dir>/results.md, learning_curve_seed<N>.png and seeds_compared.png and seeds_vs_paper.png.
Epochs are 1-based here (the official log counts from 0).
"""
import argparse
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from fedshield.baselines.gin import TARGET_MEAN, TARGET_STD, aggregate, argmax_val, epoch_seconds, official_best
from fedshield.baselines.report import curve_figure, epochs_from_log, seed_dots_figure, seed_panels_figure

ap = argparse.ArgumentParser()
ap.add_argument("run_dir", nargs="+", help="one or more folders holding seed_<n>/train.log")
ap.add_argument("--out", help="folder for the summary (default: the first run folder)")
ap.add_argument("--title", default="GIN on AML Medium HI")
ap.add_argument("--tail", type=int, default=20, help="number of last epochs for the late-training average")
a = ap.parse_args()
d = Path(a.out or a.run_dir[0])
d.mkdir(parents=True, exist_ok=True)

rows, runs = [], {}
for sd in sorted((s for r in a.run_dir for s in Path(r).glob("seed_*")), key=lambda p: int(p.name[5:])):
    ep = epochs_from_log(sd)
    if not ep:
        continue
    n = int(sd.name[5:])
    runs[f"seed {n}"] = ep
    ob, am = official_best(ep), argmax_val(ep)
    t = [100 * e["test_f1"] for e in ep]
    v = [100 * e["val_f1"] for e in ep]
    secs = epoch_seconds(ep)
    rows.append(dict(seed=n, epochs=len(ep), sel_epoch=ob[0] + 1, sel_val=100 * ob[1], sel_test=100 * ob[2], am_epoch=am[0] + 1, am_test=100 * am[2],
                     tail_test=st.mean(t[-a.tail:]), tail_test_sd=st.pstdev(t[-a.tail:]), tail_val=st.mean(v[-a.tail:]),
                     min_per_epoch=st.median(secs) / 60, hours=(ep[-1]["t_end"] - ep[0]["t_end"]).total_seconds() / 3600 + st.median(secs) / 3600))
    curve_figure(ep, f"{a.title}: seed {n}", target_label=f"Paper: {TARGET_MEAN:.1f}% (GIN, 100 epochs, 5 seeds)").savefig(d / f"learning_curve_seed{n}.png", bbox_inches="tight")
if not rows:
    raise SystemExit(f"no seed_*/train.log with completed epochs in {d}")
seed_dots_figure({r["seed"]: (r["sel_test"], r["tail_test"]) for r in rows}, tail=a.tail).savefig(d / "seeds_vs_paper.png", bbox_inches="tight")
seed_panels_figure(runs, title=f"{a.title}: seeds compared").savefig(d / "seeds_compared.png", bbox_inches="tight")

agg = aggregate([r["sel_test"] for r in rows])
tail_mean = st.mean(r["tail_test"] for r in rows)
md = [f"# {a.title}", "",
      f"Published (Egressy et al. 2024, Table 2, GIN, AML Medium HI): minority-class test F1 **{TARGET_MEAN} ± {TARGET_STD} %** (5 seeds, 100 epochs).", "",
      "## Per seed, epoch chosen on validation F1 (the official rule)", "",
      "| seed | epochs | selected epoch | validation F1 % | **test F1 %** | highest-validation rule: epoch / test F1 % |", "|---|---|---|---|---|---|"]
md += [f"| {r['seed']} | {r['epochs']} | {r['sel_epoch']} | {r['sel_val']:.2f} | **{r['sel_test']:.2f}** | {r['am_epoch']} / {r['am_test']:.2f} |" for r in rows]
md += ["", f"**{agg['n_seeds']} seeds: mean {agg['mean']:.2f} %, sample standard deviation {agg['std_sample']:.2f}** (population {agg['std_population']:.2f}). "
       f"Gap to the published mean: {agg['gap_to_target']:+.2f} points; inside the published range ({TARGET_MEAN - TARGET_STD:.2f} to {TARGET_MEAN + TARGET_STD:.2f}): "
       f"{'yes' if agg['within_published_range'] else 'no'}.", "",
       f"## How stable is the number? Last {a.tail} epochs", "",
       "| seed | mean test F1 % | spread between epochs (std) | mean validation F1 % |", "|---|---|---|---|"]
md += [f"| {r['seed']} | {r['tail_test']:.2f} | {r['tail_test_sd']:.2f} | {r['tail_val']:.2f} |" for r in rows]
md += ["", f"Mean over seeds of the late-training test F1: **{tail_mean:.2f} %**. The epoch-chosen numbers above are the best of {rows[0]['epochs']} noisy validation values, "
       "so they are optimistic; this late-training average is the more typical level.", "",
       "## Cost", "", "| seed | median minutes per epoch | total hours |", "|---|---|---|"]
md += [f"| {r['seed']} | {r['min_per_epoch']:.1f} | {r['hours']:.1f} |" for r in rows]
(d / "results.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
