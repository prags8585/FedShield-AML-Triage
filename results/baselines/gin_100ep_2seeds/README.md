# GIN on AML HI-Medium: 2 seeds x 100 epochs (RTX 4090)

The full-length reproduction runs of the published GIN baseline (IBM Multi-GNN code, plain GIN, unmodified; decision D6). Seed 1 ran 2026-11-12 17:09 to 2026-11-14 05:09, seed 2
(started automatically by `baselines/chain_seed.py`) 2026-11-14 05:37 to 2026-11-15 18:00. Both finished with return code 0, no errors, no stalls.

| seed | selected epoch (validation F1) | validation F1 % | **test F1 %** | mean test F1 % of the last 20 epochs |
|---|---|---|---|---|
| 1 | 100 | 45.33 | **42.79** | 38.50 |
| 2 | 94 | 46.70 | **46.77** | 40.31 |

**2 seeds: mean 44.78 %, sample standard deviation 2.81.** Published: 42.20 ± 0.44 % (5 seeds). Full tables: `results.md`. Charts: `learning_curve_seed1.png`, `learning_curve_seed2.png`, `seeds_compared.png`.

## How to read this result (the caveats matter)
1. **Under the paper's rule the baseline reaches the published level.** Seed 1 is 0.15 points above the published range (41.76 to 42.64), seed 2 is 4.6 points above the published mean.
   We therefore report "reaches or exceeds 42.2 % under the official epoch-selection rule", not "reproduced within ± 0.44".
2. **The number depends on the chosen epoch.** Test F1 moves by about ±3 to 4 points from epoch to epoch even late in training (seed 2: 46.8 at epoch 94, 30.6 at epoch 99).
   The reported value is the best of 100 noisy validation values, so it is optimistic; the late-training average (38.5 and 40.3 %, mean 39.4 %) is below 42.2 %.
3. **Seed 1's selected epoch is the last one (100).** Its validation F1 peaked at the very end, so training had not visibly converged; the curve is flat-and-noisy from about epoch 30.
4. **The seeds differ by 4 points** (42.79 vs 46.77). The paper's ± 0.44 over 5 seeds is much tighter than anything seen here; two seeds cannot explain why.
   With 2 seeds we report both values and the mean with its sample standard deviation, not a precise estimate.
5. **A seed does not give a bit-identical run in this setup.** Seed 1 here and in the 25-epoch run (`../gin_25ep_seed1/`, RTX 5090) have different early curves: the GPU and the parallel
   sampling workers change the random stream.
6. Validation and test F1 are only partly related across epochs (correlation 0.75 for seed 1 and 0.52 for seed 2 over epochs 11 to 100), which is why epoch selection is noisy.

## Setup
RTX 4090 (24 GB), 128 GB RAM, torch 2.7.0+cu128, Python 3.13, 10 training and 6 validation/test sampling workers (`baselines/fast_main.py`, which only parallelises neighbour sampling),
median 21.8 and 22.1 min per epoch (about 36.4 and 36.8 hours per seed), GPU memory peak 15.5 and 18.6 GB reserved. The code was the repository as downloaded on 2026-11-12/13
(about commit `e02fe1c` plus `baselines/chain_seed.py` from `612abe3`); `git_commit` is "unknown" in `metrics.json` because the lab PC had no git.
Data: `hi-medium-v1` through `scripts/make_multignn_input.py`, split by day 61 / 17 / 22 % (train illicit ratio 0.08 %, validation 0.15 %, test 0.16 %).
Hyperparameters: the repo's `model_settings.json`, identical to the official file. Metric: minority-class F1 at the epoch chosen by the official `best_test_f1` rule (see `docs/gin_repro.md`).

## Files
- `seed_1/`, `seed_2/`: `train.log` (the per-epoch log), `metrics.json` (parsed per-epoch values and run settings), settings files, `logs.log`, and `models/checkpoint_True.tar`
  (weights and optimizer at the best-validation epoch seen during training, 0.5 MB).
- `run_info/`: the chain script's log (with the phone alerts), launch records and launcher output.
- `results.md`, `learning_curve_seed*.png`, `seeds_compared.png`: regenerate with `python scripts/summarize_gin_seeds.py results/baselines/gin_100ep_2seeds`.
- The paths inside `data_config.json`, `launch*.json` and `metrics.json` are those of the lab PC.
