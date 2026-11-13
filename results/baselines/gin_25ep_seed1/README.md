# GIN on AML HI-Medium: seed 1, 25 epochs (RTX 5090)

First real baseline run, kept as a separate, fixed result. Official IBM Multi-GNN code, plain GIN, unmodified; started 2026-11-10 18:20, finished 2026-11-11 01:13
(8 training workers + 2 validation/test workers, 16.3 min per epoch, return code 0, no errors besides two harmless Windows print errors).

| | |
|---|---|
| Best epoch by validation F1 | **20** (the log counts from 0: epoch 19) |
| Validation F1 / **test F1** at that epoch | 40.04 % / **36.94 %** |
| Published (GIN, 100 epochs, 5 seeds) | 42.20 ± 0.44 % |

Both selection rules (the official `best_test_f1` and highest validation F1) pick the same epoch. The test F1 moves by about ±1.5 points between epochs (mean 35.3 % over
epochs 16 to 25), so one seed and one epoch is not a precise estimate. Validation F1 plateaus near 37 to 38 % from epoch 11; whether 100 epochs reach 42.2 % is not known from this run.

Files: `train.log` (the per-epoch log), `metrics.json` (parsed per-epoch numbers + run settings), `epochs.md`, `results.md`, `learning_curve.png`,
`data_config.json`, `model_settings.json`, `checkpoint_best_val_epoch20.tar` (weights + optimizer at the best validation epoch, 0.5 MB), `launcher_output.txt`.
Regenerate the chart and tables with `python scripts/save_run_report.py results/baselines/gin_25ep_seed1`.
