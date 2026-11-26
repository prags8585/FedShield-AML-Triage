# GIN baseline on AML HI-Medium: 5 seeds x 100 epochs (RTX 4090)

IBM's Multi-GNN code (commit 252b025, plain GIN, unmodified), our input built from `hi-medium-v1`, paper-style day split, 100 epochs, seeds 1 to 5.

| seed | run | selected epoch (validation F1) | validation F1 % | **test F1 %** | mean test F1 %, last 20 epochs |
|---|---|---|---|---|---|
| 1 | 2026-11-12 to 11-14 | 100 | 45.33 | **42.79** | 38.50 |
| 2 | 2026-11-14 to 11-15 | 94 | 46.70 | **46.77** | 40.31 |
| 3 | 2026-11-20 to 11-22 | 69 | 45.12 | **48.97** | 39.35 |
| 4 | 2026-11-22 to 11-23 | 71 | 46.91 | **48.85** | 40.40 |
| 5 | 2026-11-23 to 11-25 | 58 | 44.53 | **41.15** | 34.67 |
| **mean ± sample std** | | | | **45.71 ± 3.57** | **38.64 ± 2.36** |
| Published (Egressy et al. 2024, Table 2, GIN) | | | | 42.20 ± 0.44 | not reported |

## What can be claimed
- Under the official epoch-selection rule the mean over 5 seeds is **45.71 %, 3.5 points above** the published 42.20 %.
- It is **not inside** the published range (41.76 to 42.64). Say "reached and exceeded the published score, with much larger variation between seeds", not "reproduced exactly".
- The result depends strongly on the selected epoch: test F1 moves several points between neighbouring epochs, and the average of the last 20 epochs (38.64 %) is **below** the paper.
- The cause of the larger variation than the paper's ± 0.44 is not known.

## Differences between the runs
Seeds 1-2 used 10 training / 6 evaluation sampling workers, seeds 3-5 used 12 / 10 (only the speed of neighbour sampling is affected in intent; the random stream also changes).
Median epoch time was 21.8 to 22.2 minutes in both. Hardware: RTX 4090 (24 GB), 128 GB RAM, torch 2.7.0+cu128, Python 3.13. `git_commit` is "unknown" in `metrics.json`
because the lab PC had no git; the code was the repository ZIP, and the `baselines/` folder brought back after seeds 3-5 matched the repository.

## Where the evidence is
- Raw logs, settings, checkpoints: `../gin_100ep_2seeds/seed_1,2/` and `../gin_100ep_seeds345/seed_3,4,5/`; launcher records in each `run_info/`.
- Executed notebook of seeds 3-5 (phone-alert topic name removed, outputs untouched): `../gin_100ep_seeds345/notebook_run_executed_seeds345.ipynb`.
- Checklist for presenting the proof: `../../../docs/baseline_proof.md`.

Regenerate: `python scripts/summarize_gin_seeds.py results/baselines/gin_100ep_2seeds results/baselines/gin_100ep_seeds345 --out results/baselines/gin_100ep_5seeds`
