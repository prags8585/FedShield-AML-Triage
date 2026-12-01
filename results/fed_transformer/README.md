# Federated Temporal Transformer: results (case benchmark, test split)

160 runs, 5 seeds each (0 to 4), one RTX 4090, run unattended by `scripts/fed_queue.py` (notebook `notebook_queue_executed.ipynb`, start `2026-11-25 18:22`, end `2026-11-26 07:24`,
160 of 160 runs finished, no failed step; `runs/queue/queue.log`). Python 3.13.2, torch 2.7.0+cu128. Settings: `configs/fed_transformer.yaml` **as it was for this run, with a round limit of 60**
(early stopping after 10 rounds without a better validation AUPRC). Rules and limits: `docs/protocol.md` (proposed). Tables: `runs/all_experiments.md`, `runs/fed_transformer/results.md`.

![models](models_compared.png)

## Main benchmark (AUPRC on 539 positive and 53,900 negative test cases)
| Setting | Transformer | Graph model on the same cases |
|---|---|---|
| Local only (3 separate models) | 0.798 ± 0.011 | 0.817 ± 0.012 |
| Federated, FedAvg | 0.803 ± 0.006 | 0.818 ± 0.011 |
| Federated, FedProx | 0.794 ± 0.014 | 0.812 ± 0.014 |
| Pooled data, cases split by branch | 0.827 ± 0.006 | not run |
| Centralized, full cases | 0.841 ± 0.013 | 0.858 ± 0.008 |

Reference models (gradient boosting, pooled data): cross-branch spread only 0.225, case shape only 0.640, case summaries 0.803.

## What the results show (paired differences over the same 5 seeds, mean ± 95 % interval)
1. **With similar branches, federated and local-only are tied**: FedAvg minus local +0.005 ± 0.013. Centralized beats FedAvg by +0.038 ± 0.015 (5 of 5 seeds); of that, 0.015 is
   split visibility (centralized vs pooled-split) and 0.024 is federation (pooled-split vs FedAvg, 5 of 5 seeds).
2. **Federation helps the smallest branch**: Rest of World, FedAvg minus local +0.038 ± 0.017 (5 of 5 seeds). It does not help the two larger branches.
3. **With uneven branches federated clearly beats local-only**: laundering-rate skew FedAvg +0.077 ± 0.040, FedProx +0.103 ± 0.041; scheme-type skew FedAvg +0.024 ± 0.036, FedProx +0.055 ± 0.014.
4. **The graph model on cases is better than the Transformer** in every setting that both ran (centralized +0.016 ± 0.016, FedAvg +0.015 ± 0.017, 5 of 5 seeds each). It is not the paper's GIN.
5. **What the models rely on** (centralized, loss of AUPRC when removed): amounts 0.097 ± 0.019, account structure 0.087 ± 0.023; branch flags 0.005 ± 0.018 and time gaps -0.002 ± 0.017 make no difference.
6. **FedProx**: no gain with similar branches; a strong penalty hurts (mu 0.001 / 0.01 / 0.1 / 1.0: 0.799 / 0.794 / 0.773 / 0.677). More local epochs (1 / 3 / 5): 0.803 / 0.809 / 0.801, no clear effect.

![uneven](uneven_branches.png)
![features](feature_removal.png)

## Caveats (state them with every number)
- **Round limit.** 2 of 5 FedAvg and 2 of 5 FedProx runs of the main benchmark stopped at the 60-round limit before early stopping, and so did all 5 runs of FedProx mu = 1.0 (4 of 5 at mu = 0.1).
  Federated numbers may be slightly low, and the mu result may reflect slow convergence. The limit is now 150 in `configs/fed_transformer.yaml`; a rerun is pending.
- Settings (learning rate, positive weight 3) were chosen for the centralized Transformer on validation (one seed) and used for every other model and setting; the graph model was not tuned.
- Cases are given, not discovered, and amounts alone are informative (`docs/protocol.md`). The scores are **not comparable** with the GIN baseline's transaction-level F1.
- Local-only case scores combine the three local models' scores (rule chosen on validation). Federation is simulated in one process; only weights and scalars reach the server (`runs/*/*/seed_*/comms_log.json`).
- The repository holds the small files. Model weights and per-case scores (190 MB) are in the release `fed-transformer-results-v1`.

## Files
`runs/fed_transformer/<setting>/seed_<n>/`: `metrics.json` (all metrics), `history.json` (per round), `config.yaml`, `meta.json` (GPU, torch), `comms_log.json` (federated runs); `runs/study/<experiment>/…` the same for the studies;
`runs/queue/`: log and status. Charts: `python scripts/make_fed_figures.py`. Tables: `python -c "from fedshield.eval import report; report.write('results/fed_transformer/runs/fed_transformer','results.md')"`.
