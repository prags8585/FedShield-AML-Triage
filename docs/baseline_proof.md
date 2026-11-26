# Proving how the GIN baseline was produced

Show these in order. All paths are in this repository.

| # | Question | What to show |
|---|---|---|
| 1 | What are you reproducing? | The paper's Table 2, GIN row, AML Medium HI: 42.20 ± 0.44 (Egressy et al., AAAI 2024). Open the paper itself. |
| 2 | Whose code? | `baselines/multi_gnn/` and its `PROVENANCE.md` (IBM/Multi-GNN, commit 252b025, Apache-2.0), run unmodified. `baselines/fast_main.py` and `fast_loader.py` are ours: they only run neighbour sampling in parallel. |
| 3 | What data? | IBM AMLworld HI-Medium; `manifests/HI-Medium_manifest.json` (raw file checksums), `manifests/hi-medium-v1_manifest.json` (frozen version); `docs/eda_verification.md`. |
| 4 | Is your input the same as the authors'? | `scripts/make_multignn_input.py`, `baselines/verify_adapter.py`, `tests/test_multignn_adapter.py` (compared with the official script on 300,000 real rows). The notebook shows the input file's checksum matching. |
| 5 | Which settings? | `baselines/multi_gnn/model_settings.json`; each `seed_<n>/model_settings.json`; the command line at the top of each `run_info/seed_<n>.out` (seeds 3-5) or launcher output (seeds 1-2). |
| 6 | Did it really run on the GPU for 100 epochs? | Executed notebook `results/baselines/gin_100ep_seeds345/notebook_run_executed_seeds345.ipynb`: GPU check, launch time, final status, evidence table (log checksums, first and last epoch times, return codes). `seed_<n>/train.log` has a time stamp on every epoch. |
| 7 | How is the reported number computed? | `src/fedshield/baselines/gin.py` (the official rule: test F1 at the epoch chosen on validation F1) and `tests/test_gin_logs.py`. |
| 8 | Results | `results/baselines/gin_100ep_5seeds/` (table, per-seed curves, seeds against the paper). |
| 9 | Can it be re-run? | `docs/gin_seeds345.md`, `notebooks/04_gin_seeds_3_4_5_run.ipynb`; the input file is in the release `gin-input-v1`. |
| 10 | History | The GitHub commit list and releases. |

## Say these yourself, before being asked
- The mean (45.71) is above the paper's range; this is not an exact match.
- Run-to-run variation (3.57) is much larger than the paper's (0.44), and the cause is not known.
- The last-20-epoch average (38.64) is below the paper.
- Seeds 1 and 2 were run before seeds 3-5, with fewer sampling workers.
- The lab PC had no git, so `metrics.json` does not record the commit.

## Gaps in the evidence
- Seeds 1-2: raw logs, checkpoints and launcher records are in the repository; check whether the executed seed-1 notebook has been committed. Seed 2 ran from a script, so it has no notebook of its own.
- Checksums show a log has not changed since the notebook printed them (seeds 3-5); they do not by themselves prove who ran it.
