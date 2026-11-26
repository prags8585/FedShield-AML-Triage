# GIN baseline reproduction (AML Medium HI)

**Goal (decision D6).** Reproduce the published GIN result on the same dataset: minority-class F1 **42.20 ± 0.44** (Egressy et al., AAAI 2024,
Table 2, GIN row, AML Medium HI column). A reproduction checkpoint only; it is not a success threshold for the FedShield task.
Acceptance: the mean over 5 seeds lies in 41.76 to 42.64. If it does not, the gap is analysed and reported (see "If the number is off").

## What is reproduced
The authors' own code, unmodified (`baselines/multi_gnn/`, IBM/Multi-GNN commit `252b025`, Apache-2.0; see `PROVENANCE.md`), run as plain GIN:

```
python main.py --data Medium_HI --model gin --seed <s> --testing        # no --emlps / --reverse_mp / --ports / --ego
```
with the settings in the repo's `model_settings.json`: 2 GNN layers, hidden size 66, lr 0.0062, cross-entropy weights [1.0, 6.275],
dropout 0.0098 / 0.105, batch size 8,192, 100 epochs, neighbour sampling 100 per hop for 2 hops, node feature = constant 1,
edge features = Timestamp, Amount Received, Received Currency, Payment Format (z-normalised). The paper's split is by whole days
approximating 60/20/20 (train Sep 1-9, validation Sep 10-13, test Sep 14-28 on this dataset).

**Metric.** Test minority-class F1 at the epoch chosen by the official rule (`best_test_f1` in `train_homo`): epoch 0 sets the value, then the
test F1 of the last epoch whose validation F1 exceeds the best validation F1 seen from epoch 1 on. The official code only reports this to wandb,
which we disable, so `src/fedshield/baselines/gin.py` recomputes it from the training log (unit-tested). A stricter alternative (test F1 at the
epoch with the highest validation F1) is reported next to it. The paper does not say which standard-deviation convention it uses, so both are given.

## Pipeline
```
frozen dataset hi-medium-v1 ──► scripts/make_multignn_input.py ──► formatted_transactions.csv ──► baselines/run_gin.py (per seed) ──► train.log, metrics.json
 (private GitHub release)         (replicates the official formatter)   (1.98 GB, 5 s)              (official code, unmodified)        └─► baselines/aggregate_gin.py ──► results/tables/gin_repro.md
```

## Evidence that the input is the official one
- `scripts/make_multignn_input.py` reproduces `format_kaggle_files.py` (ids by first appearance with sender before receiver, currency ids with receiving
  before payment currency, Timestamp = seconds since the first row's midnight + 10, amounts through C's `%f`, stable sort by Timestamp).
- `tests/test_multignn_adapter.py`: matches a line-for-line port of the official loop on a hand-made file with unsorted times, same-minute ties,
  padded bank codes, an account shared by two banks, and Bitcoin amounts that the official pipeline rounds to 6 decimals.
- `baselines/verify_adapter.py`: runs the **unmodified official script** on the first N real raw rows and compares every value with the adapter.
  On 300,000 real rows: 0 mismatching values in all 10 columns, identical dtypes. On this Mac the official script ran with a small pandas stand-in
  for the `datatable` package (no Apple-silicon build); on the lab machine `lab_run.sh verify` runs it with the real library.
- Full scale: 31,898,238 rows, 2,077,023 nodes (equal to our (bank, account) pair count), 15 currencies, 7 payment formats, 35,230 laundering rows, written in 5 s.

## How to run (GPU machine)
```bash
bash baselines/lab_setup.sh          # once: PyTorch + PyG + the project, with a GPU smoke test
bash baselines/lab_run.sh data       # download the frozen dataset (private release) and build the official input file
bash baselines/lab_run.sh verify     # adapter vs the real official script on 300k rows (needs the raw file; downloads it)
bash baselines/lab_run.sh pilot      # 2 epochs of seed 1: measures time per epoch and GPU memory
bash baselines/lab_run.sh full       # seeds 1..5 in the background; PARALLEL=2 runs two at once if RAM/CPU allow
bash baselines/lab_run.sh status     # progress, epoch time, GPU use
bash baselines/lab_run.sh aggregate  # mean +/- std vs 42.20 +/- 0.44
```
Each seed writes `results/runs/gin_repro/seed_<s>/{train.log, metrics.json, data_config.json, model_settings.json}`; `metrics.json` records the command,
GPU, git commit, input-file checksum, per-epoch F1s and wall time.

## Windows lab machine (RTX 5090 / 4090, 128 GB RAM, 32 cores, no Python/git preinstalled)
Scripts: `baselines/lab_setup.ps1`, `baselines/lab_run.ps1` (PowerShell), `baselines/run_seeds.py` (parallel launcher). The input file is shipped ready-made
(`formatted_transactions.csv.gz`, 573 MB, in the private release `gin-input-v1`), so the lab machine needs neither git, nor DuckDB, nor the raw data.

**Setup day (today):**
1. Install Python 3.11 for the current user (`winget install -e --id Python.Python.3.11 --scope user`, or the python.org installer with "current user only").
2. In a browser logged in to GitHub, download the repository ZIP and the two `gin-input-v1` release files; unzip to a path without spaces (e.g. `C:\gin\repo`, `C:\gin\input`); sign out.
3. `powershell -ExecutionPolicy Bypass -File baselines\lab_setup.ps1` (PyTorch 2.7 with CUDA 12.8, which RTX 50-series GPUs require; PyG with pyg-lib/torch-scatter/torch-sparse; GPU smoke test).
4. `... lab_run.ps1 -Stage unpack -InputDir C:\gin\input`, then `-Stage pilot` (1 seed, 2 epochs) and `-Stage pilot2` (2 seeds at once).
   These give: seconds per epoch, peak RAM per run, GPU memory, and how much concurrency slows each run.

**Run day (24 h):** decide from the pilot, then `-Stage full -Seeds 1,2,3,4,5 -Parallel <k>`; `-Stage status` any time (partial results are always parsed, so even
unfinished runs give a best-so-far number); `-Stage aggregate` at the end. Keep the user session signed in (lock the screen only); the runner asks Windows not to sleep.

Time budget for 24 h: launch within the first hour, runs for up to about 20 h, aggregation and write-up in the last 2 to 3 h as buffer.
Rule from the pilot: all five seeds in parallel if peak RAM per run x 5 fits in 128 GB and the slowdown is acceptable; otherwise 3 or 4 at once followed by the rest.
If 100 epochs per seed cannot fit, reduce the number of epochs for all seeds equally and document it as a deviation from the paper.

**GPU only.** `run_gin.py` refuses to start unless a CUDA operation really runs on the GPU (it prints `GPU OK: <name>`); the official code would otherwise
fall back to the CPU silently. The model's computation runs on the GPU. Neighbour sampling (choosing each batch's neighbours) is done by the official loader on the
CPU; that is how the authors' code works and it is not changed.

**Measured on the RTX 5090 PC (pilot, 2 epochs, full data):** about 23.4 minutes per epoch, so 100 epochs is about 39 hours per run; one run uses roughly 25-30 GB of RAM and
a large part of the GPU memory, so only one run fits at a time (64 GB RAM, 32 GB GPU). The official single-process neighbour sampler leaves the GPU at ~6% and uses ~3 of 24 cores.
`baselines/fast_main.py` runs the authors' `main.py` unmodified with parallel sampling workers (`--sampler-workers N`) and an optional GPU memory cap (`--gpu-fraction`);
`lab_run.ps1 -Stage speedtest` measures the effect on a sample.

## Cost
The paper reports 1,876 s of training for GIN on the 5M-edge dataset on an RTX 3090 (Table 5). Scaling by edge count (6.4x) suggests roughly 3 hours per
seed, about 15 hours for 5 sequential seeds. This is an **estimate**; the pilot replaces it with a measured epoch time. Evaluation on the validation and test
graphs runs every epoch, and neighbour sampling runs on the CPU, so CPU cores and RAM matter as much as the GPU.

## If the number is off
In order, without ever tuning on the test set:
1. Check the inputs: the adapter check, the split printed in the log (train 61%, validation 17%, test 22% of transactions expected), the illicit ratio of 0.11%.
2. The repo ships one set of hyperparameters (probably tuned on a smaller dataset) while the paper tunes per dataset by random search on validation
   (10-50 samples over layers, hidden size, lr, dropout and minority-class weight). Run that search with `run_gin.py --w-ce2 <x>` (and the other parameters), choose by
   **validation** F1, then rerun 5 seeds.
3. Report the final gap honestly next to the published number (decision D6).

## Caveats
- The baseline uses the absolute `Timestamp` as an edge feature, so it inherits the late-period artifact (rules R4, R7, R17): 4,084 of the 11,016 test positives
  are in the last days. FedShield's own models avoid absolute time.
- The official data loader z-normalises each split with its own statistics and every epoch evaluates the full validation and test graphs; we keep this as is.
- Seeds 1-5 (the official default seed is 1). The paper says "five different random seeds" without listing them.

## Result of the full runs (2026-11-15): 2 seeds x 100 epochs, RTX 4090
Seed 1: test F1 **42.79 %** (selected epoch 100), seed 2: **46.77 %** (epoch 94); mean 44.78 %, sample standard deviation 2.81, against the published 42.20 ± 0.44 %.
The mean of the last 20 epochs is 38.5 % and 40.3 %, so the figure depends strongly on the selected epoch; both seeds are only a rough indication (the paper uses 5).
Seed 1 alone is 0.15 points above the published range, so the strict acceptance rule above ("mean inside 41.76 to 42.64") is not met literally: the baseline is above it.
Details, caveats, charts and the raw logs: `results/baselines/gin_100ep_2seeds/` (README, results.md). The earlier 25-epoch run (RTX 5090, 36.94 % at epoch 20): `results/baselines/gin_25ep_seed1/`.
Notebook for the run: `notebooks/03_gin_100epoch_run.ipynb` (guide: `docs/gin_100ep_notebook.md`).

## Final result (2026-11-25): 5 seeds x 100 epochs
Test minority-class F1 at the validation-selected epoch: 42.79, 46.77, 48.97, 48.85, 41.15 %; **mean 45.71 %, sample standard deviation 3.57** against the published 42.20 ± 0.44 %
(above the published range). Mean of the last 20 epochs: 38.64 %. This replaces the 2-seed summary above. Details: `results/baselines/gin_100ep_5seeds/`.
