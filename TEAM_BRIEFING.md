# FedShield: Team Briefing (what we have done so far, in depth)

For: Group 5 teammates preparing tomorrow's presentation.
Project: **FedShield: Federated AML Triage for Cross-Branch Structuring** (DATA 298A).
Dataset: **IBM AMLworld AML-HI-Medium only** (decision D0).

The presentation covers three things:
1. EDA analysis and Airflow automation (Part 1 below)
2. Baseline creation: how we did it and the results (Part 2)
3. Next steps for 298A: 100-epoch run with 5 seeds, Federated Transformer, basic dashboard (Part 3)

Every number below comes from files in the repo. Where a number is not final, it says so.

---

## 0. The 60-second version

- We took IBM's synthetic bank-transaction dataset (31.9 million transfers, 0.11% are money laundering), checked and cleaned it, and froze one trusted version (`hi-medium-v1`).
- We split the banks into 3 pretend "branches" (US, Europe, Rest of World) because federated learning needs separate clients, and the data has no real branches.
- We turned the laundering schemes into **cases** (a case = one suspicious group of transfers, versus matched normal ones) so models can rank cases for an analyst.
- We automated the EDA with **Apache Airflow** (a 23-task pipeline that re-checks everything and loads a DuckDB warehouse).
- We reproduced the published **GIN** baseline with IBM's own code. After 25 epochs it reaches **36.9% test F1** against the paper's 42.20%. That is a partial run, not a final result.
- Next: a 100-epoch run (5 seeds), the **Federated Temporal Transformer**, and a first dashboard.

---

# PART 1: EDA and Airflow automation

## 1.1 What the raw dataset is (in plain words)

IBM AMLworld is a **simulated** bank world. IBM generated fake customers, accounts and banks, ran them for about four weeks, and secretly planted money-laundering schemes. Because it is simulated, the labels are known exactly, which real banks never have.

We use one variant, **HI-Medium** ("high laundering rate, medium size"). Three raw files, all untouched and checksummed (SHA-256, `manifests/HI-Medium_manifest.json`):

| Raw file | Size | What is inside |
|---|---|---|
| `HI-Medium_Trans.csv` | 3.0 GB, 31,898,238 rows | One row per money transfer: timestamp, sender bank + account, receiver bank + account, amount received / paid, currencies, payment format (Cheque, Credit Card, ACH, Cash, Reinvestment, Wire, Bitcoin), and a 0/1 **is_laundering** label |
| `HI-Medium_accounts.csv` | 145 MB, 2,087,786 rows | One row per account: bank, account number, entity (the owner) |
| `HI-Medium_Patterns.txt` | 2.3 MB, 31,011 lines | The **answer key** for the planted laundering schemes: for each scheme, its type (fan-out, cycle, etc.) and the exact transactions in it |

Headline facts: 35,230 laundering transfers (**0.110%**, so extreme imbalance), 2,756 laundering schemes, 2,087,786 accounts, 122,333 banks, period 2022-09-01 to 2022-09-28.

## 1.2 What we checked and cleaned (nothing was thrown away)

Cleaning code: `src/fedshield/data/clean.py`. Rule: every input row appears in the output.

| Problem found | What we did |
|---|---|
| The raw header repeats the word `Account` (two columns with the same name) | Named columns by position |
| Bank codes are zero-padded inconsistently (`010` and `0010` are the same bank, 58 such pairs) | Created canonical `from_bank_id` / `to_bank_id` (leading zeros stripped). **Always join on these.** Rule R1 |
| 24 account numbers exist under two different banks | An account is identified by the pair **(bank_id, account_number)**. Rule R2 |
| Up to 44,215 transfers share the same minute | No true order within a minute, so we break ties with the row number `txn_id`. Rule R3 |
| 20 exact duplicate rows | Kept (identical rows are not proof of an error) |
| Amounts in 15 currencies on wildly different scales (Bitcoin median 0.07, Yen 89,470, max 8.2e12 Rubles) | Models must normalise amounts per currency. Rule R5 |
| Timestamps, amounts, labels | Parsed to proper types; 0 bad values, 0 nulls, 0 rows lost |

Result of the integrity checks: the data is clean and matches the paper (0.110% laundering vs the paper's 0.11%).

## 1.3 What we merged

The three raw files were combined into a single **frozen dataset, `hi-medium-v1`** (6 Parquet files, 1.46 GB in total, byte-identical every time it is rebuilt):

| Frozen file | Rows | Contents |
|---|---|---|
| `transactions_v1` (1.39 GB) | 31,898,238 | Cleaned transfers + canonical bank ids + integer account/bank indexes (for graph models) + hashed account tokens + client id + label + scheme id + split + period |
| `accounts_v1` | 2,087,786 | Accounts, with the hashed token |
| `bank_clients` | 122,333 | Bank to region group to client (the pseudo-branches) |
| `scenarios_v1` | 2,756 | The laundering schemes (from the Patterns file) |
| `cases` | 274,821 | 2,721 positive + 272,100 matched negative cases |
| `case_transactions` | 1,876,432 | Which transfers belong to which case |

Two design points the team should be able to explain:
- **Privacy:** raw account ids are replaced with salted SHA-256 tokens (salt kept out of Git). Models only see tokens or integer indexes (R11).
- **Reproducibility:** the build is deterministic (seed 42); two independent builds produced identical bytes (R13). The checksums are in `manifests/hi-medium-v1_manifest.json`.

## 1.4 What the EDA found (the important findings)

Full detail: `docs/eda_findings_hi-medium.md`. The ones worth presenting:

1. **Only 64% of laundering belongs to a scheme.** Of 35,230 laundering transfers, 22,743 belong to one of the 2,756 schemes. The other 12,487 are isolated laundering rows with no scheme. Scheme transfers are 100% ACH.
2. **Eight scheme types, none named "structuring".** BIPARTITE 369, CYCLE 367, FAN-IN 355, FAN-OUT 345, STACK 336, RANDOM 331, SCATTER-GATHER 331, GATHER-SCATTER 322. Median 6 transfers per scheme, max 32. We define "structuring-like" as fan-out, fan-in, scatter-gather and gather-scatter (D3) and say clearly that this is a proxy. There is also no bunching just under the $10,000 limit.
3. **The time artifact.** Normal traffic runs at 1.9M to 4.5M transfers a day until Sep 16, then collapses to about 2,000 on Sep 17. From Sep 17 there are only 6,987 transfers and **58.5% are laundering**. So absolute time would be a cheat feature. Rule R4: no absolute-time features in FedShield models. It also matters for the baseline (Part 2): 37% of the paper-style test positives (4,084 of 11,016) sit in this tail.
4. **Shortcut check.** We tested each column on its own as a predictor. `payment_format` is the biggest shortcut (6.5x better than chance), amount second (4.4x), everything else about 1x. No single column gives the answer away. Every model is also run without `payment_format` (R6).
5. **Graph structure.** 86% of edges are repeats between the same account pair; the biggest connected component holds 77.6% of accounts; one hub account sends 1,076,979 transfers. Laundering accounts average 98.7 outgoing transfers vs 13.6 for the rest. Graph models therefore must sample neighbours (R15).
6. **Schemes reuse accounts.** 1,041 accounts appear in more than one scheme, and one connected group holds 449 schemes (16%). This drives how we split data (next section).

## 1.5 The three design decisions that came out of the EDA

**(a) Pseudo-branches (D1).** Real branches do not exist in the data. We derive 3 clients from the country in each bank's name:

| Client | Banks | Laundering rate |
|---|---|---|
| US-domestic | 42,621 | 0.124% |
| Europe | 36,740 | 0.128% |
| Rest of World | 42,972 | 0.073% |

Why region groups and not random groups: with region groups, laundering is **3.6x** more likely to cross branches than normal traffic (43.4% vs 12.1%). With random groups it is only 1.1x and 61% of normal traffic crosses anyway, which would make "cross-branch" meaningless. The clients also differ in label rate, which is a realistic non-identical-data test for federated learning. Caveat to state: branches are simulated, not observed.

**(b) Cases (D2).** A positive case is one laundering scheme. A negative case is a normal neighbourhood of similar size (100 negatives per positive). The case benchmark uses only the dense period (before Sep 17). That gives 2,721 positive cases (35 schemes lie entirely in the tail and 703 are truncated).

**(c) Splits that cannot leak (D5).** Schemes that share accounts are grouped, and whole groups go to train, validation or test:

| Split | Positive cases | Negative cases | Groups | Transactions |
|---|---|---|---|---|
| train | 1,636 | 163,600 | 524 | 18,123,266 |
| val | 546 | 54,600 | 316 | 6,947,640 |
| test | 539 | 53,900 | 280 | 6,827,332 |

We first tried a time-forward split. It was rejected: 60% of test positives were truncated schemes versus 13% in validation, so validation could not predict test. The final design is random by group with a fixed seed. **11 automated leakage checks** gate the build and all pass.

## 1.6 Honest limits (say these, the TA will ask)

- A classifier that sees only the **shape** of a case (counts of transfers, accounts, banks, duration, cross-region spread) already reaches **0.636 AUPRC, 64x the base rate**. So any model's case score must be compared with that shape baseline (R12). A model shows real value only by beating it.
- Negatives are random normal neighbourhoods, not hard look-alikes. 35% of negatives missed the matching tolerance.
- 12,487 isolated laundering transfers are outside the case benchmark and are evaluated only at transaction level.
- The branches and regions are derived from bank names in a synthetic dataset.
- The shape-baseline numbers move with the split design (an earlier build gave 0.236 / 0.453 / 0.227), so treat them as rough baselines, not exact thresholds.

## 1.7 Airflow automation

**Why Airflow:** the EDA used to be a set of scripts we ran by hand. Airflow turns it into a repeatable, monitored pipeline. If new data arrives, or someone changes code, the whole check re-runs and **fails loudly** instead of silently producing a wrong number.

DAG: `fedshield_eda` in `airflow/dags/fedshield_eda_dag.py`, **23 tasks**:

```
check_raw_files ──► build_interim ───────┐
                └─► ensure_frozen_dataset ┴─► 11 EDA section tasks (independent of each other; our SQLite SequentialExecutor runs them one at a time)
   integrity, quality, labels, leakage, entities, branches, regions, graph, amounts, temporal, scenarios
 ──► merge_findings ──► verify_eda ──► load_warehouse ──► warehouse_checks ──► choose_rebuild
 ──► [rebuild_compare | skip_rebuild] ──► render_notebook ──► report
```

What each stage does:
- `check_raw_files`: raw files exist and match their SHA-256.
- `build_interim` / `ensure_frozen_dataset`: clean raw to Parquet; confirm the frozen dataset is present and its checksums match the manifest.
- 11 EDA section tasks: one per analysis topic.
- `merge_findings`: combine into `findings.json`.
- `verify_eda`: **recompute the key numbers with separate code** and compare. The DAG fails if any differ (R20; result in `docs/eda_verification.md`).
- `load_warehouse`: load the frozen Parquet files into a **DuckDB warehouse** (`data/warehouse/fedshield.duckdb`): fact tables (`fact_transaction`, `fact_case`, `bridge_case_transaction`), dimensions (`dim_account`, `dim_bank_client`, `dim_scheme`), an `etl_audit` table (checksum + row counts per load), and views. The load fails if a row count or checksum differs from the manifest.
- `warehouse_checks`: 7 demo queries (`results/warehouse/demo_queries.md`).
- `rebuild_compare`: optional full rebuild to prove determinism.
- `render_notebook`, `report`: refresh the EDA notebook and a pipeline report.

Run record: 22 tasks succeeded, 1 skipped (the optional rebuild), about 3 min 47 s with the scheduler (about 179 s with `airflow dags test`).

**What the DAG does NOT do (important for honesty):** it verifies and re-analyses the frozen dataset; it does **not** build a *new* frozen version from new raw data. The one-time build is `scripts/build_v1.py`. Adding a build task is a possible follow-up. Our Airflow runs on SQLite with the SequentialExecutor (standalone mode), which is fine for a demo and not for production. The warehouse is a single DuckDB file, not a server.

How to run it for the demo (login credentials are in `airflow/home/standalone_admin_password.txt`, not in Git):
```bash
cd Project && source airflow/env.sh && airflow standalone      # UI at http://localhost:8080
```
Screenshots of the DAG list, grid, graph and a task log are in `docs/wb2/figures/airflow_*.png`, with the architecture and data-flow diagrams (`fig_architecture.png`, `fig_dataflow.png`, `fig_eda_dag.png`).

## 1.8 Where everything is (EDA)

| What | Location |
|---|---|
| Raw-to-clean code | `src/fedshield/data/` (`ingest.py`, `clean.py`, `tokenize.py`, `branches.py`, `cases.py`, `leakage.py`, `patterns.py`) |
| Build interim data | `scripts/build_data.py` |
| Build the frozen dataset `hi-medium-v1` | `scripts/build_v1.py` with `configs/data_hi-medium-v1.yaml` |
| Run the EDA (11 sections) | `scripts/run_eda.py` |
| Independent verification | `scripts/verify_eda.py` -> `docs/eda_verification.md` |
| Pipeline checks (raw, rebuild-compare, report) | `scripts/pipeline_checks.py` |
| EDA notebook | `scripts/make_eda_notebook.py`, `scripts/render_notebook.py` -> `notebooks/02_hi-medium_eda_walkthrough.ipynb` / `.html` |
| Data warehouse | `scripts/build_warehouse.py`, `scripts/warehouse_demo.py` -> `results/warehouse/demo_queries.md` |
| Airflow DAG and setup | `airflow/dags/fedshield_eda_dag.py`, `airflow/README.md`, `airflow/setup.sh`, `airflow/env.sh` |
| EDA outputs (CSV, JSON, PNG) | `results/eda/HI-Medium/` |
| Written findings and decisions | `docs/eda_findings_hi-medium.md`, `docs/decisions.md` (D0-D7, R1-R20) |
| Manifests (checksums) | `manifests/HI-Medium_manifest.json`, `manifests/hi-medium-v1_manifest.json` |
| Tests | `tests/` (`test_data.py`, `test_cases.py`, `test_utils.py`, ...) |

The frozen dataset itself is **not in Git** (1.5 GB); only its manifest is. It lives in `data/processed/hi-medium-v1/` and in a private GitHub release.

---

# PART 2: Baseline creation (GIN)

## 2.1 What a baseline is and why we need it

A baseline is the published method we must match before claiming our own model is better. We chose the one in the AMLworld paper:
**Egressy et al., AAAI 2024, "Provably Powerful Graph Neural Networks for Directed Multigraphs"**, GIN row, AML Medium HI column: **minority-class F1 = 42.20 ± 0.44** (decision D6). This is a reproduction checkpoint, not a success threshold for FedShield.

**GIN** is a graph neural network. Accounts are nodes and transfers are edges. Each layer lets every node mix in information from its neighbours. Here it is used to classify each transfer (edge) as laundering or not.

**F1** (on the laundering class only) balances precision and recall. With 0.11% positives, accuracy is meaningless (predicting "all normal" scores 99.9%), so minority-class F1 is the metric.

## 2.2 How we did it

1. **Used the authors' own code, unmodified.** IBM's Multi-GNN repo, commit `252b025` (Apache-2.0), copied to `baselines/multi_gnn/` with provenance recorded. Run as plain GIN: `python main.py --data Medium_HI --model gin --seed <s> --testing`.
2. **Built the exact input the code expects.** `scripts/make_multignn_input.py` replicates IBM's `format_kaggle_files.py` (node ids by first appearance, time in seconds since first midnight, stable sort by time) and produces `formatted_transactions.csv` (1.98 GB, 31,898,238 rows, 2,077,023 nodes).
3. **Proved the input matches.** `tests/test_multignn_adapter.py` and `baselines/verify_adapter.py` ran the official script on 300,000 real rows and compared every value in all 10 columns: **0 mismatches**.
4. **Same settings as the paper's repo** (`model_settings.json`): 2 GNN layers, hidden size 66, learning rate 0.0062, class weights [1.0, 6.275], dropout 0.0098 / 0.105, batch size 8,192, neighbour sampling 100 per hop for 2 hops, node feature a constant 1, edge features Timestamp, Amount Received, Received Currency, Payment Format.
5. **The paper's split:** whole days approximating 60/20/20. Train Sep 1-9 (19.49M transfers), validation Sep 10-13 (5.52M), test Sep 14-28 (6.89M, 11,016 laundering).
6. **The metric rule.** The official code only logs to wandb (which we disabled), so `src/fedshield/baselines/gin.py` recomputes it from the training log (unit-tested in `tests/test_gin_logs.py`). Rule: epoch 0 sets the value, then the test F1 of the last epoch whose validation F1 exceeds the best validation F1 seen from epoch 1 on. We also report the stricter "test F1 at the highest-validation epoch".
7. **GPU only.** `baselines/run_gin.py` refuses to start unless a CUDA operation really runs on the GPU. Training happens only on the lab PC (RTX 5090, Windows).

## 2.3 The speed problem and how we fixed it

The official loader samples neighbours on **one CPU core** while the GPU idles (about 6% use). The first pilot took **about 23.4 minutes per epoch**, so 100 epochs would be about 39 hours.

Fix: `baselines/fast_loader.py` and `baselines/fast_main.py` run the authors' `main.py` unmodified but give the neighbour sampler **parallel worker processes** (8 for training, 2 for evaluation). The algorithm and settings are unchanged; only wall-clock time drops. Result: about **16.3 minutes per epoch** (median 977.8 s). On Windows the worker class had to be moved to a module-level file so it can be pickled (that was our `Can't get local object` crash).

Other plumbing: checkpoints so a run can resume (`--save_model --unique_name`), `baselines/lab_run.ps1` stages (`unpack`, `smoke`, `speedtest`, `pilot`, `full`, `status`, `aggregate`, `stop`, `pack`), `baselines/run_seeds.py` (multi-seed launcher), `baselines/aggregate_gin.py` (mean ± std vs 42.20).

## 2.4 Results so far

One seed (seed 1), **25 epochs** (not the paper's 100), on the lab PC. Raw data: `results/runs/gin_repro/seed_1/{metrics.json, train.log, ...}`.

| Measure | Value |
|---|---|
| Epochs completed | 25 of 100 |
| Official-rule epoch | 20th epoch (index 19 in `metrics.json`) |
| Validation F1 at that epoch | 0.4004 |
| **Test F1 at that epoch** | **0.3694 (36.9%)** |
| Best validation F1 / epoch | 0.4004 / epoch 19 (same epoch, so both rules agree) |
| Paper target | 42.20 ± 0.44 |
| Median time per epoch | 977.8 s (about 16.3 min) |
| Total time for 25 epochs | about 6.8 h (epoch 0 finished 2026-11-10 18:41, epoch 24 finished 2026-11-11 01:13) |

Per-epoch curve (train / validation / test F1):

| Epoch | Train | Val | Test | | Epoch | Train | Val | Test |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.000 | 0.000 | 0.000 | | 13 | 0.338 | 0.380 | 0.361 |
| 1 | 0.171 | 0.224 | 0.203 | | 15 | 0.336 | 0.362 | 0.334 |
| 2 | 0.251 | 0.277 | 0.301 | | 17 | 0.347 | 0.377 | 0.358 |
| 4 | 0.289 | 0.332 | 0.348 | | 19 | 0.355 | **0.400** | **0.369** |
| 6 | 0.305 | 0.344 | 0.341 | | 21 | 0.356 | 0.376 | 0.358 |
| 8 | 0.314 | 0.364 | 0.354 | | 23 | 0.355 | 0.382 | 0.378 |
| 10 | 0.330 | 0.362 | 0.315 | | 24 | 0.363 | 0.383 | 0.334 |

(The chart is `docs/wb2/figures/fig_gin_curve.png`.)

**How to read this honestly:**
- It is **5.3 points below** the paper's mean, from one seed and one quarter of the epochs. Training F1 was still rising slowly (0.355 to 0.363 over the last epochs) when we stopped, so the run was not converged.
- Test F1 is noisy from epoch to epoch (0.31 to 0.38 after epoch 10), so one seed cannot settle the gap. This is why the plan is 5 seeds.
- **Do not say "we reproduced 42.20".** Say: "25-epoch, 1-seed checkpoint at 36.9%; the full 100-epoch, 5-seed run is in progress."
- If the 100-epoch mean stays low, `docs/gin_repro.md` lists the next steps in order and never tunes on test: check inputs, then tune per-dataset on **validation** (the paper tunes class weight and other settings by random search), then report the gap openly.
- The GIN uses absolute `Timestamp` as an edge feature, so it inherits the late-period artifact (37% of test positives are in the tail). FedShield's own models will not use absolute time.

## 2.5 The reference models (cheap, no deep learning)

In the workbook we also list the shape-only gradient-boosting reference models (cross-region spread alone: test AUPRC 0.219; all shape descriptors: 0.636). They run on the **FedShield case benchmark**, not on the paper's temporal split, so their numbers are **not comparable** to the GIN F1. They are the "must beat" floor for the Federated Transformer (R12).

## 2.6 Where everything is (baseline)

| What | Location |
|---|---|
| Plan, settings, how-to, caveats | `docs/gin_repro.md` |
| Official IBM code (unmodified) + provenance | `baselines/multi_gnn/` (`PROVENANCE.md`) |
| Build official input from frozen data | `scripts/make_multignn_input.py` |
| Verify input against the official script | `baselines/verify_adapter.py`, `tests/test_multignn_adapter.py` |
| Run one or more seeds (GPU check, logging) | `baselines/run_gin.py`, `baselines/run_seeds.py` |
| Parallel sampling speed-up | `baselines/fast_loader.py`, `baselines/fast_main.py` |
| Lab PC setup / run (Windows, PowerShell) | `baselines/lab_setup.ps1`, `baselines/lab_run.ps1` (Linux/Mac: `lab_setup.sh`, `lab_run.sh`) |
| Small-sample tests | `baselines/make_sample.py`, `baselines/smoke_test.py`, `baselines/unpack_input.py` |
| Parse the log, official metric rule | `src/fedshield/baselines/gin.py`, `tests/test_gin_logs.py` |
| Aggregate seeds vs the paper | `baselines/aggregate_gin.py` -> `results/tables/gin_repro.md` |
| Results | `results/runs/gin_repro/seed_1/` (`metrics.json`, `train.log`, `data_config.json`, `model_settings.json`) |

---

# PART 3: Next steps for 298A

Order of priority (the project plan is `main.md`, Phase 2 and Phase 3A):

## 3.1 Finish the GIN reproduction: 100 epochs x 5 seeds
- A 100-epoch run (`gin_100ep`) was set up on the lab PC with `lab_run.ps1 -Stage full -Seeds 1 -Parallel 1 -Epochs 100 -SamplerWorkers 8 -EvalWorkers 2 -RunName gin_100ep`. Its results still have to be collected and backed up with `-Stage pack -RunName gin_100ep`. **Check its progress before presenting; do not quote it until it has finished.**
- Then seeds 1 to 5 and `-Stage aggregate` for mean ± std versus 42.20 ± 0.44. At about 16 min per epoch, one 100-epoch seed is about 27 h, so five seeds are about 136 GPU-hours, about 5.7 days sequentially. We cannot run them in parallel on this PC (RAM and GPU memory), so the plan needs lab time, fewer epochs for all seeds (documented as a deviation), or a faster setup. Decide this with the team.
- If the mean misses 41.76 to 42.64, follow the "if the number is off" procedure in `docs/gin_repro.md`.
- Lab rules to remember: no extra installs, files only in our own user folder, delete the folder at the end, no external storage. Back up results to GitHub, not a drive.

## 3.2 Common evaluation harness
Six metrics under one protocol (D7, proposed): case-level AUPRC, minority-class F1, precision at a review budget (top 1% of ranked cases, D4 proposed), recall, calibration (ECE), latency. Five seeds with 95% CIs. The shape-only baselines are always included (R12).

## 3.3 Federated Temporal Transformer (Phase 3A, the first federated model)
- A compact Transformer encoder (2 to 4 layers) with temporal encoding over a case's transfers, pooled to a case score, with class-imbalance handling (weighted or focal loss, balanced sampling).
- Three clients (US-domestic, Europe, Rest of World). Training with **FedAvg**, then **FedProx** and a non-IID stress test. Only model updates are shared, never raw records.
- Always report the three reference settings: **local-only**, **federated**, **centralized** (upper bound). The federated-versus-centralized gap is a headline result.
- No absolute-time features (R4), and a run without `payment_format` (R6).
- Gate G5: evaluated under the frozen protocol with all three settings. Results table `results/tables/part1.md`.
- Code goes in `src/fedshield/models/` and `src/fedshield/federated/` (both are empty placeholders today).

## 3.4 Basic initial dashboard
A light Streamlit page (`app/` is empty today) showing ranked cases for an analyst under the review budget, with the evidence behind each score. Triage only; no filing or disposition is automated. The full FastAPI + Streamlit dashboard, Kafka event streams and human approve/reject are 298B.

## 3.5 Housekeeping still open
- Tell the instructor/ISA that we switched to HI-Medium only (D0).
- Teammates confirm the section 3.x wording in `docs/wb2/Workbook2_Team5_v6.docx`.
- Add the two teammates as collaborators on the private GitHub repo (usernames needed).
- Optional: a DAG task that builds a new frozen version from new raw data.
- Part 2 (298B): TGN/TGAT, HGT, self-supervised autoencoder, ablations, privacy-utility trade-off, Kafka streams, full dashboard.

---

# Suggested slide outline (about 10 slides)

1. **Problem and approach:** federated AML triage, review budget, cases (Part 0)
2. **Dataset:** the 3 raw files and key numbers (1.1)
3. **Cleaning and merging:** problems found and the frozen `hi-medium-v1` (1.2, 1.3)
4. **EDA findings:** scheme types, time artifact, shortcuts, graph structure (1.4)
5. **Design decisions:** pseudo-branches, cases, leak-proof splits (1.5)
6. **Airflow:** DAG picture plus a run screenshot plus the warehouse (1.7)
7. **Baseline method:** official GIN, exact input, speed-up (2.1 to 2.3)
8. **Baseline results:** the 25-epoch table and curve, with the honest framing (2.4)
9. **Limits:** shape baseline, tail artifact, simulated branches (1.6)
10. **Next steps:** 100 epochs x 5 seeds, Federated Transformer, dashboard (Part 3)

Figures for the slides are already in `docs/wb2/figures/` (pipeline, architecture, data flow, EDA DAG, EDA charts, GIN curve, Airflow screenshots).

# Glossary
- **AML:** anti-money laundering. **Structuring:** splitting money into small transfers to dodge reporting limits.
- **Case:** one suspicious group of transfers an analyst would review.
- **Client / pseudo-branch:** a region group of banks acting as one federated participant.
- **Federated learning:** clients train locally and share only model updates.
- **FedAvg / FedProx:** the standard federated averaging method and a variant that copes with unequal client data.
- **AUPRC:** area under the precision-recall curve (right metric for rare positives). **F1:** balance of precision and recall.
- **Frozen dataset:** a checksummed, never-edited version that every model reads.
- **DAG:** Airflow's name for a pipeline of dependent tasks.
