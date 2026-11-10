# FedShield decision log

Format: one row per decision. Status: Proposed -> Final. A change to any Final decision on data, splits or metrics
must be logged here and everything downstream re-run.

## Decisions
| ID | Status | Date | Decision | Resolve in |
|---|---|---|---|---|
| D0 | **Final** | 2026-11-05 | **Dataset: IBM AMLworld AML-HI-Medium only** (`HI-Medium_Trans.csv`, `HI-Medium_accounts.csv`, `HI-Medium_Patterns.txt`) for all training, tuning and the main model comparison. AMLSim and the other AMLworld variants are not used and are never pooled with it. Raw files are immutable (SHA-256 manifest). One canonical cleaned dataset, `hi-medium-v1`, is frozen at gate G2; models build disposable views from it and never modify it. A change to the canonical data is allowed only to fix a discovered error and creates `v2` with all results re-run. | Done |
| D1 | **Final** | 2026-10-21 | Branch = pseudo-branch client = **region group** derived from the country in each bank's name (US-domestic, Europe, RestOfWorld; N=3). Laundering is 3.6x more likely to cross branches than normal traffic (43.4% vs 12.1% of transactions); random size-balanced grouping gives only 1.1x with 61% of normal traffic crossing, which would make "cross-branch" meaningless. A transaction belongs to its sender's client; a receiver in another client = cross-branch edge. Simulated from bank names in a synthetic dataset, not observed. | Done |
| D2 | **Final** | 2026-10-21 | Case = one laundering scheme from the Patterns file (positive); negative = sampled benign neighbourhood matched in size (R10). Case score = aggregate of transaction scores. Of 35,230 laundering rows, 22,743 belong to a scheme (all ACH except 3 Bitcoin) and form the cases; the other 12,487 (all Cheque / Credit Card / Cash plus 8,247 ACH / Bitcoin) are isolated, pattern-less rows that stay as transaction-level labels and are reported separately. What those rows represent is not established. | Done |
| D3 | **Final** | 2026-10-20 | "Structuring-like" = FAN-OUT, FAN-IN, SCATTER-GATHER, GATHER-SCATTER. AMLworld has no structuring-named scheme and no bunching under the $10,000 limit, so this is an operational proxy and is reported as such. | Done |
| D4 | Proposed | 2026-10-20 | Analyst review budget = top-1% of ranked cases (0.5% and 2% as sensitivity). | Step 2.7 |
| D5 | **Final** | 2026-11-05 | Scheme-held-out split: the account-connected groups of schemes are assigned **randomly with a fixed seed** to train/val/test (60/20/20 of schemes), the largest group pinned to train; negatives are time-matched to their positives and split-exclusive. A time-forward group split was built first and rejected: the late-period cutoff left 60% of test positives truncated vs 13% in validation. Temporal generalisation is covered by the paper-style temporal split used for the baseline reproduction. Automated leakage checks gate the build. | Done |
| D6 | **Final** | 2026-11-05 | Baseline to reproduce: GIN on **AML Medium HI**, minority-class F1 **42.20 +/- 0.44** (Egressy et al. 2024, Table 2, GIN row, AML Medium HI column), using the paper's temporal split. Reproduction checkpoint only, not a success threshold for the FedShield task. Stronger published rows on the same column for later comparison: Multi-PNA+EU 66.48 +/- 1.63, XGBoost+GFs 65.70 +/- 0.26, Multi-GIN 56.23 +/- 1.51. The paper lists this dataset at 0.11% illicit, matching our file (0.110%). | Step 2.3 |
| D7 | Proposed | 2026-10-20 | Six metrics: case-level AUPRC, minority-class F1, precision@budget, recall, calibration (ECE), latency (p50/p95). Five seeds, mean +/- 95% CI. | Step 2.7 |

## Why HI-Medium (D0)
- It has the most real laundering we can train on with the available compute (one RTX 4090, 24 GB): 31,898,238 transactions, 35,230 laundering rows, 2,756 schemes (322 to 369 of each of the 8 types), giving 1,636 / 546 / 539 positive cases for train / validation / test.
- The published GIN baseline reports on it, so the reproduction is valid.
- The AMLworld variants are disjoint simulated worlds, so pooling them gives disconnected graphs and different illicit rates and breaks baseline comparability. AMLSim has account-level labels, a simulation-step time axis and no documented bank field, so there is no common representation.
- Limitation accepted: 539 test positives still give about +/-4 points on a recall estimate. Mitigation: 5 seeds with confidence intervals, transaction-level metrics reported alongside, and results closer than the interval reported as ties.
- Consequence: compute is high; graph models need neighbour sampling (R15).

## Rules fixed by the EDA
| ID | Rule |
|---|---|
| R1 | Banks are identified by `from_bank_id` / `to_bank_id` (leading zeros stripped; 122,333 banks). Raw padded codes ('010' vs '0010') are never used for joins, clients or graphs. |
| R2 | Accounts are keyed on `(bank_id, account_number)`; 24 account numbers exist under two banks. |
| R3 | Event order inside a minute is undefined (up to 44,215 transfers in one minute); tie-break by `txn_id`. |
| R4 | **No absolute-time model features.** From 2022-09-17 only 6,987 transactions remain and 58.5% are laundering (738 schemes touch this period). Report metrics on the full test set and on the dense period (before 2022-09-17). |
| R5 | Amounts are normalised per currency (15 currencies, scales from 1e-6 to 1e12). |
| R6 | Every model is also run without `payment_format` (the largest single-column shortcut, 6.5x lift; amount binned within currency is second at 4.4x). |
| R7 | The baseline reproduction inherits the late-period artifact: 4,084 of the 11,016 positives in the paper-style test period (37%) are late-period. Document this next to the 42.20 target. |
| R8 | **Dense-period case benchmark.** Cases contain only transactions before 2022-09-17. 703 schemes are truncated to their dense part and 35 lie entirely in the late period: 2,721 positive cases. Late-period transactions stay in `transactions_v1` (`period='tail'`) for transaction-level work. |
| R9 | **Splits.** Groups assigned randomly (seed 42), largest group pinned to train: 1,636 / 546 / 539 positive cases. Non-scheme transactions inherit the split of their sender account's group when it has one, otherwise `sender_aid % 10` (0-5 train, 6-7 val, 8-9 test). |
| R10 | **Negatives.** 100 matched negatives per positive within each split (272,100). ACH-only (every scheme transaction is ACH), dense period, no laundering or scheme transaction, no transaction shared with another split. Seed transaction within +/-12 h of the template scheme's start. Matched to a same-split positive on transaction count, distinct accounts, distinct banks and duration; **not** matched on number of clients, since cross-region spread is the studied signal. |
| R11 | **Tokens and indexes.** Accounts: SHA-256(salt, bank_id, account) truncated to 20 hex chars; the salt is in `secrets/` (not in Git; fingerprint in the manifest). `sender_aid` / `receiver_aid` and `from_bank_idx` / `to_bank_idx` are deterministic integer indexes for graph models. Models use tokens or indexes, never raw account ids. |
| R12 | **Mandatory baselines.** Case shape alone separates cases, so every model comparison must include: cross-region spread alone (test AUPRC 0.219, 22x base rate) and all shape descriptors (0.636, 64x). A model shows behavioural value only by beating the stronger one. |
| R13 | **Reproducibility.** The build is deterministic given the config and seed 42: negative sampling is seeded per task, row orders are fixed, and float sums use an ordered aggregate (an unordered `sum` changed in the last digit with the thread count, found by comparing two independent builds). Verified: two independent builds gave byte-identical files, and the stored `cases.total_amount` equals a single-threaded recomputation exactly. Token values differ on another machine unless the salt is shared. Outputs are verified by the SHA-256 values in `manifests/hi-medium-v1_manifest.json`. |
| R14 | **Heavy account reuse across schemes.** 1,041 accounts appear in more than one scheme (one in 57). The schemes form 1,129 account-connected groups, but one group holds **449 schemes (16%)** and survives removal of the busiest accounts. Under D5 that whole group sits in a single split. |
| R15 | **Hub accounts.** The largest account has 1,076,979 outgoing transfers. Graph models must cap or sample neighbours. |

## Findings from the official Multi-GNN code (2026-11-09), relevant to D6
| ID | Finding |
|---|---|
| R16 | **The paper's split is day-based.** IBM/Multi-GNN (`data_loading.py`, commit 252b025) picks whole-day boundaries that best approximate 60/20/20. On this dataset: train Sep 1-9 (19.49M txns, 15,713 laundering), val Sep 10-13 (5.52M, 8,501), test Sep 14-28 (6.89M, 11,016). The `split_egressy` column in `transactions_v1` is an exact row-count split and is NOT the paper's split; the reproduction computes the official split from timestamps. |
| R17 | **The paper's GIN baseline uses absolute `Timestamp` as an edge feature** (features: Timestamp, Amount Received, Received Currency, Payment Format; node feature a constant 1; node ids not used). It therefore inherits the late-period artifact (R4, R7). R4 applies to FedShield models, not to the reproduction, which must follow the paper. |
| R18 | **Reproduction recipe.** `python main.py --data <dataset> --model gin` with no adaptations; 2 GNN layers, hidden 66, lr 0.0062, class weights [1.0, 6.275], dropout 0.0098 / 0.105 (`model_settings.json`, a single set that may not be tuned for this dataset); batch size 8192, 100 epochs, neighbour sampling 100 x 2; metric = test minority-class F1 at the epoch of best validation F1; 5 seeds. The paper tunes hyperparameters per dataset by random search on validation (10-50 samples), so this dataset may need its own minority-class weight. |
| R19 | **Official data format.** `format_kaggle_files.py` maps each (raw From Bank + Account) string to an integer node id in order of first appearance, converts Timestamp to seconds since the first midnight (+10), and sorts by timestamp. Our adapter must replicate this exactly and be verified against the official script. |

## EDA quality rules
| ID | Rule |
|---|---|
| R20 | **The EDA is verified independently and automated.** `scripts/verify_eda.py` recomputes the key numbers from the raw files with separate code and must pass in full (see `docs/eda_verification.md`); the Airflow DAG `fedshield_eda` re-runs the whole EDA and fails if any check fails. Any number quoted in `docs/eda_findings_hi-medium.md` must match the data. Account identity is always the (bank, account) pair. |
