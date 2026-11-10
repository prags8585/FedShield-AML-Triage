# FedShield decision log

Format: `ID | status | date | decision | alternatives | reason | impact`.
Status: Proposed -> Final. A change to any Final decision on data, splits or metrics
requires logging it here and re-running everything downstream.

| ID | Status | Date | Decision (recommended default) | Resolve in |
|---|---|---|---|---|
| D0 | **Final (revised 2026-11-05)** | 2026-11-05 | **Dataset: IBM AMLworld AML-HI-Medium only** (`HI-Medium_Trans.csv`, `HI-Medium_accounts.csv`, `HI-Medium_Patterns.txt`) for all training, tuning and the main model comparison. Supersedes the 2026-10-21 decision for HI-Small, which stays in the repo only as a small pilot/dev dataset (`hi-small-v1`, never used for reported results). AMLSim is dropped. No other AMLworld variant is pooled with it or used for tuning. Raw files are immutable (SHA-256 manifest). One canonical cleaned dataset (`hi-medium-v1`) is frozen at gate G2; models build disposable views from it and never modify it. A change to the canonical data is allowed only to fix a discovered error and creates `v2` with all results re-run. | Done |
| D1 | **Final** | 2026-10-21 | Branch = pseudo-branch client. **EDA evidence (docs/eda_findings_hi-small.md s.8) favours region groups from bank names** (US/domestic, Europe, RestOfWorld; N=3): laundering is 3.4x more likely to cross clients than normal traffic (43.9% vs 12.9%), clients have equal laundering rates (~0.10%). Random size-balanced grouping gives only 1.1x enrichment and 57% of normal traffic crossing, so 'cross-branch' would be meaningless. Transaction belongs to its sender's client; receiver in another client = cross-branch edge. Simulated, not observed. Confirmed by user 2026-10-21. | Done |
| D2 | **Final** | 2026-10-21 | Case = one scenario from the Patterns file (positive); negative = sampled benign neighbourhood of matched size. Case score = aggregate of transaction scores. **Label gap measured:** 3,209 of 5,177 laundering rows are in scenarios (all ACH); the other 1,968 (all Cheque/Credit Card/Cash plus 1,330 ACH/Bitcoin) are isolated, pattern-less rows. Confirmed by user 2026-10-21: cases from the 3,209 only; the 1,968 stay as transaction-level labels and are reported separately. | Done |
| D3 | **Final** | 2026-10-20 | "Structuring-like" = FAN-OUT, FAN-IN, SCATTER-GATHER, GATHER-SCATTER. AMLworld has 0 structuring-named scenarios; this is an operational proxy and is reported as such. | Step 1.9 |
| D4 | Proposed | 2026-10-20 | Analyst review budget = top-1% of ranked cases (0.5% and 2% as sensitivity). | Step 2.7 |
| D5 | **Final (revised 2026-11-05)** | 2026-11-05 | Scenario-held-out split: the account-connected scenario groups are assigned **randomly with a fixed seed** to train/val/test (60/20/20 of scenarios), the largest group pinned to train; negatives are time-matched to their positives and split-exclusive. A time-forward group split was built first and rejected: the late-period cutoff left 60% of test positives truncated vs 13% in val. Temporal generalisation is covered by the separate Egressy-style split. Automated leakage checks gate the build. | Done |
| D6 | **Final (revised 2026-11-05)** | 2026-11-05 | Reproduction split = Egressy et al. 60/20/20 temporal split on **AML Medium HI**; target GIN minority-class F1 **42.20 +/- 0.44** (Egressy et al. 2024, Table 2, GIN row, AML Medium HI column; read from the paper PDF 2026-11-05). Reproduction checkpoint only, not a success threshold for the FedShield task. Stronger published rows for later comparison on the same column: Multi-PNA+EU 66.48 +/- 1.63, XGBoost+GFs 65.70 +/- 0.26, Multi-GIN 56.23 +/- 1.51. The earlier HI-Small target (28.70 +/- 1.13) is retired. | Step 2.3 |
| D7 | Proposed | 2026-10-20 | Six metrics: case-level AUPRC, minority-class F1, precision@budget, recall, calibration (ECE), latency (p50/p95). Five seeds, mean +/- 95% CI. | Step 2.7 |

## Open questions carried from the EDA notebook
- **Label gap:** 5,177 laundering-labelled transactions vs 3,209 pattern lines. ~1,968 laundering transactions are not in any scenario. (Step 1.6)
- **Payment-format leakage risk:** ACH has 0.75% laundering rate; Wire and Reinvestment 0%. Plan an ablation without it.

## D0 rationale (2026-10-21)
- Matches the dataset of the published GIN baseline (Egressy et al. 2024), so the reproduction is valid.
- Fits on a laptop with chunked/DuckDB processing; Medium/Large variants need unconfirmed GPU/memory.
- Variants are disjoint simulated worlds (measured: <=19 shared account ids of 518,581), so pooling gives disconnected graphs, different illicit rates (HI 0.10% vs LI 0.05%), and breaks baseline comparability.
- AMLSim: account-level labels, simulation-step time axis, no documented bank field; no common representation with AMLworld.
- Known limitation accepted: 370 scenarios gives wide case-level confidence intervals (about +/-11 points recall on ~74 test positives). Mitigation: large negative pool, transaction-level metrics reported alongside, 5 seeds + CIs, HI-Medium as optional evaluation-only check.

## Rules fixed by the EDA (2026-10-21)
| ID | Rule |
|---|---|
| R1 | Banks are identified by `from_bank_id` / `to_bank_id` (leading zeros stripped). Raw padded codes are never used for joins, clients or graphs. |
| R2 | Accounts are keyed on `(bank_id, account_number)`; 8 account numbers exist under two banks. |
| R3 | Event order inside a minute is undefined (up to 11,193 ties); tie-break by `txn_id`. |
| R4 | No absolute-time model features (Sep 11-18 tail is 59% laundering). Report metrics on the full test set and on the dense period (before Sep 11). |
| R5 | Amounts are normalized per currency (15 currencies, scales from 1e-6 to 1e12). |
| R6 | Every model is also run without `payment_format` (largest single-feature shortcut, 6.3x lift). |
| R7 | The GIN reproduction inherits the tail artifact (36% of test positives); document it next to the 28.70 target. |

## Case-benchmark construction, frozen in hi-small-v1 (2026-10-21)
| ID | Rule |
|---|---|
| R8 | **Dense-period case benchmark.** Cases contain only transactions before 2022-09-11 (the tail is 59% laundering). 102 scenarios are truncated to their dense part, 7 lie entirely in the tail and have no case: 363 positive cases. Tail transactions stay in `transactions_v1` (flag `period='tail'`) for transaction-level work. |
| R9 | **Splits.** The 210 account-connected scenario groups are assigned time-forward by group start, filling train/val/test to 60/20/20 of scenarios. Result: 217 / 72 / 74 positive cases. Non-scenario transactions are split by timestamp at the val/test boundaries (2022-09-04 12:14, 2022-09-07 03:19). The Egressy 60/20/20 temporal split (`split_egressy`) is stored separately for the GIN reproduction. |
| R10 | **Negatives.** 100 matched negative cases per positive case within each split (36,300 total). ACH-only (every scenario transaction is ACH), dense period, no laundering or scenario transaction, inside the split's time range. Matched to a random same-split positive on transaction count, distinct accounts, distinct banks and duration. **Not matched on number of clients / cross-client share**, because cross-region spread is the signal the project studies. |
| R11 | **Tokens.** Accounts are tokenized as SHA-256(salt, bank_id, account) truncated to 20 hex chars; the salt is in `secrets/` (not in Git) and identified in the manifest by a fingerprint. Models must use `sender_tok` / `receiver_tok`, never raw account ids. |
| R12 | **Mandatory baselines.** Because case shape alone separates cases (see audits below), every model comparison must include the shape baselines: cross-branch spread alone (test AUPRC 0.199, 20x base rate) and all shape descriptors (0.242, 24x). A model only shows behavioural value if it beats these. |
| R13 | **Reproducibility.** The build is deterministic given `configs/data_v1.yaml` and seed 42; token values differ across machines unless the salt is shared. Outputs are verified by the SHA-256 values in `manifests/hi-small-v1_manifest.json`. |

## D0 revision (2026-11-05): HI-Small -> HI-Medium
**Why.** The user's requirement is one real dataset with enough fraud for a two-semester project. HI-Small gave 370 scenarios and a 74-positive-case test set (about +/-11 points on recall). HI-Medium has 35,230 laundering transactions and 2,756 scenarios (about 7x), same schema and generator, so every model reads it the same way. RTX 4090 (24 GB) access is available.
**Measured on HI-Medium (2026-11-05):** 31,898,238 transactions, 0.110% laundering, 2,087,786 accounts, 122,333 banks, same 8 scenario types (322-369 each), same late-period artifact (Sep 17+: 6,987 txns, 58.5% laundering), same label-gap structure (22,743 laundering rows in scenarios, 12,487 isolated), same shortcut profile (payment_format 6.5x lift, the largest), same region-group effect (laundering 3.6x more likely to cross region groups than normal traffic).
**Baseline.** Egressy et al. Table 2 reports AML Medium HI: GIN 42.20 +/- 0.44. The paper's Table 4 lists HI-Medium at 0.11% illicit, matching the file (0.110%). (The HI-Small file shows 0.102% against the paper's 0.07%, so it is probably a newer release than the paper used.)
**Consequences.** (1) The approved abstract names AML Small HI and 28.70%; instructor and ISA must be told and the abstract updated. (2) Compute is about 6x higher; graph models need neighbour sampling. (3) Pipeline is now dataset-agnostic (`configs/data_<dataset>-v1.yaml`, `--dataset`/`--config` flags).

## New HI-Medium findings that affect rules
| ID | Finding / rule |
|---|---|
| R14 | **Heavy account reuse across scenarios.** 1,041 accounts appear in more than one scenario (one in 57). Scenarios form 1,129 account-connected groups, but one group holds **449 scenarios (16%)** and survives removal of the busiest accounts. Under D5 (no account shared across splits) that whole group sits in a single split. HI-Small had 100 shared accounts and a largest group of 32. |
| R15 | **Hub accounts.** The largest account has 1,076,979 outgoing transfers (HI-Small: 168,672). Graph models must cap or sample neighbours. |
| R16 | **Tail period for HI-Medium starts 2022-09-17 00:00** (Sep 16 has 3.0M transactions, Sep 17 has 2,020). 738 of 2,756 scenarios touch it. R4/R8 apply with this date. |

## Case-benchmark construction, frozen in hi-medium-v1 (2026-11-05)
These restate R8-R13 for the project dataset. Differences from the hi-small-v1 pilot are noted.
| ID | Rule |
|---|---|
| R8' | **Dense-period case benchmark.** Cases contain only transactions before 2022-09-17 (tail: 6,987 txns, 58.5% laundering). 703 scenarios are truncated to their dense part, 35 lie entirely in the tail: 2,721 positive cases. Tail transactions stay in `transactions_v1` (`period='tail'`) for transaction-level work. |
| R9' | **Splits.** Groups assigned randomly (seed 42), largest group pinned to train: 1,636 / 546 / 539 positive cases. Non-scenario transactions inherit the split of their sender account's group when it has one, otherwise `sender_aid % 10` (0-5 train, 6-7 val, 8-9 test). `split_egressy` stores the Egressy 60/20/20 temporal split for the GIN reproduction. (HI-Small pilot used a time-forward split.) |
| R10' | **Negatives.** 100 matched negatives per positive within each split (272,100). ACH-only, dense period, no laundering or scenario transaction, no transaction shared with another split. Seed transaction within +/-12 h of the template scenario's start. Matched to a same-split positive on transaction count, distinct accounts, distinct banks and duration; **not** matched on number of clients, since cross-region spread is the studied signal. |
| R11' | **Tokens and indexes.** Accounts: SHA-256(salt, bank_id, account) truncated to 20 hex chars, salt in `secrets/` (not in Git, fingerprint `b617346e3bd16ebe`). `sender_aid` / `receiver_aid` and `from_bank_idx` / `to_bank_idx` are deterministic integer indexes (sorted by bank id, account) for graph models. Models use tokens or indexes, never raw account ids. |
| R12' | **Mandatory baselines.** Cross-region spread alone: test AUPRC 0.219 (22x base rate). All shape descriptors: 0.636 (64x). A model shows behavioural value only by beating the stronger one. |
| R13' | **Reproducibility.** The build is deterministic given the config and seed 42: negative sampling is seeded per task, row orders are fixed, and float sums use an ordered aggregate (an unordered `sum` changed in the last digit with the thread count, found by comparing two independent builds). Verified: two independent builds gave byte-identical `transactions_v1`, `accounts_v1`, `scenarios_v1`, `case_transactions` and `bank_clients`; after the ordered-sum fix the stored `cases.total_amount` equals a single-threaded recomputation exactly. Token values differ on another machine unless the salt is shared. Outputs are verified by the SHA-256 values in `manifests/hi-medium-v1_manifest.json`. |

## Findings from reading the official Multi-GNN code (2026-11-09), relevant to D6
| ID | Finding |
|---|---|
| R17 | **The paper's split is day-based.** IBM/Multi-GNN (`data_loading.py`, commit 252b025) picks whole-day boundaries that best approximate 60/20/20. On HI-Medium: train Sep 1-9 (19.49M txns, 15,713 laundering), val Sep 10-13 (5.52M, 8,501), test Sep 14-28 (6.89M, 11,016; 4,084 of them in the Sep 17+ tail). The `split_egressy` column in `transactions_v1` is an exact row-count split and is NOT the paper's split; the reproduction computes the official split from timestamps. |
| R18 | **The paper's GIN baseline uses absolute `Timestamp` as an edge feature** (features: Timestamp, Amount Received, Received Currency, Payment Format; node feature a constant 1; node ids not used). It therefore inherits the tail artifact (R4/R7). R4 applies to FedShield models, not to the reproduction, which must follow the paper. |
| R19 | **Reproduction recipe.** `python main.py --data <dataset> --model gin` with no adaptations (no `--emlps`, `--reverse_mp`, `--ports`, `--ego`); 2 GNN layers, hidden 66, lr 0.0062, class weights [1.0, 6.275], dropout 0.0098 / 0.105 (`model_settings.json`, a single set, probably tuned on HI-Small); batch size 8192, 100 epochs, neighbour sampling 100 x 2; reported metric = test minority-class F1 at the epoch of best validation F1; 5 seeds. The paper tunes hyperparameters per dataset by random search on validation (10-50 samples), so HI-Medium may need its own minority-class weight. |
| R20 | **Official data format.** `format_kaggle_files.py` maps each (raw From Bank + Account) string to an integer node id in order of first appearance, converts Timestamp to seconds since the first midnight (+10), and sorts by timestamp. Our adapter must replicate this exactly and be verified against the official script on a dataset small enough to run both. |
