# FedShield decision log

Format: `ID | status | date | decision | alternatives | reason | impact`.
Status: Proposed -> Final. A change to any Final decision on data, splits or metrics
requires logging it here and re-running everything downstream.

| ID | Status | Date | Decision (recommended default) | Resolve in |
|---|---|---|---|---|
| D0 | **Final** | 2026-10-21 | **Dataset: IBM AMLworld AML-HI-Small only** (`HI-Small_Trans.csv`, `HI-Small_accounts.csv`, `HI-Small_Patterns.txt`) for all training, tuning and the main model comparison. AMLSim is dropped. Other AMLworld variants (LI-Small, HI-Medium, LI-Medium) are never pooled with it and never used for tuning; they may be used only as pre-declared evaluation-only generalization runs in Part 2. Raw files are immutable (SHA-256 manifest). One canonical cleaned dataset (`hi-small-v1`) is frozen at gate G2; models build disposable views from it and never modify it. A change to the canonical data is allowed only to fix a discovered error and creates `v2` with all results re-run. | EDA (Steps 1.1-1.7) |
| D1 | **Final** | 2026-10-21 | Branch = pseudo-branch client. **EDA evidence (docs/eda_findings.md s.8) favours region groups from bank names** (US/domestic, Europe, RestOfWorld; N=3): laundering is 3.4x more likely to cross clients than normal traffic (43.9% vs 12.9%), clients have equal laundering rates (~0.10%). Random size-balanced grouping gives only 1.1x enrichment and 57% of normal traffic crossing, so 'cross-branch' would be meaningless. Transaction belongs to its sender's client; receiver in another client = cross-branch edge. Simulated, not observed. Confirmed by user 2026-10-21. | Done |
| D2 | **Final** | 2026-10-21 | Case = one scenario from the Patterns file (positive); negative = sampled benign neighbourhood of matched size. Case score = aggregate of transaction scores. **Label gap measured:** 3,209 of 5,177 laundering rows are in scenarios (all ACH); the other 1,968 (all Cheque/Credit Card/Cash plus 1,330 ACH/Bitcoin) are isolated, pattern-less rows. Confirmed by user 2026-10-21: cases from the 3,209 only; the 1,968 stay as transaction-level labels and are reported separately. | Done |
| D3 | Proposed | 2026-10-20 | "Structuring-like" = FAN-OUT, FAN-IN, SCATTER-GATHER, GATHER-SCATTER. AMLworld has 0 structuring-named scenarios; this is an operational proxy and is reported as such. | Step 1.9 |
| D4 | Proposed | 2026-10-20 | Analyst review budget = top-1% of ranked cases (0.5% and 2% as sensitivity). | Step 2.7 |
| D5 | Proposed | 2026-10-20 | Scenario-held-out split: split the **210 account-connected scenario groups** (not the 370 scenarios; 100 accounts are shared) into train/val/test, with an automated leakage check. Handle the Sep-11+ tail (59% laundering, 12.7% of positives) explicitly; no absolute-time features. | Step 1.10 |
| D6 | Proposed | 2026-10-20 | Reproduction split = Egressy et al. 60/20/20 temporal split; target GIN minority-class F1 28.70 +/- 1.13 (reproduction checkpoint only). | Step 1.10 / 2.3 |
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
