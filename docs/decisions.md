# FedShield decision log

Format: `ID | status | date | decision | alternatives | reason | impact`.
Status: Proposed -> Final. A change to any Final decision on data, splits or metrics
requires logging it here and re-running everything downstream.

| ID | Status | Date | Decision (recommended default) | Resolve in |
|---|---|---|---|---|
| D1 | Proposed | 2026-10-20 | Branch = pseudo-branch client: group `from_bank` ids into N=3 size-balanced clients; transaction belongs to its sender's client; receiver in another client = cross-branch edge. Branches are simulated, not observed. | Step 1.7 |
| D2 | Proposed | 2026-10-20 | Case = one scenario from the Patterns file (positive); negative = sampled benign neighbourhood of matched size. Case score = aggregate of transaction scores. | Step 1.9 |
| D3 | Proposed | 2026-10-20 | "Structuring-like" = FAN-OUT, FAN-IN, SCATTER-GATHER, GATHER-SCATTER. AMLworld has 0 structuring-named scenarios; this is an operational proxy and is reported as such. | Step 1.9 |
| D4 | Proposed | 2026-10-20 | Analyst review budget = top-1% of ranked cases (0.5% and 2% as sensitivity). | Step 2.7 |
| D5 | Proposed | 2026-10-20 | Scenario-held-out split: whole scenarios go to exactly one of train/val/test, time-aware, with automated leakage check. | Step 1.10 |
| D6 | Proposed | 2026-10-20 | Reproduction split = Egressy et al. 60/20/20 temporal split; target GIN minority-class F1 28.70 +/- 1.13 (reproduction checkpoint only). | Step 1.10 / 2.3 |
| D7 | Proposed | 2026-10-20 | Six metrics: case-level AUPRC, minority-class F1, precision@budget, recall, calibration (ECE), latency (p50/p95). Five seeds, mean +/- 95% CI. | Step 2.7 |

## Open questions carried from the EDA notebook
- **Label gap:** 5,177 laundering-labelled transactions vs 3,209 pattern lines. ~1,968 laundering transactions are not in any scenario. (Step 1.6)
- **Payment-format leakage risk:** ACH has 0.75% laundering rate; Wire and Reinvestment 0%. Plan an ablation without it.
