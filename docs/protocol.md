# Evaluation protocol for the FedShield case benchmark (step 2.7)

**Status: PROPOSED** (2026-11-25). It becomes frozen when the team signs off; D4 and D7 in `decisions.md` are still "Proposed".

| Item | Rule |
|---|---|
| Unit | A **case** (D2): a laundering scheme (positive) or a matched benign ACH neighbourhood (negative). The case's transaction list is **given**; finding cases inside the transaction stream is not evaluated here. |
| Split | D5 scheme-held-out split: train 1,636 / val 546 / test 539 positives, 100 negatives per positive. |
| Branch view | A branch sees only the transactions **its own banks sent** (D1). Time gaps, account numbering and counts are recomputed from those rows alone. A branch knows the case id and that the case is a training positive or negative (**assumption**: labels of a case are shared with the branches that take part in it). |
| Case score from branch scores | Every branch scores its part. The case score is the max, mean, length-weighted mean or noisy-OR of the branch scores; the rule is chosen on validation. Only scores are combined. |
| Metrics | AUPRC (primary), minority-class F1 and recall at the validation-chosen threshold, precision and recall in the top 1 % (0.5 % and 2 % as sensitivity), expected calibration error (15 equal-count bins; raw and after Platt scaling fitted on validation), false-positive rate, recall by scheme type and for structuring-like schemes (D3), latency per case (p50 / p95). |
| Seeds | 0, 1, 2, 3, 4; mean ± 95 % t-interval. |
| Allowed to use validation | stopping round, threshold, calibration map, combining rule, hyperparameters. |
| Never | choosing anything by looking at test; absolute time as a feature (R4); payment format is off by default because negatives are all ACH by construction (R6, R10). |
| Reference models (R12) | gradient boosting on (a) cross-branch spread, (b) case shape, (c) per-case summaries of the same transaction features. (c) was added on 2026-11-25 because it is far stronger than (a) and (b). |

## Known limits (state them with every result)
1. **Cases are given.** Positive cases are the true transaction sets of the simulator's schemes. A real system must first propose candidate cases; this benchmark does not measure that step.
2. **Negatives are matched on shape, not on amounts.** Counts, accounts, banks and duration are matched (R10); amounts are not, and amounts alone separate cases strongly (validation AUPRC about 0.6). Part of every score comes from this.
3. Test cases have only 539 positives: differences smaller than the interval are ties.
4. Federation is simulated in one process. Only weights and scalar numbers reach the server (checked at run time); there is no formal privacy guarantee. Combining branch scores at test time shares per-case scores.
5. Branches are simulated from bank-name countries in synthetic data.
