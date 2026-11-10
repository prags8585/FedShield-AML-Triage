# EDA findings: AML-HI-Medium (project dataset, D0 revised 2026-11-05)

Reproduce: `python scripts/build_data.py --dataset HI-Medium && python scripts/run_eda.py --dataset HI-Medium`
(outputs in `results/eda/HI-Medium/`, numbers in `findings.json`). The same checks were first run on HI-Small
(`docs/eda_findings_hi-small.md`); this file records what held and what changed at 6x the size.

## 1. Integrity (passes)
| Check | Result |
|---|---|
| Transactions | 31,898,238 rows; 0 lost in cleaning; 0 bad timestamps / amounts / labels / nulls |
| Laundering | 35,230 (0.1104%); paper's Table 4 lists 0.11% |
| Span | 2022-09-01 00:00 to 2022-09-28 15:58 |
| Accounts | 2,087,786 rows (2,076,999 used), 668,138 entities, 122,333 banks; every (bank, account) pair resolves after the bank-id fix |
| Exact repeated rows | 20 (kept) |
| Same-account / same-bank transfers | 2,561,860 (8.0%) / 2,805,614 (8.8%) |
| Cross-currency transfers | 485,144; amounts equal whenever currencies match |
| Timestamp ties | 25,265 minutes have more than one txn, up to **44,215 in one minute**: use `txn_id` as tie-break |
| Payment formats | Cheque, Credit Card, ACH, Cash, Reinvestment, Wire, Bitcoin |

## 2. Same data-quality rules as HI-Small, still needed
- Bank codes are zero-padded inconsistently in the transactions file; use `from_bank_id` / `to_bank_id` (R1). 122,333 banks after normalising.
- **24** account numbers exist under two different banks (HI-Small: 8); key accounts on `(bank_id, account_number)` (R2).

## 3. Labels vs scenarios (same structure as HI-Small)
- 35,230 laundering rows: **22,743 belong to a scenario** (2,756 scenarios), **12,487 do not**. Every pattern line matches exactly one transaction; no non-laundering row is in a scenario; none is in two scenarios.
- Scenario rows are **100% ACH** (22,740 ACH + 3 Bitcoin).
- The 12,487 isolated rows: ACH 8,006, Cheque 2,220, Credit Card 1,354, Cash 666, Bitcoin 241. They form 7,833 connected groups (median size 1, one group of 1,544). Only 420 touch a scenario account.
- Scenario types: BIPARTITE 369, CYCLE 367, FAN-IN 355, FAN-OUT 345, STACK 336, RANDOM 331, SCATTER-GATHER 331, GATHER-SCATTER 322. Median size 6 transactions, 90th percentile 19, max 32. None is named structuring.

## 4. Shortcut / leakage checks (same profile as HI-Small)
Single-feature target encoding (first 60% by time, AUPRC on last 20%, base rate 0.00167):
payment_format 0.0109 (**6.5x**), amount bin 0.0048 (2.9x), to_bank 0.0032 (1.9x), from_bank 0.0023 (1.4x), hour 0.0023 (1.4x), currency 0.0020 (1.2x), cross-bank / self-transfer / cross-currency about 1.0x. No single feature is a strong shortcut; `payment_format` is the largest (R6 applies).
- **No threshold bunching:** USD 9k-10k holds 3.74% of laundering vs 0.91% of normal, and 10k-11k holds 3.32% vs 0.81%: enriched on both sides of $10,000. D3 stays an operational proxy.
- 22,193 entities own both laundering-involved and clean accounts.

## 5. TIME ARTIFACT (still present; tail starts 2022-09-17)
Normal traffic is 1.9M to 4.5M transactions a day until Sep 16, then collapses to 2,020 on Sep 17. **From Sep 17 there are only 6,987 transactions and 58.5% are laundering** (4,084 positives = 11.6% of all positives; **738 of 2,756 scenarios touch it**).
- In the paper's temporal split the test period is Sep 14 to Sep 28; **37% of its 11,016 test positives (4,084) are tail positives**. The GIN reproduction inherits this. (The paper's official code splits at whole-day boundaries chosen to approximate 60/20/20: train Sep 1-9, val Sep 10-13, test Sep 14-28. The `split_egressy` column stored in `transactions_v1` is an exact 60/20/20 by row count and is only an approximation of it; the reproduction computes the official split itself.)
- R4 / R8 apply with the Sep 17 date: no absolute-time features; the case benchmark uses only the dense period.

## 6. Graph structure
- 2,077,023 accounts, 31,898,238 edges, 4,476,959 unique directed pairs: **86% of edges are repeats** (up to 118 between one pair).
- 381,949 weak components; giant component 1,611,240 nodes (77.6%).
- Degrees: median 3 in/out; 99th pct out 147, in 80; **max out-degree 1,076,979** (hub account), max in-degree 6,842. 18.6% of accounts only send, 3.1% only receive.
- Laundering-involved accounts (41,857): mean out-degree 98.7 vs 13.6 for the rest; 99.4% also have normal transactions.
- Amounts span 15 currencies on very different scales (Bitcoin median 0.07, Yen 89,470, max 8.2e12 in Rubles): normalise per currency (R5).

## 7. Scenario independence (the split-critical finding)
- **1,041 accounts appear in more than one scenario** (one in 57). HI-Small had 100.
- Scenarios form **1,129 account-connected groups**, but the largest holds **449 scenarios (16%)** and still holds 385 after removing every account used by more than 3 scenarios. It is a genuinely dense web of reused accounts (start times span Sep 1 to Sep 17), not an artifact of a few hub accounts.
- Under D5 (no account shared across splits) that group sits wholly in one split. The assignment is time-forward by group start, so it lands in train.
- 935 groups are single scenarios.

## 8. Pseudo-branch options for D1 (confirmed on Medium)
| Option | Client sizes (txns) | Cross-client txns | Cross-client laundering | Enrichment | Scenarios single / multi-client |
|---|---|---|---|---|---|
| A. Random size-balanced, N=3 | 10.6M each | 60.5% | 65.2% | 1.1x | 255 / 2,501 |
| A. Random size-balanced, N=5 | 6.4M each | 72.9% | 79.4% | 1.1x | 89 / 2,667 |
| **B. Region groups from bank names (D1)** | 13.9M / 8.9M / 9.2M | **12.1%** | **43.4%** | **3.6x** | 1,037 / 1,719 |

Region groups hold on Medium (3.6x vs 3.4x on Small). Laundering rate per client: US-domestic 0.124%, Europe 0.128%, RestOfWorld 0.073%, so the clients differ in label rate here (more non-IID than HI-Small).

## 9. The frozen dataset: hi-medium-v1 (built by `scripts/build_v1.py --config configs/data_hi-medium-v1.yaml`)
Files (`data/processed/hi-medium-v1/`, not in Git; checksums in `manifests/hi-medium-v1_manifest.json`, total 1.55 GB):
`transactions_v1` (31,898,238 rows, 1.46 GB: cleaned + canonical bank ids + integer account/bank indexes + client ids + tokens + labels + splits + period),
`accounts_v1` (2,087,786), `bank_clients` (122,333 banks to 3 clients), `scenarios_v1` (2,756), `cases` (274,821), `case_transactions` (1,878,495).
Clients (D1): US-domestic 42,621 banks, Europe 36,740, RestOfWorld 42,972.

**Split design (D5, revised during the build).** A first build used a time-forward split of the scenario groups. It put the latest-starting scenarios in test, where the dataset's artificial late-period cutoff truncated them: 60% of test positives were partial scenarios against 13% in validation, so tuning on validation would not predict test. The final design assigns whole account-connected groups **randomly with a fixed seed** (the 449-scenario group is pinned to train) and draws each negative's seed transaction within 12 hours of its template scenario's start, so positives and negatives cover the same days. The truncated share is now 24.8% / 27.5% / 27.3% for train / val / test. Temporal generalisation is tested separately through the Egressy-style temporal split (`split_egressy`), not through the FedShield split.

**Cases (D2, R8-R10).** 2,721 positive cases (2,756 scenarios; 35 lie entirely in the tail and have no case; 703 are truncated to the dense period) and 272,100 matched negatives.
| Split | Positive cases | Negative cases | Groups | Transactions (all) | Laundering txns | Scenario txns | Isolated laundering |
|---|---|---|---|---|---|---|---|
| train | 1,636 | 163,600 | 524 | 18,123,266 | 19,858 | 13,962 | 5,896 |
| val | 546 | 54,600 | 316 | 6,947,640 | 8,038 | 4,652 | 3,386 |
| test | **539** | 53,900 | 280 | 6,827,332 | 7,334 | 4,129 | 3,205 |

All 8 scenario types appear in every split (test: 53 to 78 each). Structuring-like (D3) positives: 792 train / 269 val / 292 test. At the 1% review budget the test pool (54,439 cases) gives 544 review slots. The test set has 280 independent groups, versus 71 for HI-Small, and 539 positives versus 74.

**Leakage checks (all 11 hard checks pass).** Each scenario and group is in exactly one split; positive-case accounts share nothing across splits; negatives hold no laundering or scenario transaction; no transaction is in cases of two splits; no tail transaction is in any case; transactions of a scenario account inherit that group's split. Informational: 491 entities own accounts in positive cases of more than one split.

**Artifact audits** (gradient boosting on case descriptors; test AUPRC; base rate 0.0099):
| Descriptors | AUPRC | vs base | Meaning |
|---|---|---|---|
| the 4 matched ones (txns, accounts, banks, duration) | 0.189 | 19x | some construction artifact remains (see below) |
| cross-client spread only | 0.219 | 22x | the cross-branch signal alone |
| all shape descriptors | **0.636** | **64x** | no-behaviour heuristic baseline |

**Honest limits of hi-medium-v1.**
- A shape-only classifier reaches **0.636 AUPRC (64x the base rate)** on test. Part of that is legitimate structure (fan-out and scatter-gather have many receivers) and part is that negatives are random benign neighbourhoods, not hard decoys. Case-level scores of any model must be read against this baseline (R12), and a model shows behavioural value only by beating it.
- The matched-shape audit (19x) is higher than in HI-Small (3x), and 35% of negatives missed the matching tolerance (median distance 0.14, tolerance 0.2). The leading cause is mismatch in cross-bank share: 98.9% of scenario transactions cross banks, against a lower share for random normal transactions.
- The audit numbers vary a lot with the split design (an earlier build with a time-forward split gave 0.236 / 0.453 / 0.227); with about 1,600 training positives treat them as rough baselines, not exact thresholds.
- 19% of positive cases are single-transaction cases.
- Negatives are ACH-only by design; regions come from bank names in a synthetic dataset; the 12,487 isolated laundering transactions are outside the case benchmark (D2) and are evaluated only at transaction level.
- The paper-style temporal split keeps the tail: 4,084 of its 11,016 test positives (37%) are tail positives.
- The manifest records git commit `fd86909-dirty` because the build ran before this work was committed; the code that built it is the commit that adds this file.
