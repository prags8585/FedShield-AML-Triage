> **Pilot dataset, superseded (D0 revised 2026-11-05).** The project dataset is HI-Medium; see `docs/eda_findings_hi-medium.md`. These HI-Small numbers are kept for reference and because the same checks were re-run on Medium.

# EDA findings: AML-HI-Small (dataset locked by D0)

Reproduce: `python scripts/build_data.py && python scripts/run_eda.py` (outputs in `results/eda/`,
machine-readable numbers in `results/eda/findings.json`). All figures below come from those scripts.

## 1. Integrity (passes)
| Check | Result |
|---|---|
| Transactions | 5,078,345 rows; 0 lost in cleaning; 0 bad timestamps/amounts/labels/nulls |
| Laundering | 5,177 (0.1019%) |
| Span | 2022-09-01 00:00 to 2022-09-18 16:18 |
| Accounts | 518,581 rows; 515,080 distinct accounts appear in transactions; all (bank, account) pairs resolve after bank-id fix |
| Exact repeated rows | 9 (kept) |
| Same-account transfers | 591,212 (11.6%); same-bank 691,332 (13.6%) |
| Cross-currency transfers | 72,170; amounts equal whenever currencies match |
| Timestamp ties | 14,792 minutes have >1 txn (up to 11,193 in one minute): event order inside a minute is undefined |
| Payment formats (7) | Cheque, Credit Card, ACH, Cash, Reinvestment, Wire, Bitcoin |

## 2. Data-quality issues found, and the rule adopted
1. **Bank codes are zero-padded inconsistently** in the transactions file ('010' and '0010' are both bank 10; 58 such pairs). The accounts file has no padding. Rule: use `from_bank_id` / `to_bank_id` (leading zeros stripped) for every bank join, client assignment and graph. Raw padded codes stay in `from_bank` / `to_bank`. Without this fix the bank-level join to `accounts` fails for every row.
2. **8 account numbers occur under two different banks** (different entities). Accounts must be keyed on `(bank_id, account_number)`, not `account_number` alone.
3. **Timestamps have minute resolution** with massive ties (see above). Temporal models must define a deterministic tie-break (use `txn_id`).

## 3. Labels vs scenarios (the "label gap", Step 1.6)
- 5,177 laundering rows: **3,209 belong to a scenario** (370 scenarios), **1,968 do not**. No non-laundering row is inside a scenario; no row is in two scenarios.
- **Scenario rows are 100% ACH** (3,208 ACH + 1 Bitcoin).
- The 1,968 unmatched rows: **every** Cheque (324), Credit Card (206), Cash (108) laundering row is unmatched, plus 1,275 ACH and 55 Bitcoin. They are mostly isolated single transactions (1,297 connected groups, median size 1, one group of 247). Only 42 touch a scenario account. Amounts are extreme (mean 90.6M vs median 2,955).
- Reading: scenarios are the *layering/movement* patterns; the unmatched rows look like separate labelled transactions (possibly illicit-proceeds entries) with no pattern structure. **Not yet confirmed against the AMLworld paper**; do not treat as proven.
- Consequence: the case table can only be built from the 3,209 scenario transactions; the other 1,968 stay as transaction-level labels. Decision needed (see decisions.md, D2).

Scenario types (count, median txns, max txns, median duration): CYCLE 54 (4, 12, 72h), GATHER-SCATTER 51 (14, 28, 151h), BIPARTITE 49 (4, 15, 24h), FAN-OUT 48 (7, 16, 77h), SCATTER-GATHER 44 (14, 32, 89h), STACK 43 (10, 30, 73h), RANDOM 41 (3, 11, 46h), FAN-IN 40 (8, 16, 85h). No scenario is named structuring.

## 4. Shortcut / leakage checks
Single-feature target-encoding test (encode on first 60% by time, AUPRC on last 20%; base rate 0.00177):
| Feature | AUPRC | Lift |
|---|---|---|
| payment_format | 0.0112 | 6.3x |
| from_bank_id | 0.0072 | 4.1x |
| amount bin | 0.0051 | 2.9x |
| currency | 0.0027 | 1.5x |
| hour, cross-bank, self-transfer, cross-currency | <=0.0024 | ~1.0-1.4x |

- No single feature is a strong shortcut (best AUPRC 0.011, under 2% precision). `payment_format` is the largest but still weak alone. Still run each model with and without it.
- **USD amounts just under $10,000 are not special:** 9k-10k holds 3.09% of laundering vs 0.92% of normal, but 10k-11k holds the same 3.09% vs 0.81%. Enrichment is on both sides of the threshold: there is no threshold-bunching (structuring) signal. Confirms D3 must be an operational proxy.
- Entity: 3,399 entities own both laundering-involved and clean accounts, so `entity_id` is not a trivial label leak. Entities with several accounts should still be kept on one side of any split (not yet checked how often an entity's accounts span banks).

## 5. TIME ARTIFACT (important)
Normal activity collapses after Sep 10: from **Sep 11 to Sep 18 there are only 1,108 transactions and 59.1% are laundering** (655 positives = 12.7% of all positives; 109 scenarios touch this tail). Daily laundering rate before that is 0.03-0.21%.
- Any model that can see absolute time (or position in the file) can learn "late = laundering".
- In the Egressy 60/20/20 temporal split the whole tail falls in **test**: 655 of its 1,797 test positives (36%) are tail positives, which inflates test scores. The GIN reproduction inherits this; report it.
- Rules: no absolute-time features (use deltas / within-window offsets); report FedShield metrics both on the full test set and on the dense period (before Sep 11).

## 6. Graph structure
- 515,080 accounts, 5,078,345 edges, 1,015,736 unique directed pairs: **80% of edges are parallel/repeat edges** (up to 89 between one pair): a true multigraph.
- 114,134 weak components; giant component 372,091 nodes (72%).
- Degrees: median out/in = 2; 99th pct out 91, in 50; **max out-degree 168,672** (hub account), max in-degree 1,084. 18% of accounts only send, 3.5% only receive.
- Laundering-involved accounts (6,357): mean out-degree 86.7 vs 8.9 for the rest. Degree is informative, and the hub needs sampling/capping in graph models.
- 98.9% of laundering-involved accounts also have normal transactions: laundering is mixed into normal activity, not isolated.
- Amounts: 15 currencies on very different scales (Bitcoin median 0.07, Yen median 95,950, max 1.05e12); must normalize per currency.

## 7. Scenario independence (for the split)
- 100 accounts are used by more than one scenario; scenarios form **210 independent groups** (account-connected components), largest 32 scenarios.
- Scenario-held-out splits must split these **210 groups**, not the 370 scenarios, or accounts leak between train and test (about 42 test groups at 20%).
- Against the 60/20/20 temporal cut: 155 of 370 scenarios span a boundary (they last up to 8 days), 104 are train, 16 val, 95 test.

## 8. Pseudo-branch options for D1 (Step 1.7)
| Option | Client sizes (txns) | Cross-client txns | Cross-client laundering | Enrichment | Scenarios single/multi-client |
|---|---|---|---|---|---|
| A. Random size-balanced, N=3 | 1.69M each | 57.0% | 64.3% | 1.1x | 40 / 330 |
| A. Random size-balanced, N=5 | 1.02M each | 69.5% | 78.2% | 1.1x | 38 / 332 |
| **B. Region groups from bank name (US/domestic, Europe, RestOfWorld)** | 2.30M / 1.46M / 1.31M | **12.9%** | **43.9%** | **3.4x** | 120 / 250 |
| B'. 34 individual regions | n/a | 28.1% | 60.3% | 2.2x | n/a |

- Option A makes "cross-branch" meaningless (random grouping: 57% of normal traffic also crosses clients, enrichment only 1.1x).
- Option B is a realistic partition (bank names carry a country: "Germany Bank #945"; unnamed banks are US-domestic), the clients have nearly identical laundering rates (0.103%, 0.099%, 0.103%) but different feature mixes (non-IID in features, not in label rate), and laundering is **3.4x more likely to cross clients than normal traffic**. That is the cross-branch signal the project claims. **Recommended for D1.**
- Caveat to state in the report: the region is inferred from bank names in a synthetic dataset, not an observed branch.

## 9. What must happen before the dataset is frozen (gate G2)
1. Decide D1 (recommend Option B) and D2 (how to treat the 1,968 non-scenario laundering rows).
2. Freeze the bank-id canonicalization and account key rules (section 2).
3. Build case table and splits with the **210 independent scenario groups** and the **tail-period policy**.
4. Run the leakage checker on the splits; tag `hi-small-v1`.

## 10. The frozen dataset: hi-small-v1 (built by `scripts/build_v1.py`)
Files (`data/processed/hi-small-v1/`, not in Git; checksums in `manifests/hi-small-v1_manifest.json`):
`transactions_v1` (5,078,345 rows: cleaned + canonical bank ids + client ids + tokens + labels + splits + period),
`accounts_v1`, `bank_clients` (30,470 banks to 3 clients), `scenarios_v1` (370), `cases` (36,663), `case_transactions`.

**Clients (D1).** US-domestic 10,885 banks, Europe 9,843, RestOfWorld 9,742.

**Case table (D2/D5/R8-R10).**
| Split | Positive cases | Negative cases | Transactions (all) | Laundering txns | Scenario txns | Isolated laundering txns |
|---|---|---|---|---|---|---|
| train | 217 | 21,700 | 2,190,442 | 2,371 | 1,631 | 740 |
| val | 72 | 7,200 | 1,138,816 | 1,199 | 703 | 496 |
| test | 74 | 7,400 | 1,749,087 | 1,607 | 875 | 732 |

All 8 scenario types appear in every split (test: 7 to 12 per type). Structuring-like (D3) positives: 115 train / 29 val / 39 test. Test has 71 independent groups, so the 74 positives are close to independent draws.
At the 1% review budget the test pool (7,474 cases) gives 74 review slots.

**Leakage checks (all hard checks pass).** Each scenario and group is in exactly one split; positive-case accounts share nothing across splits; negatives hold no laundering or scenario transaction; no transaction is in cases of two splits; negatives sit inside their split's time range; no tail transaction is in any case. Informational: 69 entities own accounts in positive cases of more than one split (should be reported, not enforced).

**Artifact audits** (gradient boosting on case descriptors; test AUPRC; base rate 0.0099):
| Descriptors | AUPRC | vs base | Meaning |
|---|---|---|---|
| the 4 matched ones (txns, accounts, banks, duration) | 0.029 | 3x | construction artifact is negligible |
| cross-client spread only | 0.199 | 20x | the cross-branch signal alone is already strong |
| all shape descriptors | 0.242 | 24x | no-behaviour heuristic baseline |

**Honest limits of v1.**
- 74 test positives: wide confidence intervals (about +/-11 points on recall); report 5 seeds with CIs.
- 38% of negatives did not reach the shape-match tolerance (median distance 0.16, tolerance 0.2); matching is good, not perfect.
- Negatives are random benign neighbourhoods, not hard decoys. They are ACH-only by design.
- Regions come from bank names in a synthetic dataset; cross-region spread being predictive is partly a property of the generator.
- The 1,968 isolated laundering transactions are outside the case benchmark (D2) and are evaluated only at transaction level.
- Case-level scores are for the dense period only; the Egressy reproduction keeps the tail (36% of its test positives).
