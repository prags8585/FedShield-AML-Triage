# FedShield: Master Plan of Action (`main.md`)

**Project:** Federated AML Triage for Cross-Branch Structuring
**Dataset:** IBM AMLworld AML-HI-Medium only (decision D0; AMLSim and the other variants are not used)
**Written:** 2026-10-19, refreshed 2026-11-10 (single dataset, EDA verified and automated). This is the single source of truth.

> **How to use this file:** hand it to Claude (or any collaborator) at the start of a work session and say which Part/Step you are on. Every step has an input, an action, an output and a "done when" check. Nothing here depends on prior chat context.

---

## 0. Project in one paragraph

Banks cannot pool raw transactions across branches, yet laundering patterns are often only visible when activity across branches is combined. FedShield builds a **privacy-conscious federated learning benchmark**: branch-partitioned clients train models locally, share only model updates, and produce risk scores that **rank cases for a human AML analyst under a fixed review budget**. Four model families (Federated Temporal Transformer, TGN/TGAT, HGT, self-supervised temporal graph autoencoder) are compared against a reproduced published baseline (Egressy et al. 2024, GIN) under one common protocol. The system supports triage only; no filing or disposition decision is automated.

## 1. The plan at a glance

| | **Part 1 (semester 1, DATA 298A)** | **Part 2 (semester 2, DATA 298B)** |
|---|---|---|
| Theme | Foundation + baseline + first federated model | Remaining models + analysis + system layer |
| Phases | 0 Setup, 1 Data, 2 Baseline & harness, 3A Federated Temporal Transformer | 3B TGN, HGT, SSL autoencoder, 4 Analysis, 5 System, 6 Delivery |
| Standalone value | A reproduced baseline and one federated model compared fairly | The full 4-model benchmark and an end-to-end triage prototype |
| Hard gate to leave the part | G1 to G5 below | G6 to G9 below |

**Rule of dependency:** Part 2 plugs new models into the harness, splits and client data built in Part 1. Do not start Part 2 model work until G4 (harness) is passed.

**Tiering inside Part 2:** Phases 3B and 4 are **core**. Phase 5 (streaming + agents) is **stretch**: attempt only after the benchmark is complete. If time is short, replace Phase 5 with a simple Streamlit ranked-case page.

---

## 2. Facts already established (measured by `scripts/run_eda.py`, verified by `scripts/verify_eda.py`)

Details: `docs/eda_findings_hi-medium.md`. Independent recomputation from the raw files: `docs/eda_verification.md` (all checks pass).

| Fact | Value |
|---|---|
| Source files | `HI-Medium_Trans.csv` (3.03 GB), `HI-Medium_accounts.csv`, `HI-Medium_Patterns.txt` (SHA-256 in `manifests/HI-Medium_manifest.json`) |
| Transactions | **31,898,238** rows, all valid (no missing values, bad timestamps, bad amounts or bad labels) |
| Laundering-labelled transactions | **35,230** (**0.110 %**); an all-"normal" predictor is 99.89 % accurate, so accuracy is meaningless |
| Time span | 2022-09-01 to 2022-09-28; normal traffic stops after 2022-09-16 |
| Accounts / banks / entities | 2,087,786 accounts (2,077,023 used), 122,333 banks, 668,138 entities; 0 transaction accounts missing from the accounts file |
| Currencies / payment formats | 15 / 7 |
| Exact repeated rows | 20, retained |
| Schemes in Patterns file | **2,756** schemes, **22,743** transaction lines; every line matches exactly one transaction |
| Scheme types | BIPARTITE 369, CYCLE 367, FAN-IN 355, FAN-OUT 345, STACK 336, RANDOM 331, SCATTER-GATHER 331, GATHER-SCATTER 322 |
| **Structuring-named schemes** | **0**; no bunching below the $10,000 limit. AMLworld models graph laundering patterns, not reporting-threshold structuring |
| Branch identifiers | **None.** Branches are simulated from the country in bank names (D1) |
| Laundering rate by payment format | ACH 0.80 %, Bitcoin 0.04 %, Cash 0.02 %, Cheque 0.02 %, Credit Card 0.02 %; Reinvestment and Wire 0 %. `payment_format` is the largest single-column shortcut (6.5x lift) |
| Label gap | 22,743 laundering rows are inside schemes (all ACH except 3); 12,487 are isolated, pattern-less rows |
| Late-period artifact | From 2022-09-17: 6,987 transactions, 58.5 % laundering (738 schemes touch it) |
| Scheme overlap | 1,041 accounts appear in 2+ schemes; 1,129 independent groups, the largest holds 449 schemes (16 %) |

---

## 3. Critical definitions (decide once, write down, never silently change)

These are the foundation. Each carries a **recommended default**; the chosen value goes in `docs/decisions.md` (Section 11).

| ID | Term | Recommended definition |
|---|---|---|
| **D1** | **Branch (pseudo-branch client)** | **Final.** A federated client = a **region group** of banks derived from the country in each bank's name (US-domestic, Europe, RestOfWorld; N = 3). A transaction belongs to the client of its **sender** bank; a receiver in another client = **cross-branch edge**. Laundering is 3.6x more likely to cross branches than normal traffic (random grouping: 1.1x). Branches are *simulated*, not observed. |
| **D2** | **Case** | **Final.** One **laundering scheme** from the Patterns file is a **positive case** (2,721 cases kept to the dense period). A **negative case** is a matched benign ACH neighbourhood (272,100). A case is scored as a unit. The 12,487 isolated laundering rows are not cases; they are evaluated at transaction level only. |
| **D3** | **"Structuring" (operational)** | AMLworld has no threshold-structuring. Define **structuring-like** = scenario types that split value across many transfers: **FAN-OUT, SCATTER-GATHER, GATHER-SCATTER** (and FAN-IN). Report results for all scenario types **and** the structuring-like subset, with the honest statement that this is an operational proxy. |
| **D4** | **Analyst review budget** | Fixed **top-1 %** of ranked cases (as promised in the workbook); also report top-0.5 % and top-2 % as sensitivity. Chosen before final evaluation. |
| **D5** | **Scheme-held-out split** | **Final.** Whole account-connected groups of schemes go to exactly one of train/val/test (random, seed 42, largest group pinned to train): 1,636 / 546 / 539 positive cases. Verified by an automated leakage check. |
| **D6** | **Reproduction split (for GIN)** | **Final.** The paper's temporal split (whole-day boundaries approximating 60/20/20) on AML Medium HI, kept separate from D5. Target: minority-class F1 **42.20 ± 0.44** (Egressy et al. 2024, Table 2, GIN row). A *reproduction checkpoint only*, not a success threshold for the FedShield task. |
| **D7** | **Metrics (the six)** | Case-level **AUPRC**; **minority-class F1**; **precision@budget**; **recall** (also recall@budget); **calibration** (ECE + reliability curve); **latency** (p50/p95 per case). Plus false-positive rate and graph-path case recall as secondary. Five seeds, mean ± 95 % CI. |

---

## 4. Architecture

### 4.1 Layered view

```
┌──────────────────────────────────────────────────────────────────────────┐
│ L6  PRESENTATION   Streamlit analyst page (P1: ranked cases)             │
│                    FastAPI + Streamlit + human review (P2)               │
├──────────────────────────────────────────────────────────────────────────┤
│ L5  AGENTS (P2, stretch)  LangGraph + local Ollama                       │
│     Structuring → Money-Trail → Evidence/Triage → Report-Draft           │
│     Hard checks stay in CODE; LLM only drafts grounded summaries         │
├──────────────────────────────────────────────────────────────────────────┤
│ L4  SYSTEM/EVENTS (P2, stretch)  Branch streams → Kafka → Redis (masked  │
│     events) → Neo4j shared evidence graph                                │
├──────────────────────────────────────────────────────────────────────────┤
│ L3  EVALUATION     One harness: metrics, budget ranking, seeds, CIs,     │
│                    calibration, latency, leakage checks, result tables   │
├──────────────────────────────────────────────────────────────────────────┤
│ L2  MODELS + FEDERATION                                                  │
│     Centralized reference: GIN (reproduction), upper-bound runs          │
│     Federated: FedAvg/FedProx server + N branch clients                  │
│     Models: FedTemporalTransformer | TGN/TGAT | HGT | TemporalGraphAE    │
├──────────────────────────────────────────────────────────────────────────┤
│ L1  DATA           raw → clean Parquet → pseudo-branch clients →         │
│                    tokenized IDs → case table → splits → model views     │
└──────────────────────────────────────────────────────────────────────────┘
        Cross-cutting: configs (YAML), seeds, manifests/checksums,
        experiment tracking, tests, decision log
```

### 4.2 Data flow (Part 1 scope)

```
Raw CSV/TXT (read-only, SHA-256 verified)
   │  chunked read (100k rows), explicit sender/receiver column names
   ▼
transactions_cleaned.parquet  (types fixed; bank/account kept as TEXT)
   │  + accounts.parquet, patterns table (scenario_id, type, txn keys)
   ▼
Pseudo-branch assignment (D1)  ──► client_id per transaction
   │
   ▼
Account tokenization (salted SHA-256; salt kept OUT of repo)
   │
   ▼
Case table (D2): scenario_id → txn ids, type, label; negative cases sampled
   │
   ├──► Split A: Egressy temporal 60/20/20 (D6)     → GIN reproduction
   └──► Split B: scenario-held-out + client-partitioned (D5) → all FedShield models
   │
   ▼
Model views (built from ONE common processed representation)
   • tabular/sequence view  → Federated Temporal Transformer
   • directed multigraph    → GIN / PNA (reverse MP, ports, ego IDs)
   • temporal event stream  → TGN / TGAT          (Part 2)
   • typed graph            → HGT                  (Part 2)
   • normal-only stream     → graph autoencoder    (Part 2)
```

### 4.3 Federation design

- **Simulation, not deployment.** N clients are simulated in one process (or one per GPU). Privacy is *by construction of the setup* (only weights leave a client), with **no formal privacy guarantee** (no DP/secure aggregation claimed). State this explicitly in every report.
- **Server:** FedAvg (McMahan et al. 2017) as the default; FedProx (Li et al. 2020) as the non-IID robustness variant. A custom PyTorch loop is the default for control; Flower is optional if it saves time.
- **Client interface (same for every model):**
  `local_train(global_weights, local_data, epochs) -> (new_weights, n_samples, local_metrics)`
- **Round loop:** broadcast weights → each client trains locally → server weighted-averages by sample count → evaluate global model on validation → checkpoint.
- **Enforced property (testable):** a logging wrapper records everything leaving a client; test asserts only tensors/weights and scalar metrics appear, **never raw rows**.
- **Cross-branch edges:** a client sees only its own transactions. For graph models, edges to an account owned by another client are represented only by the **tokenized** counterparty id plus edge features, not by that account's remote history. This is what makes the "cross-branch" problem hard, and must be implemented consistently.
- **Comparison references for every federated model:** (a) **local-only** (each client alone), (b) **federated**, (c) **centralized** (pooled, upper bound). The federated-vs-centralized gap is a headline result.

### 4.4 Repository layout (create in Step 0.1)

```
fedshield/
├── main.md                      # this file
├── README.md
├── pyproject.toml / requirements.txt   # pinned versions
├── configs/                     # YAML: data, split, model, fed, eval (one per experiment)
├── data/                        # GITIGNORED. raw/, interim/, processed/
├── manifests/                   # data_manifest.json (file, size, sha256, rows, label rate)
├── docs/
│   ├── decisions.md             # D1-D7 + every later change (dated)
│   ├── data_card.md
│   └── protocol.md              # the common evaluation protocol (frozen at G3)
├── src/fedshield/
│   ├── data/        ingest.py clean.py patterns.py branches.py tokenize.py cases.py splits.py views.py
│   ├── models/      gin.py  fed_transformer.py  tgn.py  hgt.py  tgae.py   (common base class)
│   ├── federated/   client.py server.py strategies.py (fedavg, fedprox) comms_log.py
│   ├── eval/        metrics.py budget.py calibration.py latency.py leakage.py report.py
│   ├── system/      (Part 2) stream/ graph_store/ agents/ api/
│   └── utils/       seed.py config.py io.py logging.py
├── notebooks/       02_hi-medium_eda_walkthrough.ipynb (+ .html), generated by scripts/render_notebook.py
├── scripts/         run_experiment.py  build_data.py  make_report.py
├── tests/           test_clean.py test_branches.py test_splits_leakage.py test_metrics.py test_fed_privacy.py
├── results/         runs/<exp_id>/{config.yaml,metrics.json,preds.parquet,log.txt}  (tables checked in, big files not)
└── app/             (Part 1 light Streamlit; Part 2 full dashboard)
```

### 4.5 Technology choices

| Concern | Choice | Notes |
|---|---|---|
| Language / DL | Python 3, PyTorch | |
| Graph | PyTorch Geometric (GIN/PNA, HGT, TGN memory module) | Check PyG ↔ CUDA ↔ GPU generation compatibility early |
| Tabular I/O | pandas (chunks), DuckDB, PyArrow/Parquet | Proven in the EDA pipeline |
| Federation | Custom FedAvg/FedProx loop (Flower optional) | |
| Metrics | scikit-learn + custom budget/calibration code | |
| Tracking | Config-per-run + `results/runs/` folder (add MLflow or W&B only if wanted) | |
| Compute | University GPU lab (RTX 4090/5090, reservation by email), SJSU HPC (needs request), Colab/Kaggle free tiers; **no paid GPUs** | Confirm limits in Step 0.3 |
| Part 2 system | Kafka/Docker, Redis, Neo4j, LangGraph + Ollama, FastAPI, Streamlit | Stretch tier |

---

# PART 1: Foundation, baseline, first federated model

**Goal:** a clean, reproducible slice you can defend on its own.
**Deliverables:** documented data pipeline; reproduced GIN; common evaluation harness; Federated Temporal Transformer evaluated with the harness; basic ranked-case page; Part 1 report.

## Phase 0: Setup

| Step | Action | Output | Done when |
|---|---|---|---|
| 0.1 | Create repo with the layout in 4.4; pin dependencies; add `.gitignore` for `data/`, `results/**/preds*`, secrets | Empty skeleton on GitHub | Fresh clone + `pip install` works |
| 0.2 | Decision log: create `docs/decisions.md`; enter D1 to D7 as *Proposed* | File | Every D has an owner decision and date |
| 0.3 | Compute plan: email the department GPU lab (reservation rules, limits, remote access); request SJSU HPC via instructor; record Colab/Kaggle quotas; time one tiny training job | `docs/compute.md` | You know where each run type will execute and its limit |
| 0.4 | Seed + config utilities (global seed setter, YAML loader, run-id generator) | `utils/` | Same seed reproduces identical output |
| 0.5 | Implement ingest/clean/pattern parsing as scripts in `src/fedshield/data/` | Scripts | Output equals the raw files' 31,898,238 rows / 35,230 laundering (checked by `verify_eda.py`) |

**Gate G1 (setup):** repo runs from clean clone; compute path confirmed; D1 to D7 drafted.

## Phase 1: Data

| Step | Action | Output | Done when |
|---|---|---|---|
| 1.1 | **Ingest + manifest.** Verify SHA-256, byte size, row count; write `manifests/data_manifest.json`. Raw files read-only | Manifest | Re-running detects any file change |
| 1.2 | **Clean to Parquet.** Chunked read; explicit `sender_account`/`receiver_account` (the CSV repeats the name `Account`); keep bank/account as text (leading zeros matter); parse timestamps; add `record_id`; keep the 9 repeated-row groups | `transactions_cleaned.parquet` | 31,898,238 in = out; zero invalid rows; schema test passes |
| 1.3 | **Accounts + linkage audit.** Join accounts, confirm 0 unmatched keys | `accounts.parquet`, audit csv | Matches the EDA (2,077,023 pairs used / 0 unmatched) |
| 1.4 | **Patterns parser.** Parse BEGIN/END blocks into a `scenarios` table: `scenario_id`, `type`, `n_txn`, `txn record_ids`, accounts involved, time range | `scenarios.parquet` | 2,756 schemes; 22,743 lines each matched to exactly one transaction |
| 1.5 | **Statistics + EDA report.** Class balance, time profile, per-payment-format/currency rates, bank-size distribution, scenario-type stats, degree distributions. Plots live in the notebook | `docs/eda_findings_hi-medium.md` + figures | Every number traceable to a script |
| 1.6 | **Resolve the label gap.** Explain 35,230 labelled vs 22,743 pattern lines (read AMLworld paper and Multi-GNN docs; inspect unmatched laundering rows) | Written finding in `decisions.md` | Decision on how unmatched laundering rows are handled (assign to nearest scenario, treat as transaction-level only, or exclude from case metrics) |
| 1.7 | **Pseudo-branches (D1).** Implement bank to client assignment (size-balanced, N = 3); compute per-client size, label rate, scenario-type mix, cross-client edge share, bank overlap; flag non-IID-ness | `branches.py`, client table, plot | Partition is deterministic, documented, and the cross-branch fraction of laundering is reported. If almost no laundering crosses clients, revise D1 *now* |
| 1.8 | **Tokenization.** Salted SHA-256 over account (and bank) ids; salt stored outside repo; same account → same token across clients | `tokenize.py` + test | Test: linkage preserved, original id not recoverable from stored artifacts |
| 1.9 | **Case table (D2).** Positives from scenarios; matched negative sampling; assign scenario type and structuring-like flag (D3); each case lists its transactions | `cases.parquet` | Positive:negative ratio and sampling rule documented; no negative overlaps a positive scenario |
| 1.10 | **Splits.** Split A (Egressy 60/20/20 temporal, for GIN). Split B (scenario-held-out, client-partitioned, time-aware, D5). Save as fixed id lists | `splits/*.parquet` | `leakage.py` passes: no scenario/entity/future-event leakage; class counts per split reported |
| 1.11 | **Model views.** Build, from the one processed representation, (a) per-client sequence/tabular view, (b) directed multigraph for GIN | `views.py` | Both views regenerate from Parquet + config in one command |
| 1.12 | **Data tests.** Unit tests for clean, branches, tokenization, splits-leakage | `tests/` green | CI/local pytest passes |

**Gate G2 (data):** manifest committed, cases and splits frozen, leakage check green, D1/D2/D3/D5 marked *Final*. After this, changes require a logged decision and re-running everything downstream.

## Phase 2: Baseline and evaluation harness

| Step | Action | Output | Done when |
|---|---|---|---|
| 2.1 | **Study the reference.** Read Egressy et al. in full again for exact setup (GIN + reverse message passing + ports + ego IDs; features used; loss weighting; 60/20/20 temporal split; 5 seeds). Clone IBM/Multi-GNN and inspect its data processing and model code | Notes in `docs/gin_repro.md` | You can list every hyperparameter and preprocessing step the paper reports |
| 2.2 | **Pilot on a subset.** Run GIN on a small slice end-to-end to find bugs before full-scale | Pilot log | Training runs, loss decreases, metric computed |
| 2.3 | **Full GIN reproduction on Split A.** Use either the official repo code (preferred, cite it) or your reimplementation. Five seeds | `results/runs/gin_repro/` | **Minority-class F1 within 42.20 ± 0.44 (41.76 to 42.64).** If outside: diagnose (split, features, class weights, seed averaging), document the gap honestly; do not tune toward the number on test data |
| 2.4 | **Harness core.** `metrics.py` (AUPRC, minority F1, recall), `budget.py` (top-k % ranking, precision/recall@budget), `calibration.py` (ECE, reliability), `latency.py` (p50/p95 per case) | Library + tests | Metrics match scikit-learn on toy inputs; budget code unit-tested |
| 2.5 | **Case-level evaluation.** Aggregate transaction scores to case scores (max, mean, top-k mean; choose on validation), rank cases, compute all six metrics at 1 % (and 0.5 / 2 %) | `eval/report.py` | One function takes `preds.parquet` and returns the full metrics table |
| 2.6 | **Seeds + CI.** Runner executes 5 seeds, aggregates mean ± 95 % CI, writes `metrics.json` + a markdown table | `scripts/run_experiment.py` | One command produces a reproducible results table |
| 2.7 | **Freeze the protocol.** Write `docs/protocol.md`: split, budget, case aggregation, metrics, seeds, what may and may not be tuned on validation | Protocol doc | Signed off; further changes are logged decisions |
| 2.8 | **GIN on the FedShield protocol** (Split B, centralized and, where possible, per-client) as a reference row | Results row | Same table format as future models |

**Gate G3 (baseline):** GIN reproduction reported (in range, or gap documented). **Gate G4 (harness):** protocol frozen; harness tested; GIN row produced by the same harness the models will use.

## Phase 3A: Federated Temporal Transformer

| Step | Action | Output | Done when |
|---|---|---|---|
| 3A.1 | **Input design.** Per-account (or per-case) time-ordered transaction sequences with features: log-amount, time delta, payment format, currency, in/out direction, counterparty-bank-crosses-client flag, tokenized counterparty embedding. Sequence length cap + sampling rule | `views.py` extension | Shapes and padding/mask tested; no leakage of future events |
| 3A.2 | **Model.** Compact Transformer encoder (e.g., 2 to 4 layers, small hidden size) with temporal/positional encoding; pooling to a case/account score; class-imbalance handling (weighted loss or focal loss, plus balanced sampling) | `fed_transformer.py` | Overfits a tiny batch; forward/backward OK |
| 3A.3 | **Centralized run** (pooled data) | Run + metrics | Upper-bound reference row in harness table |
| 3A.4 | **Local-only runs** (one model per client) | Run + metrics | Lower-bound reference rows |
| 3A.5 | **Federated run: FedAvg** across N = 3 clients, tuned rounds/local epochs on validation only | Run + metrics | Round-by-round validation curve saved |
| 3A.6 | **FedProx run** + a simple non-IID stress (skew the client partition) | Run + metrics | Documented effect of non-IID |
| 3A.7 | **Privacy-property test:** communication log proves only weights/metrics cross client boundary | `test_fed_privacy.py` | Test green (supports success criterion "zero raw records shared") |
| 3A.8 | **Results table** vs GIN, using the frozen protocol, 5 seeds, CIs | `results/tables/part1.md` | Table contains: GIN, Transformer local / federated / centralized, all six metrics |
| 3A.9 | **Early error analysis:** which scenario types are caught/missed; cross-client vs within-client cases | Short notes | Informs Part 2 |

**Gate G5 (first federated model):** federated Transformer evaluated under the frozen protocol with the three reference settings.

## Phase 3A-L: Light analyst view (Part 1, optional but small)

| Step | Action | Done when |
|---|---|---|
| L.1 | Streamlit page that loads `preds.parquet`, shows the top-1 % cases ranked by score, with the case's transactions, scenario type (if known) and score | Runs locally; no model retraining inside the app |
| L.2 | Show a banner: "Decision support only. A human decides." | Present |

(No Kafka, Redis, Neo4j or LLM agents in Part 1.)

## Part 1 closing

| Step | Action | Output |
|---|---|---|
| P1.1 | Part 1 report: problem, definitions D1 to D7, data pipeline, EDA, GIN reproduction, harness, federated Transformer results, limitations, Part 2 plan | `docs/part1_report.md` and final document |
| P1.2 | Reproducibility pass: fresh clone, one command per stage reproduces numbers; tag release `part1-final` | Git tag |
| P1.3 | Update this file: mark completed steps, record final decisions and measured results | Updated `main.md` |

**Part 1 success criteria (all must hold):**
1. Data pipeline reproducible, manifest + checksums committed, leakage check green.
2. GIN minority-class F1 reproduced within 42.20 ± 0.44, **or** the gap analyzed and documented.
3. Federated Transformer evaluated with all six metrics, five seeds, at the fixed 1 % budget, with local / federated / centralized rows.
4. Zero raw records leave a client (tested).
5. Everything runs from configs; results regenerate from a clean clone.

---

# PART 2: Remaining models, analysis, system

**Goal:** complete the four-model benchmark, explain the results, and (stretch) build the triage prototype.
**Entry condition:** Part 1 gates G1 to G5 passed; harness and splits frozen.

## Phase 3B: Remaining models (each plugs into the same harness and splits)

Each model follows the same sub-steps: **(i)** build view, **(ii)** pilot on a subset, **(iii)** centralized, **(iv)** local-only, **(v)** federated (FedAvg, then FedProx), **(vi)** 5 seeds with CIs, **(vii)** add rows to the results table.

### 3B.1 TGN / TGAT

| Item | Plan |
|---|---|
| Input | Chronological stream of timestamped account-to-account events with edge features; tokenized ids |
| Model | TGN (memory module + message function + embedding) per Rossi et al. 2020; TGAT (temporal attention, Xu et al. 2020) as the alternative |
| **Decision TGN vs TGAT** | Run both on a small validation-only pilot; pick one by **validation** result; freeze before test |
| Federation | Per-client memory kept local; only model weights aggregated. Decide and document how remote-account memory is handled (default: none; counterparty appears only as a tokenized feature) |
| Risks | Memory grows with accounts (518k); use batching in time order; checkpoint memory state; watch temporal leakage when splitting streams |

### 3B.2 HGT

| Item | Plan |
|---|---|
| Graph | Node types: account, transaction, (pseudo-)branch/bank. Edge types: sends, receives, belongs-to. Edge/node features from transaction attributes |
| Model | Heterogeneous Graph Transformer (Hu et al. 2020): type-dependent attention + relative temporal encoding |
| Scale handling | Neighbour sampling / induced subgraphs around flagged or candidate accounts; never full-graph on laptops |
| Federation | Each client holds its subgraph; cross-client edges to tokenized stubs only |
| Risk | Memory heavy; plan sampling first, not as a fallback |

### 3B.3 Self-supervised temporal graph autoencoder

| Item | Plan |
|---|---|
| Training | **Normal-only** (train on non-laundering activity; label-free) with edge/feature reconstruction; add a temporal component (time-aware encoder). Builds on graph-autoencoder idea (Kipf & Welling 2016); consider LaundroGraph as related AML work |
| Scoring | Reconstruction error (and/or embedding distance) aggregated to case score |
| Validity check | Confirm scores correlate with risk on validation; report that "anomalous" does not automatically mean "laundering" (stated limitation) |
| Federation | FedAvg of encoder/decoder; evaluate local vs federated vs centralized |

**Gate G6 (models):** all four models + GIN have complete rows (local/federated/centralized where meaningful) under the frozen protocol.

## Phase 4: Analysis

| Step | Action | Output |
|---|---|---|
| 4.1 | **Unified benchmark table:** 5 methods × 6 metrics × budgets, mean ± CI; significance tests where claims are made | `results/tables/benchmark.md` |
| 4.2 | **Ablations:** features (e.g., payment format, which can dominate), temporal vs non-temporal, client count N = 3 vs 5, FedAvg vs FedProx, case aggregation rule, with/without class-imbalance handling | Ablation tables |
| 4.3 | **Robustness:** non-IID severity, missing client, client dropout, noisy labels | Plots |
| 4.4 | **Privacy–utility trade-off:** federated vs centralized gap; (optional) gradient-clipping/DP-noise experiment to show the trade-off, clearly labelled as illustrative, not a formal guarantee | Plot |
| 4.5 | **Failure analysis:** missed cases and top false positives by scenario type; cross-client vs within-client cases; amount/time patterns; per-model complementarity | Written analysis + examples |
| 4.6 | **Calibration + latency report** | Tables |

**Gate G7 (analysis):** every claim in the final report points to a table/figure produced by a script.

## Phase 5: System layer (STRETCH; only after G7)

| Step | Action | Notes |
|---|---|---|
| 5.1 | **Branch event streams:** three isolated producers replay client data in time order (Kafka/Docker); each computes a local score with the federated model | Faker only for replayable synthetic live feed |
| 5.2 | **Masked events to Redis:** events carry tokenized ids + scores, no raw identifiers | Verify masking by test |
| 5.3 | **Shared evidence graph (Neo4j):** tokenized accounts, transfers, case links | Cypher queries for money trails |
| 5.4 | **Agents (LangGraph + local Ollama):** Structuring, Money-Trail, Evidence/Triage, Report-Draft. **Hard checks (thresholds, counts, path existence) are code**; the LLM only drafts summaries from retrieved evidence and must cite evidence ids | Metric: grounded-evidence compliance (share of statements traceable to evidence) |
| 5.5 | **Dashboard (FastAPI + Streamlit):** ranked cases, evidence, agent drafts, **mandatory human approve/reject** | No automated filing or disposition |
| 5.6 | **Feedback loop:** analyst-confirmed labels written back and used in a federated update round | Demonstrate one full loop |
| 5.7 | **System tests:** p95 latency per case, masking test, evidence-grounding test, end-to-end smoke test | Report numbers |

**Gate G8 (system):** end-to-end demo from branch stream to human-reviewed report on replayed data.
**Fallback if cut:** keep the Part 1 Streamlit page, extended to all models; state agents as future work.

## Phase 6: Delivery

| Step | Output |
|---|---|
| 6.1 | Final report (problem, related work, definitions, data, methods, benchmark, ablations, failure analysis, limitations, ethics/privacy statement) |
| 6.2 | Presentation + demo recording |
| 6.3 | Release: tagged repo, README with one-command reproduction, data card, results tables, model cards |
| 6.4 | Final update of this `main.md` |

**Gate G9 (final):** clean-clone reproduction of the headline table.

**Part 2 success criteria:**
1. All four models + GIN evaluated under the same frozen protocol with all six metrics, five seeds, CIs, at the 1 % budget.
2. Ablations, robustness and failure analysis complete.
3. Zero raw records shared between clients (tested for every federated model).
4. (Stretch) End-to-end human-in-the-loop prototype.

---

## 5. Evaluation protocol (frozen in Step 2.7)

- **Unit of evaluation:** the case (D2). Transaction scores are aggregated to case scores with one rule chosen on validation.
- **Splits:** reproduction on Split A; everything else on Split B. Never tune on test.
- **Metrics:** the six in D7 plus secondary FPR and graph-path case recall.
- **Budget:** top-1 % primary; 0.5 % and 2 % sensitivity.
- **Seeds:** five; report mean ± 95 % CI (t-interval or bootstrap; state which).
- **Fair comparison rules:** same splits, same case aggregation, same budget, same early-stopping rule on validation, comparable tuning effort, documented configs.
- **Never report:** accuracy as a headline metric (0.1 % positives), or the 42.20 baseline figure as a target for FedShield results.

## 6. Experiment matrix (what must exist at the end)

| Method | Local-only | Federated (FedAvg) | Federated (FedProx) | Centralized |
|---|---|---|---|---|
| GIN (reproduction on Split A) | n/a | n/a | n/a | yes |
| GIN (Split B reference) | optional | optional | optional | yes |
| Federated Temporal Transformer (P1) | yes | yes | yes | yes |
| TGN or TGAT (P2) | yes | yes | yes | yes |
| HGT (P2) | yes | yes | yes | yes |
| Temporal graph autoencoder (P2) | yes | yes | yes | yes |

## 7. Reproducibility rules

1. Raw data read-only; every derived file produced by a script from a config.
2. Every run saves: config, git commit hash, seed, data manifest version, metrics, predictions.
3. Pin library versions; record GPU type and CUDA version per run.
4. Fixed splits are files, never regenerated randomly.
5. Salt and secrets never committed.
6. Keep raw data out of Git (use Drive/local plus the manifest).

## 8. Risk register

| Risk | Likelihood / impact | Trigger | Mitigation |
|---|---|---|---|
| Pseudo-branches meaningless (little laundering crosses clients) | Medium / High | Step 1.7 shows tiny cross-client share | Re-partition (different grouping, N), or report as limitation; decide before G2 |
| "Structuring" claim over-stated | High / High | Reviewer asks about threshold structuring | Use D3 operational definition; state AMLworld has 0 structuring-named scenarios |
| Label gap (35,230 vs 22,743) mishandled | Medium / High | Case labels inconsistent | Resolve in 1.6 before cases |
| Feature leakage (payment format almost determines label) | Medium / High | Suspiciously high scores | Ablation without those features; report both |
| GIN reproduction misses range | Medium / Medium | F1 outside 27.57 to 29.83 | Compare with official repo; document the gap honestly |
| Memory limits (5M rows, 518k accounts) | High / High | OOM | Chunking, Parquet, neighbour sampling, subgraphs, checkpointing |
| Extreme class imbalance | High / High | Unstable recall/F1 | Weighted/focal loss, balanced sampling, AUPRC |
| Non-IID clients | Medium / High | FedAvg diverges | FedProx, client-distribution summary, robustness ablation |
| GPU access unconfirmed | High / High | No reservation | Step 0.3 early; Colab fallback; scope levers |
| Part 2 scope creep (system layer) | High / High | Benchmark unfinished | Phase 5 is stretch; gate on G7 |
| Temporal leakage in stream models | Medium / High | Test events inform training | Chronological batching; leakage tests |
| LLM hallucination in agents | Medium / High | Unsupported claims in drafts | Evidence-ID citation, code-level checks, human approval |

## 9. Scope

**In scope:** synthetic AML data validation; documented pseudo-branch simulation; GIN reproduction; four federated/graph models; common protocol; analyst-budget metrics; analysis; (stretch) human-in-the-loop prototype.
**Out of scope:** real bank data; production deployment; formal privacy guarantees (DP/secure aggregation proofs); automatic SAR filing; account closure; automated case disposition.
**Priority when things conflict:** (1) data validity → (2) baseline reproduction → (3) federated Transformer → (4) consistent evaluation → (5) reproducibility → (6) other models → (7) system layer.

## 10. Reading list (cite only what you have actually read)

| Paper | Used for |
|---|---|
| Altman et al. 2023, AMLworld (NeurIPS D&B) | Dataset, patterns, labels |
| Egressy et al. 2024, directed multigraph GNNs (AAAI) | GIN baseline, Table 2, split, features |
| IBM/Multi-GNN repository | Reference implementation |
| McMahan et al. 2017, FedAvg | Aggregation |
| Li et al. 2020, FedProx | Non-IID robustness |
| Rossi et al. 2020, TGN; Xu et al. 2020, TGAT | Temporal graph models |
| Hu et al. 2020, HGT | Heterogeneous graph model |
| Kipf & Welling 2016, (V)GAE; Cardoso et al. 2022, LaundroGraph | Self-supervised graph anomaly detection |
| Liu et al. 2024, FALD-BGAT | Related federated AML work (not a baseline) |
| Weber et al. 2019 | Early GCN for AML |

## 11. Decision log (maintain in `docs/decisions.md`)

Format: `ID | date | decision | alternatives considered | reason | impact`. Start with D1 to D7 from Section 3. Add: label-gap handling (1.6), TGN vs TGAT choice (3B.1), case aggregation rule (2.5), chosen N clients, and any change to splits/metrics/budget (each change requires re-running everything downstream).

## 12. Status tracker (update as you go)

| Gate | Meaning | Status |
|---|---|---|
| G1 | Setup, compute, decisions drafted | ✅ (GPU lab request deferred) |
| G2 | Data frozen: cases, splits, leakage green | ✅ hi-medium-v1 built 2026-11-05 (docs/eda_findings_hi-medium.md s.9), published as a private GitHub Release |
| G2b | EDA verified independently and automated | ✅ `verify_eda.py` (all checks pass) + Airflow DAG `fedshield_eda` |
| G3 | GIN reproduced / gap documented | ☐ |
| G4 | Harness + protocol frozen | ☐ |
| G5 | Federated Transformer evaluated | ☐ |
| G6 | TGN, HGT, autoencoder evaluated | ☐ |
| G7 | Ablations, robustness, failure analysis | ☐ |
| G8 | System layer demo (stretch) | ☐ |
| G9 | Final report + clean-clone reproduction | ☐ |

**Immediate next actions:** (1) GIN baseline reproduction on the lab GPU (Steps 2.1-2.3: data adapter + official Multi-GNN code), (2) evaluation harness (2.4-2.7), (3) Federated Temporal Transformer (3A).
