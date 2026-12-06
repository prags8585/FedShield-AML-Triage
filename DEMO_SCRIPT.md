# FedShield: 15-minute live code walkthrough (speaker script)

Audience: the TA. Topics: EDA analysis, Airflow automation, model (GIN baseline) training.
Style: simple words, say it as written or paraphrase. Times add up to 15:00.

All paths are inside the repo folder `Fedshield_Project/Project`. Open it in an editor (left side) and a terminal (right side) before you start.

---

## Before the demo (do this 10 minutes earlier, not live)

1. Start Airflow and leave it running (UI at http://localhost:8080, sign in as `admin`, password in `airflow/home/standalone_admin_password.txt`; type it yourself):
   ```bash
   cd Fedshield_Project/Project && source airflow/env.sh && airflow standalone
   ```
2. In the Airflow UI, open the DAG `fedshield_eda` and check that a past run is green. If you want a fresh run, trigger it now and let it finish (about 4 minutes). Do not trigger it for the first time during the demo.
3. Open these tabs/files so you only have to click:
   - `notebooks/02_hi-medium_eda_walkthrough.ipynb` in VS Code (or Jupyter). It is already executed, so every chart and table is saved in it. **Do not click Run All and do not run any cell**: it needs the full frozen dataset and would take long or overwrite the saved outputs. Just scroll. Open the Outline panel (VS Code: Explorer > Outline) so you can jump between the numbered sections.
   - `airflow/dags/fedshield_eda_dag.py`
   - `results/warehouse/demo_queries.md`
   - `docs/gin_repro.md`
   - `results/runs/gin_repro/seed_1/train.log` and `metrics.json`
   - `docs/wb2/figures/fig_gin_curve.png`
   - Backup only (not shown live): `docs/eda_findings_hi-medium.md`, `docs/decisions.md`
4. Do **not** run the model training or the dataset build live. Training takes about 16 minutes per epoch on the lab GPU, and the dataset build takes a long time. You show their saved logs instead. Say so openly.
5. Have a plan B: if Airflow will not open, show `docs/wb2/figures/airflow_1_dags.png`, `airflow_2_grid.png`, `airflow_3_graph.png`, `airflow_4_log.png`.

---

## Files to showcase (in order)

| # | Show | Why |
|---|---|---|
| 1-5 | `notebooks/02_hi-medium_eda_walkthrough.ipynb`: the executed cells listed in Part 1 below | The whole EDA story: raw data, cleaning, findings, design decisions, leakage checks |
| 6 | `airflow/dags/fedshield_eda_dag.py` (lines 36-83) | The pipeline in code |
| 7 | Airflow UI: Graph view, Grid view, one task log | The pipeline running |
| 8 | `scripts/build_warehouse.py` and `results/warehouse/demo_queries.md` | The warehouse and its audit |
| 9 | `docs/gin_repro.md` | The baseline method |
| 10 | `scripts/make_multignn_input.py`, `baselines/run_gin.py`, `baselines/fast_loader.py` | How the baseline was built and sped up |
| 11 | `results/runs/gin_repro/seed_1/train.log` and `metrics.json` | The actual training record |
| 12 | `docs/wb2/figures/fig_gin_curve.png` | The learning curve |

---

## The script

### 0:00 to 1:30 | Opening (what and why)

"Hi, we are Group 5. Our project is FedShield: federated anti-money-laundering triage. Banks cannot share raw customer transactions, but laundering often only shows up when you combine what several branches see. So we train a model where each branch learns locally and only shares model updates, and the model ranks suspicious cases for a human analyst.

Today I will show three things, in this order: first, how we explored and cleaned the data. Second, how we automated that with Airflow. Third, how we trained our first baseline model, and where it stands. I will show real code and real outputs, and I will tell you clearly what is finished and what is not."

### 1:30 to 5:30 | Part 1: EDA, walking through the executed notebook (4 minutes)

Open `notebooks/02_hi-medium_eda_walkthrough.ipynb`. Everything is already run, so scroll from cell to cell. The cells are shown below by section heading and by the execution number `[n]` in the left margin. About 9 cells, 25 seconds each. Skip the markdown text between them; just read the one sentence in the script.

| Time | Notebook section | Cell to show |
|---|---|---|
| 1:30 | 1. The raw data | `[2]` the three files table |
| 1:55 | 2. Cleaning and integrity | `[5]` integrity table, then `[7]` bank-code problem |
| 2:35 | 3. Class imbalance | `[9]` chart |
| 3:00 | 5. Fraud over time | `[11]` daily chart |
| 3:30 | 7. Labels vs schemes | `[16]` chart |
| 3:50 | 8. The laundering schemes | `[18]` account-reuse chart |
| 4:15 | 10. Banks and branches | `[21]` random vs region chart |
| 4:45 | 13. Leakage checks | `[28]` table, then `[29]` audit chart |
| 5:10 | 14. Decisions and limits | the decisions table (last markdown cell), as the wrap-up |

**[1:30] Section 1, cell `[2]`: the raw files (25 s)**
"This notebook is the executed EDA, so these are real outputs. We use one dataset only: IBM AMLworld HI-Medium, a simulated bank world, so the laundering labels are known exactly. This table is the three raw files with their size, line count and a SHA-256 fingerprint: about 3 GB of transactions, 31.9 million rows, the accounts, and a patterns file that is the answer key of planted laundering schemes. The fingerprints mean nobody can change the raw data without us noticing."

**[1:55] Section 2, cell `[5]`: integrity, then cell `[7]`: first data problem (40 s)**
"This is the integrity check. 31,898,238 transactions in, the same number out, so we drop nothing. Zero bad timestamps, amounts or labels. 35,230 are laundering, which is 0.110%, matching the paper.
Two real problems turned up. This next cell shows the first: the same bank appears under two codes, like '0011' and '011'. Joining on the raw code would split one bank in two, so we add a clean bank id and always use it. The second one is just below: 24 account numbers exist under two banks, so an account is always identified by bank plus number."

**[2:35] Section 3, cell `[9]`: class imbalance (25 s)**
"This chart shows how rare laundering is: about one transaction in a thousand. Predicting 'normal' for everything would be 99.9% accurate, so we never use accuracy. We use F1 on the laundering class, AUPRC, and precision at a review budget. Also notice the three groups: normal, laundering inside a planted scheme, and isolated laundering with no scheme."

**[3:00] Section 5, cell `[11]`: the time artifact (30 s)**
"This is the most important trap we found. The top chart is transactions per day: normal traffic is millions a day, then disappears after September 16, while the laundering schemes keep finishing. In the last days almost everything left is laundering, 58%. A model that sees the date could cheat by learning 'late in the month means laundering'. So rule R4: no absolute-time features in our models."

**[3:30] Section 7, cell `[16]`: label gap (20 s)**
"35,230 rows are labelled laundering, but the schemes file only explains 22,743. This chart splits them by payment format. All scheme rows are ACH, and the other 12,487 are isolated rows with no pattern behind them. So we build our cases only from schemes and keep the isolated rows for transaction-level checks."

**[3:50] Section 8, cell `[18]`: account reuse (25 s)**
"Schemes are not independent: some accounts are reused by many schemes. The chart shows 1,129 independent groups, and the largest group holds 449 schemes, 16% of all. If we split randomly, the same accounts would appear in train and test, which is leakage. So whole connected groups go to train, validation or test together."

**[4:15] Section 10, cell `[21]`: pseudo-branches (30 s)**
"Our data has banks but no branches, and federated learning needs separate parties. We compared two ways to make three branches. Random groups, on the left, were rejected: laundering crosses branches only 1.1 times more than normal traffic. Region groups from the country in the bank's name, US, Europe and Rest of World, on the right, were chosen: laundering crosses 3.6 times more. So the cross-branch idea means something. The branches are simulated, and we say so."

**[4:45] Section 13, cells `[28]` and `[29]`: leakage checks (25 s)**
"Here are the automatic leakage checks that run when the dataset is built, and the build stops if any hard check fails. 11 hard checks, all PASS: for example each scheme group sits in exactly one split, and no account of a positive case is shared across splits. The next chart is an honesty check: a model that sees only the shape of a case, no behaviour, already scores about 64 times chance. So our real models must beat that shape baseline, or they have shown nothing."

**[5:10] Section 14: wrap-up (20 s, then move on)**
"The last section of the notebook lists every decision the EDA settled and the limits. The result is a frozen dataset, hi-medium-v1: 1,636 train, 546 validation and 539 test positive cases, rebuilt byte-for-byte identical each time. Now, this analysis used to be scripts run by hand. Let me show how we automated all of it with Airflow."

If you run long, drop cell `[16]` (label gap) first, then the second half of the leakage line.
Optional if the TA asks about structuring: section 6, cell `[14]`: laundering is enriched on both sides of $10,000 (3.7% just below, 3.3% just above), so there is no bunching under the limit. We call the fan-in and fan-out schemes structuring-like, as a proxy.

### 5:30 to 10:00 | Part 2: Airflow automation (4.5 minutes)

**(Show `fedshield_eda_dag.py` lines 36-83, 1 min 15 s)**
"Before Airflow, the EDA was scripts we ran by hand. If the data or code changes, someone must remember to rerun everything and compare. Airflow turns it into one pipeline that runs in a fixed order and stops loudly if anything is wrong.
Read the last lines of the file: first, check the raw files and their checksums. Then clean the data and confirm the frozen dataset is intact. Then 11 EDA sections run, one section per task (they could run side by side, but our executor runs one task at a time): integrity, quality, labels, leakage, entities, branches, regions, graph, amounts, temporal, scenarios. Then we merge the findings. Then a verify step recomputes the key numbers with separate code and compares them. Then the data loads into a warehouse, the warehouse is checked, and finally the notebook and a report are regenerated. 23 tasks in total."

**(Switch to the Airflow UI: Graph view, 1 min 15 s)**
"This is the same pipeline in the Airflow UI. Green means success. The 11 boxes in the middle are independent of each other; on our setup they run one after another. The one grey box, 'skip rebuild', is skipped on purpose: the full rebuild-and-compare is optional because it is slow. In our run, 22 tasks succeeded, 1 was skipped, and the whole thing takes under 4 minutes."

**(Grid view, then click one task and show its log, 45 s)**
"The grid shows every run over time and how long each task took. If I click one task, I get its log. For example, `verify_eda`: it prints each number it rechecked. If any number differed, the task would turn red and everything after it would not run."

**(Show `results/warehouse/demo_queries.md`, 1 min 15 s)**
"The pipeline also loads the data into a small warehouse. It is a single DuckDB file with fact tables for transactions and cases, dimension tables for accounts, banks and schemes, and an audit table. Query 1 is the audit: for every table it compares the checksum and the row count with our manifest, and the load fails if any differs. For example, 31,898,238 transactions expected and 31,898,238 loaded. The other queries show laundering by split, by branch, and by scheme type."

**(One honest line, 15 s)**
"Two limits to state clearly: the DAG verifies and re-analyses the frozen dataset, but it does not yet build a new version from new raw data; that build is a separate script, `build_v1.py`, run once. And Airflow here runs in standalone mode on SQLite, which is fine for a demo, not production."

### 10:00 to 14:00 | Part 3: Model training, GIN baseline (4 minutes)

**(Show `docs/gin_repro.md` top, 45 s)**
"A baseline is the published method we must match before claiming our own is better. We chose the GIN from the IBM paper, a graph neural network where accounts are nodes and transfers are edges, and it classifies each transfer as laundering or not. The paper reports 42.2% F1 on our dataset. F1 on the laundering class is used because accuracy is useless when only 0.11% are positive."

**(Show `scripts/make_multignn_input.py`, 45 s)**
"We used the authors' code completely unmodified. Our job was to feed it exactly the file format it expects. This script converts our frozen data into that format. To prove it is right, `verify_adapter.py` ran the official script on 300,000 real rows and compared every value in 10 columns: zero mismatches."

**(Show `baselines/fast_loader.py` and the first line of `train.log`, 45 s)**
"The first problem was speed. The official loader picks neighbours on one CPU core while the GPU sits idle, about 23 minutes per epoch. We added parallel worker processes for that step only, so the algorithm and settings are the same. That brought it to about 16 minutes per epoch. The first line of the log shows 8 training workers and 2 evaluation workers. Training ran on the lab PC with an RTX 5090, and our script refuses to start unless the GPU is really used."

**(Show `metrics.json` and `fig_gin_curve.png`, 1 min 30 s)**
"Here are the results. We ran seed 1 for 25 epochs, a quarter of the paper's 100. F1 climbs from zero to about 0.35 within five epochs, then keeps improving slowly. The best validation F1 was 0.40 at epoch 20 (index 19 in the log), and the test F1 at that epoch is **0.369, so 36.9%**, against the paper's 42.2.
I want to be honest about what this means: it is one seed and one quarter of the training, the curve was still rising when we stopped, and the test score bounces by several points from epoch to epoch. So it is a checkpoint, not a finished reproduction. We are not claiming we matched the paper."

### 14:00 to 15:00 | Closing: what is next

"Next steps for the rest of 298A. One: finish the baseline, 100 epochs and five seeds, and report the mean and spread against 42.2. We are checking how much lab time that needs, because one 100-epoch seed is about 27 hours. Two: build our own model, the Federated Temporal Transformer, where the three branches train locally with FedAvg, compared against local-only and centralized training. Three: a first simple dashboard that shows ranked cases for an analyst. Everything is on GitHub in the repo, and the dataset is frozen with checksums, so every result can be reproduced. Thank you, happy to take questions."

---

## Likely TA questions and short answers

| Question | Answer |
|---|---|
| Why is your F1 lower than the paper's? | One seed, 25 of 100 epochs, curve still rising, and noisy epoch to epoch. We will report the 100-epoch, 5-seed mean. If it is still low, we tune on validation only (never on test), as the paper does. |
| Are the branches real? | No. They are simulated from bank names; we say this openly. Region groups were chosen because cross-branch laundering is 3.6x more likely than normal, so the federated setting is meaningful. |
| Could the model cheat? | We checked: no single column gives the answer away (largest is payment format, 6.5x chance); we ban absolute time; we run 11 leakage checks. A shape-only classifier already scores 0.636 AUPRC, so our models must beat that to show behavioural value. |
| Why not run training live? | 16 minutes per epoch on the lab GPU, and the lab PC is separate; we show the saved log and metrics. |
| Does Airflow build the dataset? | Not yet. It verifies and re-analyses the frozen one and loads the warehouse. A build task is a planned add-on. |
| Is the warehouse production grade? | No, it is a single DuckDB file used for audited loading and demo queries. |
| Is there any data privacy handling? | Account ids are replaced by salted SHA-256 tokens; models see only tokens or indexes. |
| What if the data changes? | Checksums fail in `check_raw_files` or the load audit, and the DAG stops. |

## If something goes wrong
- Airflow UI will not load: show the four screenshots in `docs/wb2/figures/airflow_*.png`.
- A task shows red or is stuck: say "this is the pipeline doing its job", show its log, then use the screenshots.
- Asked to run the model: show `train.log` (first 12 lines and the last epochs) and `metrics.json`; explain the lab PC is separate.
