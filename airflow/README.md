# Automated EDA with Airflow

The DAG `fedshield_eda` ([airflow/dags/fedshield_eda_dag.py](dags/fedshield_eda_dag.py)) automates the whole exploratory analysis of the
AMLworld HI-Medium dataset. It does not contain any analysis code: it orders the project's existing scripts, runs the independent
checks, and **stops at the first failing gate**.

```
check_raw_files ─┬─ build_interim ────┐
                 └─ ensure_frozen ────┤
                                      ├─► 11 EDA sections ─► merge_findings ─► verify_eda ─► load_warehouse ─► warehouse_checks
                                      │                                                                              │
    report ◄─ render_notebook ◄─ (rebuild_compare | skip_rebuild) ◄─ choose_rebuild ◄──────────────────────────────────┘
```

| Task | What it does | Gate (fails the run if...) |
|---|---|---|
| `check_raw_files` | SHA-256 of the three raw IBM files | a file does not match `manifests/HI-Medium_manifest.json` |
| `build_interim` | clean to Parquet (31.9M rows), parse and link the schemes | any row is lost, or a scheme line does not match exactly one transaction |
| `ensure_frozen_dataset` | download and verify the frozen dataset if it is not present | a checksum mismatches |
| `eda_sections.*` | the 11 EDA sections (integrity, quality, labels, leakage, entities, branches, regions, graph, amounts, temporal, scenarios), at most 2 at a time | a section errors |
| `merge_findings` | combine the section outputs into `findings.json` | - |
| `verify_eda` | recompute 96 key numbers **from the raw files** with separate code and compare | any number differs |
| `load_warehouse` | load the verified frozen dataset into the DuckDB warehouse (`data/warehouse/fedshield.duckdb`: 6 tables, 3 views, audit table) | a source checksum or row count differs from the manifest |
| `warehouse_checks` | run the 7 demonstration queries (`scripts/warehouse_demo.py`) | the integrity query (transfers in cases of two splits) is not 0 |
| `choose_rebuild` / `rebuild_compare` | optional: rebuild the frozen dataset and compare checksums (~15 min) | the rebuild is not byte-identical |
| `render_notebook` | build and execute the 18-chart walkthrough notebook and its HTML copy | any cell errors, or a chart is missing |
| `report` | one-page summary in `results/eda/HI-Medium/pipeline_report.json` | verification or build checks failed |

## One-time setup
Airflow needs Python 3.12 (the project itself uses 3.13), so it lives in its own environment next to the project one.

```bash
bash airflow/setup.sh
```

This creates `.venv-airflow/`, installs Airflow 2.10.5 with its official constraints, creates the local metadata database
under `airflow/home/` and the pool `eda_pool` (2 slots). The project environment (`.venv/`) must also exist (see the main README).
Both are git-ignored.

## Run it
In the terminal (runs the whole DAG once, one task at a time, and prints every task's output):

```bash
source airflow/env.sh && airflow dags test fedshield_eda 2026-01-01
```

Rebuild and compare the frozen dataset too (about 15 minutes more):

```bash
source airflow/env.sh && airflow dags test fedshield_eda 2026-01-01 --conf '{"rebuild_dataset": true}'
```

With the web UI (graph view, task logs, run history), at http://localhost:8080:

```bash
source airflow/env.sh && airflow standalone
```

`standalone` prints the admin login on first start (it is also stored in `airflow/home/`). Open the DAG `fedshield_eda`, press
**Trigger DAG**, and watch the **Graph** view turn green. To re-verify on a schedule, change `schedule=None` in the DAG file
to `"@weekly"`.

## Notes
- Tasks run one at a time with the default local database (SQLite); the DAG is written so the 11 sections *could* run in parallel
  (each section writes its own findings file and the merge is locked) once Airflow is moved to Postgres with the LocalExecutor.
- The EDA needs about 10 GB of memory at its peak (the graph and shortcut sections), which is why the pool is limited to 2 slots.
- Every step is also a normal script, so you can run any of them alone, e.g. `python scripts/run_eda.py --dataset HI-Medium graph`
  or `python scripts/verify_eda.py`.
- Docker is not required. A Docker deployment would need a custom image with the project dependencies and at least 12 GB of memory
  for the containers.
