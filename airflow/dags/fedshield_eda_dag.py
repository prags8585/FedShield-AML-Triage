"""FedShield EDA pipeline as an Airflow DAG.

Automates the whole exploratory analysis of the AMLworld dataset, end to end, and stops at the first failing gate:

    check_raw_files ─┬─ build_interim ────┐
                     └─ ensure_frozen ────┤
                                          ├─► 11 EDA sections (parallel) ─► merge_findings ─► verify_eda ─► load_warehouse ─► warehouse_checks
                                          │                                                                                        │
        report ◄─ render_notebook ◄─ (rebuild_compare | skip_rebuild) ◄─ choose_rebuild ◄──────────────────────────────────────────┘

* `load_warehouse` loads the verified frozen dataset into the DuckDB warehouse (data/warehouse/fedshield.duckdb) and fails on any checksum or row-count mismatch
* `warehouse_checks` runs the demonstration queries (scripts/warehouse_demo.py) against the warehouse, including an integrity query that must return 0

* every step is an existing, individually runnable script in `scripts/`; the DAG only orders them and enforces the gates
* `verify_eda` recomputes the key numbers from the RAW files with separate code and fails the run on any mismatch
* `rebuild_compare` (off by default, ~15 min) rebuilds the frozen dataset and fails unless it is byte-identical
* trigger with config to change behaviour, e.g. `{"rebuild_dataset": true}`
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.models.param import Param
from airflow.operators.bash import BashOperator
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import BranchPythonOperator
from airflow.utils.task_group import TaskGroup
from airflow.utils.trigger_rule import TriggerRule

REPO = Path(os.environ.get("FEDSHIELD_REPO") or Path(__file__).resolve().parents[2])
PY = REPO / ".venv" / "bin" / "python"          # the project environment (the DAG only orchestrates)
DS = "{{ params.dataset }}"
SECTIONS = ["integrity", "quality", "labels", "leakage", "entities", "branches", "regions", "graph", "amounts", "temporal", "scenarios"]


def sh(args: str) -> str:
    return f'cd "{REPO}" && "{PY}" {args}'


def choose_rebuild(**ctx):
    return "rebuild_compare" if ctx["params"].get("rebuild_dataset") else "skip_rebuild"


with DAG(
    dag_id="fedshield_eda",
    description="Automated, verified EDA of the FedShield dataset (AMLworld HI-Medium)",
    doc_md=__doc__,
    start_date=datetime(2026, 11, 1),
    schedule=None,                       # on demand; set e.g. "@weekly" to re-verify the data on a schedule
    catchup=False,
    max_active_runs=1,
    max_active_tasks=2,                  # the EDA is memory-heavy
    default_args={"owner": "fedshield", "retries": 0, "execution_timeout": timedelta(hours=1)},
    params={
        "dataset": Param("HI-Medium", type="string", description="AMLworld dataset name"),
        "version": Param("hi-medium-v1", type="string", description="frozen dataset version / release tag"),
        "rebuild_dataset": Param(False, type="boolean", description="also rebuild the frozen dataset and require it to be byte-identical (~15 min)"),
    },
    tags=["fedshield", "eda", "data-quality"],
) as dag:
    check_raw = BashOperator(task_id="check_raw_files", bash_command=sh(f"scripts/pipeline_checks.py raw --dataset {DS}"))
    build_interim = BashOperator(task_id="build_interim", bash_command=sh(f"scripts/build_data.py --dataset {DS}"))
    ensure_frozen = BashOperator(task_id="ensure_frozen_dataset", bash_command=sh("scripts/fetch_data.py --version {{ params.version }}"))

    with TaskGroup("eda_sections") as eda:
        section_tasks = [BashOperator(task_id=s, pool="eda_pool", bash_command=sh(f"scripts/run_eda.py --dataset {DS} {s}")) for s in SECTIONS]

    merge = BashOperator(task_id="merge_findings", bash_command=sh(f"scripts/run_eda.py --dataset {DS} --merge-only"))
    verify = BashOperator(task_id="verify_eda", bash_command=sh(f"scripts/verify_eda.py --dataset {DS}"))
    load_wh = BashOperator(task_id="load_warehouse", bash_command=sh("scripts/build_warehouse.py --version {{ params.version }}"))
    wh_checks = BashOperator(task_id="warehouse_checks", bash_command=sh("scripts/warehouse_demo.py"))
    branch = BranchPythonOperator(task_id="choose_rebuild", python_callable=choose_rebuild)
    rebuild = BashOperator(task_id="rebuild_compare", bash_command=sh(f"scripts/pipeline_checks.py rebuild-compare --dataset {DS}"),
                           execution_timeout=timedelta(hours=2))
    skip = EmptyOperator(task_id="skip_rebuild")
    notebook = BashOperator(task_id="render_notebook", bash_command=sh("scripts/render_notebook.py"), trigger_rule=TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS)
    report = BashOperator(task_id="report", bash_command=sh(f"scripts/pipeline_checks.py report --dataset {DS}"))

    check_raw >> [build_interim, ensure_frozen] >> eda
    eda >> merge >> verify >> load_wh >> wh_checks >> branch >> [rebuild, skip] >> notebook >> report
