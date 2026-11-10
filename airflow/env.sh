# Source this file before using Airflow:   source airflow/env.sh
_here="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
export FEDSHIELD_REPO="$(cd "$_here/.." && pwd)"
export AIRFLOW_HOME="$FEDSHIELD_REPO/airflow/home"                 # metadata DB + logs (git-ignored)
export AIRFLOW__CORE__DAGS_FOLDER="$FEDSHIELD_REPO/airflow/dags"   # the DAG lives in the repo
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export AIRFLOW__CORE__DAGBAG_IMPORT_TIMEOUT=60
export AIRFLOW__SCHEDULER__ENABLE_HEALTH_CHECK=False
export NO_PROXY="*"                                                 # macOS: avoids a fork crash in some networking libraries
export PATH="$FEDSHIELD_REPO/.venv-airflow/bin:$PATH"
