#!/usr/bin/env bash
# One-time setup of a local Airflow in its own Python 3.12 environment (Airflow does not support Python 3.13).
# Usage: bash airflow/setup.sh           (override the interpreter with PYTHON=/path/to/python3.12)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${PYTHON:-/opt/homebrew/bin/python3.12}"
AFV="${AIRFLOW_VERSION:-2.10.5}"
[ -d "$ROOT/.venv-airflow" ] || "$PYTHON" -m venv "$ROOT/.venv-airflow"
PYV="$("$ROOT/.venv-airflow/bin/python" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
"$ROOT/.venv-airflow/bin/pip" install -q --upgrade pip
"$ROOT/.venv-airflow/bin/pip" install "apache-airflow==${AFV}" \
  --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-${AFV}/constraints-${PYV}.txt"
# shellcheck disable=SC1091
source "$ROOT/airflow/env.sh"
airflow db migrate
airflow pools set eda_pool 2 "EDA sections (memory-heavy: at most 2 at a time)"
echo "Airflow ${AFV} is ready. Next: source airflow/env.sh && airflow dags test fedshield_eda 2026-01-01"
