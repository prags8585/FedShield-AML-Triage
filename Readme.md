# FedShield: Federated AML Triage for Cross-Branch Structuring

SJSU MSDA capstone (DATA 298A/B), Group 5. A privacy-conscious federated-learning benchmark that
ranks possible cross-branch laundering cases for human analyst review. Decision support only;
no filing or disposition is automated.

**Start here:** [`main.md`](main.md) holds the full plan, architecture, definitions and gates.
Decisions live in [`docs/decisions.md`](docs/decisions.md).

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
pytest
```

## Team workflow
See [CONTRIBUTING.md](CONTRIBUTING.md): branch, open a PR, one review, merge. Never push to `main` directly.

## Data (not in Git; hosted as GitHub Release assets)
The frozen dataset `hi-medium-v1` is attached to the GitHub Release of the same name. Fetch and verify it with:
```bash
python scripts/fetch_data.py          # add --raw for the original IBM files (the repo is private: run `gh auth login` first and ask the owner for collaborator access)
```
To rebuild it from the raw files instead:
IBM AMLworld files live outside the repo (default `../IBM Dataset`). Override with:
```bash
export FEDSHIELD_RAW_DIR="/path/to/IBM Dataset"
```
Checksums and row counts are recorded in `manifests/`.

## Layout
`configs/` YAML configs | `src/fedshield/` package | `scripts/` entry points | `tests/` |
`docs/` decisions, EDA findings, protocol | `results/` run outputs | `notebooks/` exploration only.

## EDA walkthrough (for review)
[`notebooks/02_hi-medium_eda_walkthrough.ipynb`](notebooks/02_hi-medium_eda_walkthrough.ipynb) is a cell-by-cell tour of the HI-Medium EDA
(18 charts, each section: what we check, evidence, decision). A standalone copy is in `notebooks/02_hi-medium_eda_walkthrough.html`.
It reads the frozen dataset and saved EDA outputs, so it runs in seconds.

## Automated, verified EDA
The whole EDA is one command per step and also an Airflow DAG (`fedshield_eda`, see [airflow/README.md](airflow/README.md)):

```bash
python scripts/build_data.py --dataset HI-Medium    # clean raw -> Parquet, parse and link the schemes
python scripts/run_eda.py --dataset HI-Medium       # 11 EDA sections -> results/eda/HI-Medium/
python scripts/verify_eda.py --dataset HI-Medium    # recompute the key numbers from the RAW files; must pass (docs/eda_verification.md)
python scripts/render_notebook.py                   # executed walkthrough notebook + HTML
```

