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

## Data (not in Git)
IBM AMLworld files live outside the repo (default `../IBM Dataset`). Override with:
```bash
export FEDSHIELD_RAW_DIR="/path/to/IBM Dataset"
```
Checksums and row counts are recorded in `manifests/`.

## Layout
`configs/` YAML configs | `src/fedshield/` package | `scripts/` entry points | `tests/` |
`docs/` decisions, data card, protocol | `results/` run outputs | `notebooks/` exploration only.
