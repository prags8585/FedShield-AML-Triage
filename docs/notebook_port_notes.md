# Porting plan: `notebooks/FedShield_EDA_Pipeline.ipynb` -> `src/fedshield/data/`

The notebook (run on Colab, HI-Small) is the spec. Port logic, do not re-derive it.

| Notebook section | Becomes | Phase step |
|---|---|---|
| 1. Data extraction + SHA-256 manifest | `data/ingest.py`, `manifests/data_manifest.json` | 1.1 |
| 2. Schema (repeated `Account` header -> sender/receiver) | `data/clean.py` (schema check) | 1.2 |
| 3-4. Chunked clean (100k rows) -> Parquet; text IDs; validity flags | `data/clean.py` | 1.2 |
| 4. Duplicate audit, accounts linkage audit | `data/clean.py`, `data/accounts.py` | 1.3 |
| 5. Patterns parser (BEGIN/END, type, linkage to txns) | `data/patterns.py` | 1.4 |
| 6-8. Overview stats, per-format/currency rates, USD amount distributions | `scripts/make_data_stats.py` | 1.5 |

Target numbers the scripts must reproduce (acceptance test): 5,078,345 rows; 5,177 laundering;
518,581 accounts (515,088 used, 0 unmatched); 370 scenarios; 3,209 pattern lines each matching exactly 1 transaction.
