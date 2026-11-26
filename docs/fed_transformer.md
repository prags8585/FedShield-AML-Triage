# Federated Temporal Transformer: how to run it

Model and settings: `src/fedshield/models/fed_transformer.py`, `configs/fed_transformer.yaml`. Rules: `docs/protocol.md` (proposed). The data file
`case_sequences_v1.npz` (24 MB, rebuilt by `scripts/make_case_sequences.py`) is in the private release `case-seq-v1`.

## On the lab PC (environment from `docs/gin_seeds345.md`)
1. Download the repository ZIP and, from release `case-seq-v1`, `case_sequences_v1.npz` and `case_sequences_v1.meta.json`.
2. Copy both files into `data\views\` of the new repository folder.
3. If `.venv-gpu` is not in this folder, run `powershell -ExecutionPolicy Bypass -File baselines\lab_setup.ps1`.
4. `powershell -ExecutionPolicy Bypass -File baselines\lab_notebook.ps1`, connect Colab to the local runtime, upload `notebooks\05_fed_transformer_run.ipynb`, set `TOPIC` if wanted, **Run all**.
5. Afterwards keep the executed `.ipynb` and `fed_transformer_results.zip`.

Without the notebook: `python scripts/run_case_baselines.py` then `python scripts/run_fed_transformer.py` (finished runs are skipped).

## Time
About 11 seconds per training round on an Apple M4. Not yet timed on the RTX 4090; expect one to a few hours for 5 settings x 5 seeds.
