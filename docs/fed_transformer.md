# Federated Temporal Transformer: how to run it

Model and settings: `src/fedshield/models/fed_transformer.py`, `configs/fed_transformer.yaml`. Rules: `docs/protocol.md` (proposed). The data file
`case_sequences_v1.npz` (24 MB, rebuilt by `scripts/make_case_sequences.py`) is in the private release `case-seq-v1`.

## On the lab PC
1. Download the repository ZIP and extract it **over the existing folder** (replace files), so `.venv-gpu` and earlier results stay. With no earlier folder, extract it and run `powershell -ExecutionPolicy Bypass -File baselines\lab_setup.ps1` (about 30 minutes).
2. From release `case-seq-v1` download `case_sequences_v1.npz` and `case_sequences_v1.meta.json` and copy both into `data\views\`.
3. `powershell -ExecutionPolicy Bypass -File baselines\lab_notebook.ps1` (leave the window open), connect Colab to the local runtime, upload `notebooks\05_fed_transformer_run.ipynb`.
4. Put the ntfy topic into `TOPIC`, then **Runtime -> Run all**. Training runs in a hidden background process (`scripts/fed_launcher.py`) with an alert after every finished run (25 runs; change `ALERT_EVERY`), one when all are done, and a STOPPED alert if it fails. Lock the screen; do not sign out.
5. Afterwards run all cells again if the page disconnected (nothing retrains), then keep the executed `.ipynb` and `fed_transformer_results.zip`.

An alert cannot be sent if the PC restarts or the session is signed out: if alerts go quiet for an hour before "ALL DONE", check the PC. Running the notebook again continues with the unfinished runs.

Without the notebook: `python scripts/fed_launcher.py --topic <topic>`.

## Time
About 12 seconds per round on an Apple M4 (one-round check of all five settings). Not yet timed on the RTX 4090; expect a few hours at most for 5 settings x 5 seeds.
