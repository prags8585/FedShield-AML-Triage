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

## Unattended queue (main run + three studies)
Start `notebooks/06_fed_queue_run.ipynb` (same server and data; set `TOPIC`, Run all). `scripts/fed_queue.py` runs, as one hidden background job:
main run (waits for notebook 05 if it is still going, then fills in whatever is missing); a GIN-style **graph model on the same case graphs**
(`models/case_graph.py`, not the paper's GIN); retraining **without** amounts, account structure, branch flags or time gaps; **federated settings**
(3 and 5 local epochs, three FedProx strengths) and **unequal branches** (`--skew type`: each branch trains on its own share of scheme types;
`--skew label`: two branches keep 10 % of their positives). 160 runs, 5 seeds each; roughly one to two days (estimated from the Mac, not timed on the 4090).
The same settings (learning rate, positive weight) are used for every experiment; they were chosen for the centralized Transformer only.
Results: `results/runs/all_experiments.md`, and `results/fed_all_results.zip` is rewritten after every step.
