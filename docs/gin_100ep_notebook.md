# 100-epoch GIN run as a notebook (Colab with the lab GPU as local runtime)

`notebooks/03_gin_100epoch_run.ipynb` launches, monitors and reports the 100-epoch GIN baseline (seed 1, AML HI-Medium) in one place:
environment check, data check, hyperparameters, launch, live learning curve, result against the published 42.20 ± 0.44, comparison with the
25-epoch run, backup. The training itself is a **hidden background process**, not a notebook cell, so closing the browser or the notebook does not stop it.

Already saved separately: the 25-epoch run (RTX 5090, seed 1): `results/baselines/gin_25ep_seed1/` (log, metrics, checkpoint of the best-validation epoch,
learning curve, tables). Best validation epoch 20: validation F1 40.04 %, test F1 36.94 %.

## What happened to the first 100-epoch attempt
It died after one epoch with `DataLoader worker exited unexpectedly` and `program aborting due to window-CLOSE event`: Windows closed the console
window that held the process (the `Start-Process -WindowStyle Minimized` window). Both launchers now start the run with no window at all
(`lab_run.ps1`: `-WindowStyle Hidden`; the notebook: `CREATE_NO_WINDOW`). A restart, sign-out or shutdown of the PC still stops a run.

## Set up on the lab PC (RTX 4090, 24 GB; Windows; about 40 minutes the first time)
Follow the lab guide's rules: work only in a folder with your name on the Desktop, no USB drives, delete the folder when you leave.
1. Log in (`.\username`). Open **Command Prompt**. Check `python --version`. If it is missing, install **Python 3.12 from the Microsoft Store**.
2. In a browser signed in to GitHub: download the repository ZIP and, from the release `gin-input-v1`, `formatted_transactions.csv.gz` and `formatted_transactions.csv.meta.json`. Extract the ZIP to `Desktop\<yourname>\`; put the two files in `Desktop\<yourname>\input\`.
3. `cd %USERPROFILE%\Desktop\<yourname>\FedShield-AML-Triage-main`
4. `powershell -ExecutionPolicy Bypass -File baselines\lab_setup.ps1` (installs PyTorch 2.7 + CUDA 12.8, PyG, Jupyter; ends with `environment ready`).
5. `powershell -ExecutionPolicy Bypass -File baselines\lab_run.ps1 -Stage unpack -InputDir %USERPROFILE%\Desktop\<yourname>\input`
   (unpacks the 1.9 GB input and checks its SHA-256).

## Connect Colab to the lab GPU
6. `powershell -ExecutionPolicy Bypass -File baselines\lab_notebook.ps1` and **leave that window open**. Copy the `http://127.0.0.1:8888/...?token=...` URL it prints.
7. In Chrome: colab.research.google.com -> **File -> Upload notebook** -> `notebooks\03_gin_100epoch_run.ipynb` from the repository folder.
8. Top right: arrow next to **Connect** -> **Connect to local runtime** -> paste the URL -> **Connect**. (If Chrome asks to allow access to local devices/network, allow it.)
9. **Runtime -> Run all.** The notebook checks the GPU, checks the data, starts the run, and then refreshes the learning curve every 5 minutes until the run ends;
   the result cells run by themselves afterwards. If the page was closed meanwhile, reopen it, reconnect, and run from section 6.
   No Colab fallback needed? Open `http://127.0.0.1:8888/...` (the same URL) directly in the browser instead and open the notebook there.

Notes: this uses Jupyter's documented local-runtime flags (`allow_origin` for colab.research.google.com); the server settings were tested on a Mac,
the Colab connection itself is untested here. The server only listens on this PC.

## Speed and time
Training is limited by CPU neighbour sampling, not by the GPU. The notebook picks sampling workers from the core count (one third of the cores for training,
one fifth for validation/test, capped at 12 and 6). On the 5090 PC, 8 + 2 workers gave 16.3 min per epoch (7 min training + 9 min evaluation),
so 100 epochs would take about 27 hours; more evaluation workers should help. Expect roughly 14 to 22 min per epoch on this PC
(23 to 37 hours): the notebook shows the measured time and the estimated finish after the second epoch. GPU memory peaked at 15.5 GB reserved on the 5090, so 24 GB should be enough (unmeasured on this card).

## When you are done (or must leave)
- Run the last cell (zip of the run folder), **File -> Download -> .ipynb** (keeps all outputs) and upload the zip to Drive. Everything the notebook shows is also in `results/runs/gin_100ep/seed_1/train.log`.
- To stop the run on purpose: uncomment and run `stop_run()` at the end of the notebook.
- Delete your Desktop folder, sign out of GitHub / Colab / Drive in the browser, lock the PC (Win+L).

## A second seed, started automatically (unattended weekend)
`baselines/chain_seed.py` waits for seed 1 to end (finished, or its process gone), then starts seed 2 in `results/runs/gin_100ep/seed_2/` with the same settings
(sampling workers copied from seed 1). Seed 1's files are never touched. It also sends the phone alerts for seed 2 (every 3 epochs, finish, stop).
Check first (changes nothing): `.venv-gpu\Scripts\python.exe baselines\chain_seed.py --seed 2 --dry-run`
Start (hidden, returns at once): `.venv-gpu\Scripts\python.exe baselines\chain_seed.py --seed 2 --topic <topic> --detach`
Its log: `results\runs\gin_100ep\chain_seed2.log`. A restart or sign-out of the PC stops everything, the chain included.
Seed 2 needs about 33 hours at 20 min per epoch. After both seeds: `lab_run.ps1 -Stage aggregate -RunName gin_100ep` and section 9 of the notebook compare them.
