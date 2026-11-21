# GIN seeds 3, 4, 5 as a notebook (fresh lab profile, Colab with the lab GPU as local runtime)

`notebooks/04_gin_seeds_3_4_5_run.ipynb` runs the remaining seeds of the 5-seed protocol, **one after another**, 100 epochs each, and keeps code, outputs, charts and an
evidence table (log checksums, exit codes, GPU, checkpoints) in one file. Seeds 1 and 2 (earlier run) are loaded from `results/baselines/gin_100ep_2seeds/` for the 5-seed table.
The training is a hidden background process (`baselines/run_seeds.py`); the notebook only starts and watches it. Optional phone alerts: `baselines/notify_seeds.py` (ntfy.sh).

**Time.** About 36 hours per seed at the earlier speed (21.8 min per epoch), so three seeds need about 110 hours. With 3 days (72 hours) minus the setup, expect **seed 3 to finish and seed 4 to be close or just short**; seed 5 will not finish unless the machine stays available. Seeds that finish are valid results; report the number of finished seeds.
The notebook uses more sampling workers than before (12 train / 10 validation+test for 32 cores, earlier 10 / 6) to try to shorten the epochs; check the first epochs' time in the status table (earlier: 21.8 min) and tell us if it is slower.

## Set up the new profile (about 40 minutes; nothing from the old profile is reused)
Lab rules: work only in a folder with your name on the Desktop, no USB drives, delete the folder when you leave.
1. Log in with the new profile. Open **Command Prompt**. `python --version` should print a version (3.10 to 3.13). If not, install Python 3.12 from the Microsoft Store.
2. In a browser signed in to GitHub, download the repository ZIP (**Code -> Download ZIP**) and, from the release `gin-input-v1`, `formatted_transactions.csv.gz` (or the unpacked `.csv`) and `formatted_transactions.csv.meta.json`.
   Extract the ZIP to `Desktop\karthik\`; put the two data files in `Desktop\karthik\inputs\`.
3. `cd %USERPROFILE%\Desktop\karthik\FedShield-AML-Triage-main`
4. `powershell -ExecutionPolicy Bypass -File baselines\lab_setup.ps1` (creates `.venv-gpu`, installs PyTorch 2.7 + CUDA 12.8, PyG, Jupyter; ends with `environment ready`).
5. Data: if you have the `.gz`: `powershell -ExecutionPolicy Bypass -File baselines\lab_run.ps1 -Stage unpack -InputDir %USERPROFILE%\Desktop\karthik\inputs`.
   If you already have the unpacked `.csv`: `mkdir data\multignn\Medium_HI`, then copy the `.csv` and the `.meta.json` into that folder.

## Connect Colab to the lab GPU
6. `powershell -ExecutionPolicy Bypass -File baselines\lab_notebook.ps1` and **leave that window open**. Copy the `http://127.0.0.1:8888/...?token=...` URL it prints.
7. Chrome -> colab.research.google.com -> **File -> Upload notebook** -> `notebooks\04_gin_seeds_3_4_5_run.ipynb`.
8. Arrow next to **Connect** -> **Connect to local runtime** -> paste the URL -> **Connect** (allow Chrome's local-access prompt).
9. In the first code cell (section 1) put your phone topic between the quotes of `TOPIC = ""` if you want alerts (install the ntfy app and subscribe to the same topic).
10. **Runtime -> Run all.** It checks the GPU and the data, starts the seeds, and refreshes the status every 5 minutes. Lock the screen with Win+L; never sign out.
11. If the page was closed meanwhile: reconnect (restart `lab_notebook.ps1` if the window was closed, new URL) and run from section 6.

## Before you leave
Run the last cell (zip of the run folder), **File -> Download -> .ipynb**, upload both to Drive. Delete your Desktop folder, sign out of GitHub / Colab / Drive in the browser, lock the PC.
Because the old profile is deleted every 7 days, **upload a zip at least once a day** (`lab_run.ps1 -Stage pack -RunName gin_100ep_seeds345` also makes `gin_100ep_seeds345.zip`).
