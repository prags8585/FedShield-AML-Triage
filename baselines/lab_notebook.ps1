# Start a Jupyter server that Google Colab (or any browser) can use as a LOCAL RUNTIME on this machine's GPU.
# Run from anywhere:   powershell -ExecutionPolicy Bypass -File baselines\lab_notebook.ps1
# Keep this window OPEN while you work in the notebook. (The training itself is a separate hidden process and does not depend on it.)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Py = Join-Path $Root ".venv-gpu\Scripts\python.exe"
if (-not (Test-Path $Py)) { throw "no .venv-gpu: run baselines\lab_setup.ps1 first" }
Set-Location $Root          # the notebook finds the repository from this folder
Write-Host "Starting Jupyter in $Root"
Write-Host "In Colab: Connect (arrow) -> Connect to local runtime -> paste the http://127.0.0.1:8888/... URL printed below -> Connect"
# Both option families are given because Jupyter 6 reads NotebookApp.* and Jupyter 7 reads ServerApp.*
& $Py -m notebook --no-browser --port=8888 `
    --ServerApp.port_retries=0 --ServerApp.allow_origin="https://colab.research.google.com" --ServerApp.allow_credentials=True `
    --NotebookApp.port_retries=0 --NotebookApp.allow_origin="https://colab.research.google.com" --NotebookApp.allow_credentials=True
