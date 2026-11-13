# One-time setup on a Windows GPU machine (no admin rights needed if Python is installed for the current user).
# Run from the repository root in PowerShell:
#     powershell -ExecutionPolicy Bypass -File baselines\lab_setup.ps1
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
# RTX 50-series (Blackwell, e.g. 5090) needs PyTorch >= 2.7 built for CUDA 12.8. Older GPUs also run on it.
$Torch = "2.7.0"; $TorchPyg = "2.7.0"; $Cuda = "cu128"

function Run($Exe, [string[]]$Arguments) {
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "command failed ($LASTEXITCODE): $Exe $Arguments" }
}

Write-Host "== GPU"
Run "nvidia-smi" @("--query-gpu=name,memory.total,driver_version", "--format=csv")

$Venv = Join-Path $Root ".venv-gpu"
if (-not (Test-Path $Venv)) {
    # `python` first: with Microsoft Store Python the `py` launcher can be denied access to the Store install ("Access is denied").
    try { & python -m venv $Venv } catch { Write-Host "python -m venv failed: $_" }
    if (-not (Test-Path (Join-Path $Venv "Scripts\python.exe")) -and (Get-Command py -ErrorAction SilentlyContinue)) { & py -3 -m venv $Venv }
    if (-not (Test-Path (Join-Path $Venv "Scripts\python.exe"))) { throw "could not create the virtual environment (is Python 3.10-3.12 installed for this user?)" }
}
$Py = Join-Path $Venv "Scripts\python.exe"
Run $Py @("--version")
Run $Py @("-m", "pip", "install", "--upgrade", "pip")
Run $Py @("-m", "pip", "install", "torch==$Torch", "--index-url", "https://download.pytorch.org/whl/$Cuda")
Run $Py @("-m", "pip", "install", "torch_geometric==2.6.1")
Run $Py @("-m", "pip", "install", "pyg_lib", "torch_scatter", "torch_sparse", "-f", "https://data.pyg.org/whl/torch-$TorchPyg+$Cuda.html")
Run $Py @("-m", "pip", "install", "pandas", "numpy", "scikit-learn", "tqdm", "wandb", "munch", "pyyaml", "psutil", "tabulate", "notebook", "matplotlib")
Run $Py @("-m", "pip", "install", "-e", $Root)
Run $Py @((Join-Path $Root "baselines\smoke_test.py"))
Write-Host "environment ready: $Py"
