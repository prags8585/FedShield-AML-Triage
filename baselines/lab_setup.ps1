# One-time setup on a Windows GPU machine (no admin rights needed if Python is installed for the current user).
# Run from the repository root in PowerShell:
#     powershell -ExecutionPolicy Bypass -File baselines\lab_setup.ps1
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Torch = "2.3.1"; $TorchPyg = "2.3.0"; $Cuda = "cu121"

function Run($Exe, [string[]]$Arguments) {
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "command failed ($LASTEXITCODE): $Exe $Arguments" }
}

Write-Host "== GPU"
Run "nvidia-smi" @("--query-gpu=name,memory.total,driver_version", "--format=csv")

$Venv = Join-Path $Root ".venv-gpu"
if (-not (Test-Path $Venv)) {
    if (Get-Command py -ErrorAction SilentlyContinue) { Run "py" @("-3.11", "-m", "venv", $Venv) }
    else { Run "python" @("-m", "venv", $Venv) }
}
$Py = Join-Path $Venv "Scripts\python.exe"
Run $Py @("--version")
Run $Py @("-m", "pip", "install", "--upgrade", "pip")
Run $Py @("-m", "pip", "install", "torch==$Torch", "--index-url", "https://download.pytorch.org/whl/$Cuda")
Run $Py @("-m", "pip", "install", "torch_geometric==2.5.3")
Run $Py @("-m", "pip", "install", "torch_scatter", "torch_sparse", "-f", "https://data.pyg.org/whl/torch-$TorchPyg+$Cuda.html")
Run $Py @("-m", "pip", "install", "pandas", "numpy", "scikit-learn", "tqdm", "wandb", "munch", "pyyaml", "psutil")
Run $Py @("-m", "pip", "install", "-e", $Root)
Run $Py @((Join-Path $Root "baselines\smoke_test.py"))
Write-Host "environment ready: $Py"
