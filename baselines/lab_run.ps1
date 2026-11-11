# Run the GIN baseline reproduction on a Windows GPU machine.
#   powershell -ExecutionPolicy Bypass -File baselines\lab_run.ps1 -Stage <stage> [options]
# Stages:
#   unpack      unpack + checksum the downloaded input:  -InputDir <folder with formatted_transactions.csv.gz and .meta.json>
#   smoke       2-minute test of the official code on a 2% sample (run this before pilot)
#   speedtest   does parallel neighbour sampling make an epoch faster? (3.2M-row sample, 0 vs 8 workers)
#   pilot       2 epochs of seed 1: measures time per epoch, peak memory and GPU memory
#   pilot2      2 seeds at once for 2 epochs: measures how much concurrency slows each run
#   full        all seeds in the background (-Seeds 1,2,3,4,5  -Parallel 5  -Epochs 100)
#   status      progress of every seed, memory, GPU
#   aggregate   mean +/- std over finished seeds vs the published 42.20 +/- 0.44
#   stop        stop the background job started by `full`
#   pack        zip a run's folder (log, metrics, checkpoint) into <RunName>.zip in the project folder, for backup
# Use -RunName to keep runs apart (default gin_repro). Example: a fresh 100-epoch run that must not touch the 25-epoch one:
#   -Stage full -Seeds 1 -Parallel 1 -Epochs 100 -SamplerWorkers 8 -EvalWorkers 2 -RunName gin_100ep
#   (then use the same -RunName with -Stage status / stop / pack)
param(
    [Parameter(Mandatory = $true)][string]$Stage,
    [string]$InputDir = "",
    [int[]]$Seeds = @(1, 2, 3, 4, 5),
    [int]$Parallel = 5,
    [int]$Epochs = 100,
    [int]$SamplerWorkers = 0,
    [int]$EvalWorkers = 0,
    [double]$GpuFraction = 0,
    [string]$RunName = "gin_repro"
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Py = Join-Path $Root ".venv-gpu\Scripts\python.exe"
$Data = Join-Path $Root "data\multignn"
$Out = Join-Path $Root ("results\runs\" + $RunName)
Set-Location $Root

function Run($Exe, [string[]]$Arguments) {
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "command failed ($LASTEXITCODE): $Exe $Arguments" }
}

switch ($Stage) {
    "unpack" {
        if (-not $InputDir) { throw "give -InputDir <folder>" }
        Run $Py @("baselines\unpack_input.py", $InputDir, "--out", (Join-Path $Data "Medium_HI"))
    }
    "smoke" {
        Run $Py @("baselines\make_sample.py", "--src", (Join-Path $Data "Medium_HI\formatted_transactions.csv"), "--out", (Join-Path $Root "data\multignn_sample\Medium_HI\formatted_transactions.csv"), "--every", "50")
        Run $Py @("baselines\run_gin.py", "--data-dir", (Join-Path $Root "data\multignn_sample"), "--seed", "1", "--epochs", "1", "--out-root", (Join-Path $Root "results\runs\gin_smoke"), "--force")
        Get-Content (Join-Path $Root "results\runs\gin_smoke\seed_1\train.log") -Tail 12
    }
    "speedtest" {
        $sample = Join-Path $Root "data\multignn_sample10"
        Run $Py @("baselines\make_sample.py", "--src", (Join-Path $Data "Medium_HI\formatted_transactions.csv"), "--out", (Join-Path $sample "Medium_HI\formatted_transactions.csv"), "--every", "10")
        foreach ($w in 0, 8) {
            $o = Join-Path $Root "results\runs\gin_speed_w$w"
            Run $Py @("baselines\run_gin.py", "--data-dir", $sample, "--seed", "1", "--epochs", "2", "--sampler-workers", "$w", "--out-root", $o, "--force")
            Write-Host "=== sampling workers: $w"
            & $Py baselines\run_gin.py --out-root $o --seed 1 --parse-only | Select-String "median_epoch_seconds"
            Get-Content (Join-Path $o "seed_1\train.log") | Select-String "fast_main|Train F1"
        }
    }
    "pilot" {
        Run $Py @("baselines\run_gin.py", "--data-dir", $Data, "--seed", "1", "--epochs", "2", "--out-root", (Join-Path $Root "results\runs\gin_pilot"), "--force")
        Get-Content (Join-Path $Root "results\runs\gin_pilot\seed_1\metrics.json") | Select-String '"epochs_completed"|"median_epoch_seconds"|"peak_rss_gb"|"wall_seconds"'
        nvidia-smi "--query-gpu=memory.used,memory.total" "--format=csv"
    }
    "pilot2" {
        Run $Py @("baselines\run_seeds.py", "--data-dir", $Data, "--seeds", "1", "2", "--parallel", "2", "--epochs", "2", "--out-root", (Join-Path $Root "results\runs\gin_pilot2"), "--stagger-seconds", "30")
        foreach ($s in 1, 2) { Get-Content (Join-Path $Root "results\runs\gin_pilot2\seed_$s\metrics.json") | Select-String '"median_epoch_seconds"|"peak_rss_gb"' }
    }
    "full" {
        New-Item -ItemType Directory -Force -Path $Out | Out-Null
        $argList = @("baselines\run_seeds.py", "--data-dir", $Data, "--seeds") + ($Seeds | ForEach-Object { "$_" }) + @("--parallel", "$Parallel", "--epochs", "$Epochs", "--out-root", $Out, "--sampler-workers", "$SamplerWorkers", "--eval-workers", "$EvalWorkers")
        if ($GpuFraction -gt 0) { $argList += @("--gpu-fraction", "$GpuFraction") }
        $p = Start-Process -FilePath $Py -ArgumentList $argList -WorkingDirectory $Root -WindowStyle Minimized -PassThru `
            -RedirectStandardOutput (Join-Path $Out "full.out") -RedirectStandardError (Join-Path $Out "full.err")
        $p.Id | Out-File -Encoding ascii (Join-Path $Out "full.pid")
        Write-Host "started seeds $($Seeds -join ',') ($Parallel at a time), pid $($p.Id). Do NOT sign out (locking the screen is fine)."
        Write-Host "check progress with: -Stage status"
    }
    "status" {
        foreach ($d in Get-ChildItem $Out -Directory -Filter "seed_*" -ErrorAction SilentlyContinue) {
            $s = $d.Name.Substring(5)
            Write-Host "--- seed $s"
            & $Py baselines\run_gin.py --out-root $Out --seed $s --parse-only
        }
        nvidia-smi "--query-gpu=utilization.gpu,memory.used,memory.total" "--format=csv"
        Get-Process python -ErrorAction SilentlyContinue | Select-Object Id, @{n = "RAM_GB"; e = { [math]::Round($_.WorkingSet64 / 1GB, 1) } }
        if (Test-Path (Join-Path $Out "full.out")) { Get-Content (Join-Path $Out "full.out") -Tail 5 }
    }
    "aggregate" { Run $Py @("baselines\aggregate_gin.py", "--out-root", $Out) }
    "stop" {
        $pidFile = Join-Path $Out "full.pid"
        if (Test-Path $pidFile) { taskkill /PID (Get-Content $pidFile) /T /F } else { Write-Host "no full.pid found" }
    }
    "pack" {
        if (-not (Test-Path $Out)) { throw "no folder $Out" }
        $zip = Join-Path $Root "$RunName.zip"
        if (Test-Path $zip) { Remove-Item $zip }
        Compress-Archive -Path (Join-Path $Out "*") -DestinationPath $zip
        Write-Host ("wrote " + $zip + " (" + [math]::Round((Get-Item $zip).Length / 1MB, 1) + " MB)")
    }
    default { throw "unknown stage '$Stage'" }
}
