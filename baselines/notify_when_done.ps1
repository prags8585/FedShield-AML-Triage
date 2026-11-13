# Phone alert for the GIN run: watches the run folder and sends short messages through ntfy.sh (free, no account, no install).
#   powershell -ExecutionPolicy Bypass -File baselines\notify_when_done.ps1 -Topic <your-secret-topic>            # watch run "gin_100ep"
#   powershell -ExecutionPolicy Bypass -File baselines\notify_when_done.ps1 -Topic <your-secret-topic> -Test     # send one test message and exit
# On your phone: install the free "ntfy" app, tap +, and subscribe to the SAME topic name.
# Messages sent: a progress line every 3 epochs (change with -ProgressEvery), one when the run finishes, one if the training process disappears before the end.
# Only these status lines (epoch numbers and F1 values) leave the PC. The topic name is the only "password": keep it long and private.
# This script only reads files; it never touches the training. Closing its window just stops the alerts.
param(
    [Parameter(Mandatory = $true)][string]$Topic,
    [string]$RunName = "gin_100ep",
    [int]$CheckSeconds = 300,
    [int]$ProgressEvery = 3,
    [switch]$Test
)
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
$Out = Join-Path $Root ("results\runs\" + $RunName)
$Log = Join-Path $Out "seed_1\train.log"
$Metrics = Join-Path $Out "seed_1\metrics.json"
$Launch = Join-Path $Out "launch.json"

function Send($msg) {
    try {
        Invoke-RestMethod -Method Post -Uri ("https://ntfy.sh/" + $Topic) -Body $msg -Headers @{ Title = "FedShield GIN run" } | Out-Null
        Write-Host ((Get-Date -Format "HH:mm:ss") + "  sent: " + $msg)
    } catch {
        Write-Host ((Get-Date -Format "HH:mm:ss") + "  could not send (network?): " + $_.Exception.Message)
    }
}

function EpochInfo() {
    # number of completed epochs and the latest validation/test F1 (percent), read from the log
    if (-not (Test-Path $Log)) { return @{ n = 0; val = ""; test = "" } }
    $lines = Get-Content $Log -ErrorAction SilentlyContinue
    $test = @($lines | Select-String "Test F1: ([0-9.]+)")
    $val = @($lines | Select-String "Validation F1: ([0-9.]+)")
    $t = ""; $v = ""
    if ($test.Count -gt 0) { $t = [math]::Round(100 * [double]$test[-1].Matches[0].Groups[1].Value, 1) }
    if ($val.Count -gt 0) { $v = [math]::Round(100 * [double]$val[-1].Matches[0].Groups[1].Value, 1) }
    return @{ n = $test.Count; val = $v; test = $t }
}

if ($Test) { Send "Test message from the lab PC: alerts work."; exit 0 }

Write-Host "Watching $Out every $CheckSeconds s. Topic: $Topic. Leave this window open (the training does not depend on it)."
Send "Watching the GIN run '$RunName' (alerts every $ProgressEvery epochs, and when it ends)."
$lastSent = 0
while ($true) {
    $info = EpochInfo
    $finished = $false
    if (Test-Path $Metrics) {
        try { $m = Get-Content $Metrics -Raw | ConvertFrom-Json; $finished = [bool]$m.finished } catch { }
    }
    if ($finished) {
        $o = $m.official_rule
        Send ("FINISHED: " + $m.epochs_completed + " epochs. Best validation epoch " + ($o.epoch + 1) + ", test F1 " + [math]::Round(100 * $o.test_f1, 2) + "% (paper 42.2%).")
        break
    }
    $alive = $false
    if (Test-Path $Launch) {
        try { $p = (Get-Content $Launch -Raw | ConvertFrom-Json).pid; $alive = [bool](Get-Process -Id $p -ErrorAction SilentlyContinue) } catch { }
    }
    if ((Test-Path $Launch) -and -not $alive) {
        Send ("STOPPED before the end: " + $info.n + " epochs completed. Last validation F1 " + $info.val + "%, test F1 " + $info.test + "%. Check the PC.")
        break
    }
    if ($info.n -ge ($lastSent + $ProgressEvery)) {
        $lastSent = [math]::Floor($info.n / $ProgressEvery) * $ProgressEvery
        Send ("Epoch " + $info.n + " done. Validation F1 " + $info.val + "%, test F1 " + $info.test + "%.")
    }
    Start-Sleep -Seconds $CheckSeconds
}
