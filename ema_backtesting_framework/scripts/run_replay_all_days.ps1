$ErrorActionPreference = "Continue"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location (Split-Path -Parent $scriptDir)

# All replay dates 2026-09-14 .. 2026-12-11 (trading days with recorded data).
$dates = @(
    "2026-09-14","2026-09-15","2026-09-16","2026-09-17","2026-09-18",
    "2026-09-21","2026-09-22","2026-09-23","2026-09-24","2026-09-25",
    "2026-09-28","2026-09-29","2026-09-30","2026-10-01","2026-10-05",
    "2026-10-06","2026-10-07","2026-10-08","2026-10-09","2026-10-12",
    "2026-10-13","2026-10-14","2026-10-15","2026-10-16","2026-10-19",
    "2026-10-21","2026-10-22","2026-10-23","2026-10-26","2026-10-27",
    "2026-10-28","2026-10-29","2026-10-30","2026-11-02","2026-11-03",
    "2026-11-04","2026-11-05","2026-11-06","2026-11-09","2026-11-11",
    "2026-11-12","2026-11-13","2026-11-16","2026-11-17","2026-11-18",
    "2026-11-19","2026-11-20","2026-11-23","2026-11-25","2026-11-26",
    "2026-11-27","2026-11-30","2026-12-01","2026-12-02","2026-12-03",
    "2026-12-04","2026-12-07","2026-12-08","2026-12-09","2026-12-10",
    "2026-12-11"
)

$logDir = Join-Path (Split-Path -Parent $scriptDir) "scripts\replay_run_logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

$startFrom = $env:REPLAY_START_FROM

foreach ($d in $dates) {
    if ($startFrom -and $d -lt $startFrom) { continue }
    $logFile = Join-Path $logDir ("replay_{0}.log" -f ($d -replace "-",""))
    if (Test-Path $logFile) {
        # Already processed in a previous attempt - skip
        Write-Output "SKIP (already done): $d"
        continue
    }
    $lines = @('2','',$d,'','','','','','','5','','0','','','','','','','y','','','','y','','','','','','y','5','y','','y','','y','','','','','','','snapshot')
    [System.IO.File]::WriteAllLines((Join-Path $scriptDir "quick_replay_answers_one.txt"), $lines)

    # Clean-slate stability state: drop winner-history/state CSVs from earlier
    # campaigns so the daily preset pick depends only on this session's data.
    $dayDir = Join-Path $scriptDir ("exports\replay_{0}\feed_backtest" -f ($d -replace "-",""))
    if (Test-Path $dayDir) {
        Get-ChildItem $dayDir -Filter "preset_winner_history_*.csv" -ErrorAction SilentlyContinue | Remove-Item -Force
        Get-ChildItem $dayDir -Filter "preset_stability_state_*.csv" -ErrorAction SilentlyContinue | Remove-Item -Force
    }

    Write-Output ("=== RUN {0} {1} ===" -f (Get-Date -Format "HH:mm:ss"), $d)
    $attempt = 0
    $code = -1
    while ($attempt -lt 3) {
        $attempt += 1
        $out = Get-Content (Join-Path $scriptDir "quick_replay_answers_one.txt") | python main.py 2>&1
        $code = $LASTEXITCODE
        if ($code -eq 0) { break }
        Write-Output ("  attempt {0} exit={1} at {2}" -f $attempt, $code, (Get-Date -Format "HH:mm:ss"))
        if ($attempt -lt 3) { Start-Sleep -Seconds 3 }
    }
    $out | Set-Content -Path $logFile -Encoding utf8
    Write-Output ("  exit={0} at {1}" -f $code, (Get-Date -Format "HH:mm:ss"))
    if ($code -ne 0) {
        Write-Output "  !! NON-ZERO EXIT after retries - continuing with next day"
    }
}

Write-Output "ALL DONE"
