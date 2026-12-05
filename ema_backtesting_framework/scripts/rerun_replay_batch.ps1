# Re-run the failed replay batch (snapshot + REST bars, all presets).
# Each date gets its own stdout/stderr log; progress goes to exports\replay_rerun_batch.log
$ErrorActionPreference = "Continue"
$dates = @(
    "2026-10-06","2026-10-07","2026-10-08","2026-10-09","2026-10-12",
    "2026-10-13","2026-10-14","2026-10-15","2026-10-16","2026-10-19",
    "2026-10-20","2026-10-21","2026-10-22","2026-10-23","2026-10-26",
    "2026-10-27","2026-10-28","2026-10-29","2026-10-30","2026-11-02",
    "2026-11-03","2026-11-04","2026-11-05","2026-11-06","2026-11-09",
    "2026-11-10","2026-11-11","2026-11-12","2026-11-13","2026-11-16",
    "2026-11-17","2026-11-18","2026-11-19","2026-11-20","2026-11-23",
    "2026-11-24","2026-11-25","2026-11-26"
)
$log = "exports\replay_rerun_batch.log"
Add-Content -Path $log -Value "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] BATCH START ($($dates.Count) dates)"
foreach ($d in $dates) {
    $stamp = $d.Replace("-", "")
    Add-Content -Path $log -Value "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] START $d"
    python runners/live_feed_backtest.py --replay-date $d --preset 0 --mode snapshot --replay-mode bars --warmup-days 5 *>> "exports\replay_rerun_batch_$stamp.log"
    $code = $LASTEXITCODE
    $json = Test-Path "exports\replay_$stamp\feed_backtest\execution_state_$d.json"
    if ($code -eq 0 -and $json) {
        Add-Content -Path $log -Value "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] DONE $d (json=yes)"
    } elseif ($code -eq 0) {
        Add-Content -Path $log -Value "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] DONE $d (exit=0 but NO json)"
    } else {
        Add-Content -Path $log -Value "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] FAIL $d exit=$code"
    }
}
Add-Content -Path $log -Value "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] BATCH COMPLETE"
