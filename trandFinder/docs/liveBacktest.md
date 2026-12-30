# LiveBacktest — replay historical data through the live pipeline

Status: **implemented and verified** (2026-12-29).

LiveBacktest runs the **same live pipeline** on recorded data:
only two inputs are swapped:

1. **Tick source:** Dhan WebSocket → `HistoricalTickSource` (recorded ticks CSV)
2. **Clock:** wall clock → `ReplayClock` (simulated historical date/time)

Everything downstream is unchanged: `LiveFeedDriver`, `LiveBarBuilder`,
`LiveBarStore`, trigger detection, `_run_live_feed_iteration`, optimizer
sweeps, indicators/strategies, stability ranking, comparison CSVs and the
execution-state writer.

Replay outputs are written under `exports/replay_<YYYYMMDD>/`. The optionChain
bridge only watches `exports/live_feed_*/`, so **replay can never place real
orders or overwrite a live session**.

---

## 1. Data files for the 2026-12-28 replay

| File | Purpose |
|---|---|
| `exports\live_feed_20261228\ticks_20261228.csv` | Recorded ticks for 2026-12-28 (starts at 12:01:26, afternoon only) |
| `exports\live_feed_20261228\ticks_20261228_full.csv` | Merged full-day ticks: morning synthesized from official 1m bars + afternoon recorded ticks (09:15 → 15:29) |
| `exports\warmup_replay_20261228.csv` | Replay warm-up history (ends before replay start) |
| `exports\live_feed_20261228\warmup_1m.csv` | Local 1m bars used to rebuild the synthetic morning ticks |
| `config\quick_Live_replay_answers.txt` | Prompt-driven replay answers (HISTORICAL, 2026-12-28, speed 0, 5min trigger, preset 32) |

The recorded ticks file starts after lunch. To replay the full day, use
`ticks_20261228_full.csv`; to replay only the recorded afternoon, use
`ticks_20261228.csv` with `--start 12:00`.

---

## 2. Commands — replay 2026-12-28

Run from the project root `C:\Users\ADMIN\old\trandFinder`.

### 2.1 Recommended full-day replay (offline, all presets, 1min trigger)

```powershell
.venv\Scripts\python.exe scripts\run_replay.py --date 2026-12-28 --start 09:15 --trigger 1min --ticks exports\live_feed_20261228\ticks_20261228_full.csv --warmup exports\warmup_replay_20261228.csv --offline
```

Notes:
- `--offline` skips all Dhan REST/network calls and uses the local tick and warm-up files.
- Default `--speed 0` is instant (pacing only changes clock speed, not results).
- Full-day `1min` trigger with **all presets** is slow (roughly ~75 seconds per scan; hours for a full day). Use §2.2 for verification.

### 2.2 Faster verification / single-preset replay

```powershell
# 09:15-10:00 window, 5min trigger, preset 32 (Trend Ignition)
.venv\Scripts\python.exe scripts\run_replay.py --date 2026-12-28 --start 09:15 --end 10:00 --trigger 5min --preset 32 --ticks exports\live_feed_20261228\ticks_20261228_full.csv --warmup exports\warmup_replay_20261228.csv --offline
```

```powershell
# Full-day, single preset 32, 5min trigger
.venv\Scripts\python.exe scripts\run_replay.py --date 2026-12-28 --start 09:15 --trigger 5min --preset 32 --ticks exports\live_feed_20261228\ticks_20261228_full.csv --warmup exports\warmup_replay_20261228.csv --offline
```

```powershell
# Recorded afternoon ticks only (no synthetic morning)
.venv\Scripts\python.exe scripts\run_replay.py --date 2026-12-28 --start 12:00 --trigger 5min --preset 32 --ticks exports\live_feed_20261228\ticks_20261228.csv --warmup exports\warmup_replay_20261228.csv --offline
```

```powershell
# Validate paths/config without running the replay
.venv\Scripts\python.exe scripts\run_replay.py --date 2026-12-28 --start 09:15 --trigger 1min --ticks exports\live_feed_20261228\ticks_20261228_full.csv --warmup exports\warmup_replay_20261228.csv --offline --dry-run
```

### 2.3 Prompt-driven replay via `run_answers.py` (like live market)

`config\quick_Live_replay_answers.txt` already answers:
`HISTORICAL`, date `2026-12-28`, speed `0`, run plan `gradual`, trigger `5min`,
preset `32`.

Set the file paths and offline switch in the **same PowerShell window**, then
run:

```powershell
$env:REPLAY_START_TIME="09:15"
Remove-Item Env:REPLAY_END_TIME -ErrorAction SilentlyContinue
$env:REPLAY_TICKS_FILE="exports\live_feed_20261228\ticks_20261228_full.csv"
$env:REPLAY_WARMUP_FILE="exports\warmup_replay_20261228.csv"
$env:LIVE_FEED_OFFLINE="1"

python.exe run_answers.py config\quick_Live_replay_answers.txt
```

Single-line equivalent:

```powershell
$env:REPLAY_START_TIME="09:15"; Remove-Item Env:REPLAY_END_TIME -ErrorAction SilentlyContinue; $env:REPLAY_TICKS_FILE="exports\live_feed_20261228\ticks_20261228_full.csv"; $env:REPLAY_WARMUP_FILE="exports\warmup_replay_20261228.csv"; $env:LIVE_FEED_OFFLINE="1"; python.exe run_answers.py config\quick_Live_replay_answers.txt
```

For a shorter test window, set `$env:REPLAY_END_TIME="10:00"` before running.
Use `.venv\Scripts\python.exe` instead of `python.exe` if the venv is not
activated.

For a different date, copy `config\quick_Live_replay_answers.txt`, update the
three trailing replay answers (`HISTORICAL`, date, speed), and point
`REPLAY_TICKS_FILE` / `REPLAY_WARMUP_FILE` at that date's files.

---

## 3. Preparing replay data

### 3.1 Build full-day ticks when the recording starts late

If recorded ticks begin mid-session but the live day's `warmup_1m.csv` contains
the missing morning 1m bars, merge synthetic morning ticks with the recorded
ticks:

```powershell
.venv\Scripts\python.exe scripts\build_full_day_ticks.py --date 2026-12-28
```

Output: `exports\live_feed_20261228\ticks_20261228_full.csv` (the original
recorded ticks file is left untouched).

### 3.2 Prepare warm-up

```powershell
.venv\Scripts\python.exe scripts\prepare_replay_warmup.py --date 2026-12-28 --start 09:15
```

Output: `exports\warmup_replay_20261228.csv`. If `--warmup` is omitted from
`run_replay.py`, warm-up is auto-prepared the same way.

### 3.3 Download / synthesize ticks from Dhan REST

Use only when no local morning bars/ticks are available and valid Dhan
credentials exist in `.env`:

```powershell
.venv\Scripts\python.exe scripts\download_ticks.py --date 2026-12-28 --start 09:15 --end 15:30 --out exports\ticks_20261228.csv
```

---

## 4. `run_replay.py` options

| Option | Meaning |
|---|---|
| `--date YYYY-MM-DD` | Replay date (required) |
| `--start HH:MM` | Replay window start (default `09:15`) |
| `--end HH:MM` | Replay window end (default market close) |
| `--ticks PATH` | Recorded ticks CSV (default `exports\live_feed_<date>\ticks_<date>.csv`) |
| `--warmup PATH` | Warm-up CSV (default auto-prepare to `exports\warmup_replay_<date>.csv`) |
| `--offline` | Disable all Dhan REST/network calls; requires local ticks/warm-up |
| `--speed N` | Replay speed (`0` = instant; `60` = 60x; default `0`) |
| `--trigger TF` | Trigger timeframe (`1min`, `5min`, ...; default `1min`) |
| `--preset KEY` | Single preset key, or `0` = all presets (default `0`) |
| `--early-mode` | Relax TF minimums for morning trends (live-time equivalent) |
| `--tf-min-bars FLAGS` | Override TF minimum bars, e.g. `"1=15,2=7,5=5"` |
| `--no-tf-skip` | Run every timeframe even below minimum-bars gate |
| `--no-htf-confirm` | Disable default primary-HTF confirmation |
| `--htf-confirm2` | Also require secondary HTF confirmation |
| `--dry-run` | Validate paths/config and exit without replaying |

### Environment variables

| Variable | Meaning |
|---|---|
| `DATA_MODE=HISTORICAL` | Replay mode for prompt/answers flow |
| `REPLAY_DATE`, `REPLAY_SPEED` | Replay date and speed |
| `REPLAY_START_TIME`, `REPLAY_END_TIME` | Replay window |
| `REPLAY_TICKS_FILE`, `REPLAY_WARMUP_FILE` | Local replay inputs |
| `LIVE_FEED_OFFLINE=1` | Disable Dhan REST in the `run_answers.py` flow |
| `REPLAY_RUN_ID=<tag>` | Write replay output to `exports\replay_<date>_<tag>\` |

---

## 5. Outputs and safety

Replay output lands in `exports\replay_<YYYYMMDD>\` with the same internal
layout as a live session:

- `live_feed_run.log`
- `live_feed_session_summary.csv`
- `preset_comparison_*.csv`
- `preset_stability_state_*.csv`
- `execution_state_<YYYY-MM-DD>.json`
- `run_<HHMMSS>_presetN/` or `run_<HHMMSS>_all_presets/` with
  `signals_<tf>.csv`, `trades_<tf>.csv`, etc.

The optionChain bridge only scans `exports/live_feed_*/`, so a
`exports/replay_*` folder is invisible to live execution and cannot trigger
real orders.

---

## 6. Troubleshooting

| Symptom | Fix |
|---|---|
| `ticks file not found` | Use the correct path (`exports\live_feed_<date>\ticks_<date>.csv` or `_full.csv`) or pass `--ticks` |
| `has no ticks inside the replay window` | Check the first tick time; use `--start` at/before the first tick or build full-day ticks |
| `warm-up file not found` | Run `prepare_replay_warmup.py` or omit `--warmup` to auto-prepare |
| Run stops after `session start` in `run_answers.py` | Set `REPLAY_TICKS_FILE`, `REPLAY_WARMUP_FILE`, and `LIVE_FEED_OFFLINE=1` in the same PowerShell window |
| Full-day run seems huge/slow | Use `--preset 32`, `--trigger 5min`, or `--end 10:00` |
| Morning data missing | Run `scripts\build_full_day_ticks.py --date <date>` or download ticks from Dhan REST |
| Dhan REST hangs during replay | Use `--offline` with `run_replay.py`, or `LIVE_FEED_OFFLINE=1` with `run_answers.py` |

---

## 7. Verification tests

```powershell
.venv\Scripts\python.exe -m pytest tests/unit/test_historical_tick_source.py tests/unit/test_replay_clock.py tests/unit/test_answers.py tests/integration/test_historical_same_flow.py -q
```

Replay output is isolated from live output; the live engine remains the
default (`DATA_MODE=LIVE`).


---

## 8. Sweep performance: shared snapshot, feature cache, parallel workers (75Seconds)

Status: **implemented** (2026-12-29). Spec: `trandFinder/75Seconds.md`;
implementation plan: `trandFinder/75Seconds1.md`. Applies to **live market
(`DATA_MODE=LIVE`) and historical replay (`DATA_MODE=HISTORICAL`)** across
every path: live incremental scans, `single`, `gradual`, `all-presets`,
closed-market snapshot runs and replay validation.

### 8.1 What changed

- **One frozen snapshot per scan** (`execution/scan_snapshot.py`): the base
  1m/1h/1d fetch + resample + HTF anchor preparation that used to run once
  per preset/stage now runs once per trigger. The snapshot is revision-keyed
  (bar counts, last bar timestamp, content hash); live bars appended during
  a scan never mutate the in-flight snapshot and appear on the next scan.
- **Shared feature cache** (`execution/feature_cache.py`): scan-scoped,
  revision-keyed, immutable-value cache covering the classic AND DAG
  indicator paths and the HTF anchor/merge variants. Complete config keys;
  no cross-preset leakage; dropped at the end of each scan.
- **Per-scan profiling** (`monitoring/sweep_perf.py`): a `[PERF]` INFO
  summary per scan plus `perf/perf_scan_<n>.json` and
  `perf/perf_scan_session.csv` under the session dir, with the required
  metrics (`scan_duration_ms`, `worker_startup_ms`, `snapshot_load_ms`,
  `serialization_ms`, `preset_compute_ms`, `result_collection_ms`,
  `peak_memory_mb`, CPU utilization, `trigger_coalesced`,
  `execution_state_publish_latency_ms`) and cache hit/miss counters.
- **Export modes** (`execution/export_policy.py`): `full` (default; live
  default until option-bridge/audit sign-off), `summary` (per-TF signals/
  trades CSVs only for essential presets: stable winner, runners-up,
  ledger-open), `none` (in-memory; **forbidden in live / option-bridge
  sessions**).
- **Routine logging profile** (`SWEEP_LOG_PROFILE=routine`): lowers
  per-bar/per-preset DEBUG for strategies/execution/indicators/engine/
  candles/market_data to INFO while WARNING/ERROR/audit lines stay;
  `TRADING_ENGINE_TRACE=1` (or `verbose`) restores full DEBUG.
- **Optional parallel preset execution** (`execution/preset_worker.py`,
  `execution/system_resources.py`): persistent Windows-spawn
  `PresetWorkerPool` created once per session, worker-local snapshot cache
  per revision, small task descriptors (no DataFrames across the process
  boundary), stable-winner submitted first with the parent publishing its
  execution state through the existing early-write guards, deterministic
  result ordering, CPU/RAM admission guards with serial fallback. Main
  process only: Dhan feed, `LiveBarStore`, ledger, execution state,
  option-bridge files, cleanup, final logs.

### 8.2 Flags (safe production defaults)

```dotenv
LIVE_BACKTEST_WORKERS=1
SWEEP_SHARED_CACHE_ENABLED=True
SWEEP_PERF_ENABLED=True
PARALLEL_PRESET_ENABLED=False
PARALLEL_WORKER_MAX=4
PARALLEL_RESERVED_CPU_CORES=2
PARALLEL_RESERVED_RAM_GB=4.0
PARALLEL_SNAPSHOT_CACHE_ENABLED=True
```

Additional controls: `SWEEP_EXPORT_MODE=full|summary|none` (also
`REPLAY_EXPORT_MODE`; `none` rejected in live), `SWEEP_LOG_PROFILE=
verbose|routine`, `SWEEP_SNAPSHOT_CACHE_DIR` (default
`exports/.scan_cache/snapshots/` - outside the option-bridge-watched
`exports/live_feed_*` tree). Every flag is an independent rollback control;
trading outputs never change when they are flipped.

Experimental replay configuration (14 effective workers; this host: 8C/16T
i9-9900K, 47.8 GB). Admission: `min(16, 16, 16 - 2 reserved) = 14`. This is
OUTSIDE the production matrix (spec: 4 default / 6 benchmark) and must NOT
be used for live trading - 14 CPU-bound workers oversubscribe the 8
physical cores and would starve the live feed process:

```dotenv
PARALLEL_PRESET_ENABLED=True
LIVE_BACKTEST_WORKERS=16
PARALLEL_WORKER_MAX=16        # 2 cores stay reserved for the main process
PARALLEL_RESERVED_CPU_CORES=2
PARALLEL_RESERVED_RAM_GB=4.0
```

### 8.3 Benchmark commands and recorded results (replay 2026-12-28)

Serial, shared cache (stable-winner skip active, 3 presets):

```powershell
.\venv\Scripts\python.exe scripts\run_replay.py --date 2026-12-28 `
  --start 12:36 --end 12:52 --offline `
  --warmup exports\warmup_replay_20261228.csv `
  --ticks exports\live_feed_20261228\ticks_20261228_full.csv
```

Parallel (2 workers), same command with:

```powershell
$env:PARALLEL_PRESET_ENABLED="1"; $env:LIVE_BACKTEST_WORKERS="2"
```

Parallel (14 effective workers), same command with:

```powershell
$env:PARALLEL_PRESET_ENABLED="1"; $env:LIVE_BACKTEST_WORKERS="16"; `
  $env:PARALLEL_WORKER_MAX="16"; $env:PARALLEL_RESERVED_CPU_CORES="2"; `
  $env:PARALLEL_RESERVED_RAM_GB="4.0"
```

Recorded on this host (2026-12-29): serial skip-scans **~7.0-7.5 s** (baseline
~12.7-13.3 s), serial full refresh (all 32 presets) **~73 s** (baseline
~84-88 s), 2-worker parallel skip-scans **~2.7 s** with the stable-winner
early execution-state write firing each scan; the parallel run's
`preset_comparison_*.csv` was byte-identical to the serial run's. Full-sweep
cache counters (scan #13): 179 indicator-cache hits / 8 misses, 540,960 rows
served, snapshot freeze ~25 ms.

14-worker estimate (not yet measured; CPU-bound work stops scaling beyond
~6 workers on the 8 physical cores): skip-scans unchanged ~2.7 s (only 3
tasks), full refreshes ~10-16 s, full-day all-presets replay ~19-23 min.

Baseline (pre-optimization, from `exports/replay_20261228/live_feed_run.log`):
full all-presets scans 83.65-88.05 s; stable-winner-skip scans 12.67-13.28 s
(early) / 8.83-9.02 s (late); single-preset/skip scans 4.68-4.90 s.
