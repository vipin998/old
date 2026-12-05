# What the "Replay live pipeline" menu means

```
=== Replay live pipeline (market closed) ===
  [1] Live feed backtest replay
  [2] Live scanner replay (paper only)
Choose replay mode [1/2] default 1:
```

This is the sub-menu shown by `Application.run_replay_menu()` (`src/application.py:78`) when you select `[2] Replay live pipeline on a past date` in `main.py`.

The phrase **"market closed"** describes *when the feature is designed to be used*, not a gate. Replay replaces the real market clock and the live data feed with:

- a historical NSE trading date,
- 1-minute historical bars fetched over Dhan REST,
- a simulated IST clock (`ReplayClock`).

So you can exercise the live pipeline after hours, on weekends, or on a holiday. The date being replayed must itself be an NSE trading day, and it cannot be in the future.

Both options are **paper-only**. `collect_replay()` builds the config with `replay_force_paper=True`, and playback refuses to start if `EXECUTION_MODE=live` is set.

---

## Prompts you get after choosing

Both paths call `InputHandler.collect_replay()` (`src/ui/input_handler.py:771`) and first ask the same three questions:

| Prompt | Default | Meaning |
|---|---|---|
| `Replay date YYYY-MM-DD or days-back N` | previous weekday | The past session to replay. Must be a valid NSE trading day. Enter a plain number `N` (for example `5`) to replay every NSE session from `today-N` through today, one session per day. |
| `Replay speed [1x realtime / 60x / instant]` | `60x` | `1x` = real wall-clock duration; `60x` = 1 simulated minute per real second; `instant` = no sleep, run as fast as possible. |
| `Preset [0=ALL, 1-31]` | `1` | `0` runs every RR preset (batch runs skip preset `6` Custom). Otherwise picks one preset's SL/TP/RR settings. |

Then the mode-specific question:

- **[1]** `Live feed mode [snapshot/incremental] default incremental`
- **[2]** `Scan step minutes default 1`

Pressing Enter at `Choose replay mode [1/2] default 1:` selects option **1**.

---

## [1] Live feed backtest replay

**Mirrors:** `[1] Backtesting` → data source `[2] Live market feed (WebSocket)`, and the headless runner `runners/live_feed_backtest.py`.

**Same logic as historical backtesting.** The replay calls the exact same
`TimeframeOptimizer` + `BacktestService` pipeline, pre-run guards, validation,
and run-plan dispatch as `[1] Backtesting (historical data)`:

- `run_plan=single` → `_run_single`
- `run_plan=gradual` → the same five stage sets (`stage1_15m` … `stage5_1m_2m_3m_5m_15m`)
- `0=ALL` presets → the same `_run_all_presets` path

Only the data feed and clock are replaced. The live-feed backtest and replay
share one session loop (`_run_live_feed_session`) and one per-iteration
backtest (`_run_live_feed_iteration`); `LiveFeedDriver` / `ReplayFeedDriver`
only supply bars, deadline state, and pacing. The shared `_prepare_backtest()`
helper enforces identical guards/validation, and regression tests verify the
replay uses the shared loop.

**What it does**

1. Loads `live_feed_warmup_days` (default 5) of history before the replay date so EMAs and other indicators are primed.
2. Starts `HistoricalReplayFeed` (`src/repositories/replay_feed_client.py`), which loads the replay day's 1-minute bars and releases each bar **only after it has closed**. The pipeline therefore never sees a forming bar or future data.
3. Advances a `ReplayClock` from 09:15 IST and, on each closed 1-minute trigger bar, runs the unchanged `TimeframeOptimizer` + `BacktestService` pipeline over everything visible as of that simulated time.
4. Runs one final iteration at session end and appends the result to the session summary.

**Feed modes**

- `incremental` (default) — recompute the backtest every closed 1-minute trigger bar. This is the realistic "live feed" behaviour, so the replay speed matters.
- `snapshot` — ingest the whole day, then run the pipeline once at the close. Pacing is forced to instant regardless of the speed you entered.

**What it answers:** *"How would the backtest engine have built bars, produced signals, and scored the strategy at each minute of that historical session?"*

No orders are placed in this mode. There is no `TradeExecutor` step.

**Outputs:** `exports/replay_YYYYMMDD/feed_backtest/`

- `source_bars_1m.csv` — audit copy of the raw replay-day bars
- `warmup_1m.csv`, `bars_1m.csv` — warm-up and replay-day bar stores
- `run_HHMMSS_*/` — per-iteration reports (`signals_*.csv`, `trades_*.csv`, `timeframe_optimization.csv`, etc.)
- `live_feed_session_summary.csv` — one row per iteration
- `live_feed_run.log` — run log with simulated timestamps

---

## [2] Live scanner replay (paper only)

**Mirrors:** the live scanner loop (the former `[2]` / `[3]` entry points), and the headless runner `runners/live_scanner_replay.py`.

**What it does**

1. Uses the `dhan_replay` data source, backed by `AsOfHistoricalRepository`, which slices historical data **as of the simulated time** — again preventing look-ahead.
2. Runs the live scanner loop: on each scan it re-runs `TimeframeOptimizer` across all timeframes, ranks presets through the stability engine, prints the live tables (signals, open positions, latest values), and then passes the winning preset's latest signals to a `TradeExecutor`.
3. Advances the simulated clock by `replay_step_minutes` (default 1 simulated minute) and repeats until the session close.

**Execution**

- From the menu, scanner replay is always started with `execution_mode=True`, but `replay_force_paper=True` forces the executor into **paper** mode.
- Paper fills, open/closed positions, and PnL go to `exports/replay_YYYYMMDD/execution_state/`, never to the real live execution state.
- If you run the headless runner with `--execution off`, it becomes scan-only with no executor.

**What it answers:** *"What would the live scanner have picked, ranked, and paper-traded at each scan of that historical session?"*

**Outputs:** `exports/replay_YYYYMMDD/scanner/`

- `scan_HHMM/` — one directory per scan, with the same reports a live scan produces (`preset_comparison_*.csv`, `signals_*.csv`, `trades_*.csv`, `latest_values.csv`, open-position CSVs, etc.)
- `exports/replay_YYYYMMDD/execution_state/` — paper execution state
- `exports/replay_YYYYMMDD/live_feed_run.log` — scanner replay log

---

## Key differences

| | [1] Live feed backtest replay | [2] Live scanner replay |
|---|---|---|
| Mirrors | Live market-feed backtest | Live scanner + paper executor |
| Data path | `dhan_live_feed` → `HistoricalReplayFeed` | `dhan_replay` → `AsOfHistoricalRepository` |
| Clock | `ReplayClock`, bar-close driven | `ReplayClock`, fixed scan step |
| Extra prompt | `snapshot` / `incremental` | scan step minutes |
| Runs per period | Once per closed 1m trigger bar | Once per scan step |
| Optimizer output | Backtest reports and preset ranking | Backtest reports **plus** paper execution |
| Orders | None | Paper only |
| Primary output | `exports/replay_YYYYMMDD/feed_backtest/` | `exports/replay_YYYYMMDD/scanner/` |

Both write under the same `exports/replay_YYYYMMDD/` root, which is deliberately separate from the real `exports/live_*` state.

---

## Which one should you use?

- **Use [1]** when you want to validate the strategy/backtest side of the live pipeline: bar building, indicator warm-up, signals, trades, preset rankings, and per-minute reports.
- **Use [2]** when you want to validate the operational side: would the scanner rank the right preset, respect ACTIVE/WARNING sizing, and paper-execute the right trades at the right simulated time?
- Running both on the same date is useful: [1] gives the backtest ground truth for the session, [2] shows what the scanner would actually have done with it.

---

## Headless equivalents

```powershell
# [1] Live feed backtest replay
python runners/live_feed_backtest.py --replay-date 2026-11-13 --replay-speed 60 --mode incremental

# [1] Full-day snapshot replay (unpaced)
python runners/live_feed_backtest.py --replay-date 2026-11-13 --mode snapshot --replay-speed instant

# [2] Live scanner replay, paper execution
python runners/live_scanner_replay.py --replay-date 2026-11-13 --speed 60 --step 1 --execution paper

# [2] Live scanner replay, scan only
python runners/live_scanner_replay.py --replay-date 2026-11-13 --speed 60 --step 1 --execution off
```

---

## Practical notes

- **Replay needs a DhanHQ Data APIs plan.** A Free Plan account returns
  `DH-902 Invalid_Access -- This API requires a Data APIs Plan` from the
  historical intraday endpoint. Upgrade the account before replaying, or use a
  data source that already contains historical 1-minute bars.
- Historical data access needs valid Dhan credentials (`DHAN_*` in `.env`), just like a live run.
- A replay date that is a weekend/holiday, or has no available 1-minute bars, will be rejected or produce an empty replay.
- `instant` is the fastest way to reproduce a whole day, but each scan is a full optimization, so it can still take real CPU time. `60x` is the usual compromise; `1x` is only useful for watching the pipeline behave in real time.
- `Ctrl+C` stops the replay cleanly, writes the log, and restores the real clock.
- Replay never merges with the real live state: `exports/replay_*` can be deleted or compared independently.



 reproduce the exact original 5-loss live sequence in replay because the live WebSocket session had different bar/signal timing.