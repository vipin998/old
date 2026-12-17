# EMA 9/15 Multi-Timeframe Optimizer (Full v12) + Pine Script

This repo contains:

- Python backtest/optimizer for EMA 9/15 slope+pattern strategy (Dhan data)
- **IST timestamps** (Asia/Kolkata)
- **Throttle + retry/backoff + caching**
- **Chunked fetching** for big ranges (e.g., 365 days)
- Run modes:
  - **single**: run selected timeframes
  - **gradual**: run 1-year plan starting from 15m and adding 5m → 3m → 2m → 1m
- Exports per timeframe CSVs
- Included **TradingView Pine Script** version

## Run

```bash
python -m venv .venv
# Windows
.venv\Scriptsctivate
pip install -r requirements.txt
python optimize_timeframes.py
```

## Entry pattern quality controls

The strategy can suppress or restrict entry patterns without disabling the
whole entry engine:

| Setting | Default | Purpose |
|---|---|---|
| `blocked_patterns` | `[]` | Exact pattern labels to suppress, case-insensitive. Example: `["Strong Trend"]`. |
| `pattern_free_allowed_timeframes` | `["1min", "2min"]` | Timeframes allowed to produce pattern-free `Strong Trend` entries. Empty or `["all"]` allows every timeframe. |
| `pattern_free_max_extension_atr` | `1.5` | Skip `Strong Trend` entries when price is more than this many ATR from the fast EMA. `0` disables the check. |
| `pattern_free_momentum_lead` | `True` | Require the fast EMA slope to lead the slow EMA slope in the trade direction (fast ≥ slow for longs). Blocks `Strong Trend` entries into fading trends. Disable with `--pattern-free-no-momentum-lead`. |

Use the `blocked_patterns` setting when you want to stop a pattern completely.
Use the two `pattern_free_*` settings to keep the faster, non-chased entries
while filtering out the higher-timeframe / over-extended ones.

Headless examples:

```bash
# Keep Strong Trend only on 1-2min, near the fast EMA, and only while the
# fast EMA slope still leads the slow EMA slope (momentum lead).
python runners/live_feed_backtest.py --replay-date 2026-11-23 --mode snapshot \
  --pattern-free-entry --pattern-free-tfs 1min,2min \
  --pattern-free-max-extension-atr 1.5

# Let fading-trend Strong Trend entries through again (not recommended).
python runners/live_feed_backtest.py --replay-date 2026-11-23 --mode snapshot \
  --pattern-free-entry --pattern-free-no-momentum-lead

# Or block Strong Trend completely.
python runners/live_feed_backtest.py --replay-date 2026-11-23 --mode snapshot \
  --pattern-free-entry --block-patterns "Strong Trend"
```

The same flags are available on `runners/live_scanner_replay.py`.

## .env
Create `.env` (copy from `.env.example`) and set your Dhan credentials.

## Pine Script
File: `pine/EMA_9_15_Slope_Pattern_Optimizer.pine`
Paste into TradingView → Pine Editor → Add to chart.

## Main menu

```
=== EMA 9/15 Backtesting Framework ===
[1] Backtesting (historical data)
[2] Replay live pipeline on a past date (market closed)
Choose [1/2] default 1:
```

The live scanner entry points have been removed. Use backtesting for
historical data and replay to run the live pipeline against a past session.


## Live Market Feed Backtesting

In the backtesting flow:

1. Run `python main.py` and choose `[1] Backtesting`.
2. At `--- Data Source ---` choose `[2] Live market feed (WebSocket)`.

The framework fetches `LIVE_FEED_WARMUP_DAYS` of REST 1-minute history, then
streams DhanHQ MarketFeed v2 ticks over WebSocket, builds finalized 1-minute
bars, and runs the unchanged `TimeframeOptimizer` + `BacktestService`
pipeline on every trigger (or once at session close in snapshot mode).

No orders are placed. Outputs are written to `exports/live_feed_YYYYMMDD/`:
`warmup_1m.csv`, `bars_1m.csv`, optional `ticks_YYYYMMDD.csv`,
per-run reports under `run_HHMMSS_*/`, `live_feed_session_summary.csv` and
`live_feed_run.log`.

Headless usage:

```
python runners/live_feed_backtest.py --preset 1 --trigger-tf 1min --mode incremental

# Short-only down-trend run with the max-target template and a 0.2% / 0.15% trail.
# Trail values are fractions, not percent (0.002 = 0.2%).
python runners/live_feed_backtest.py --preset 2 --side sell --timeframes 1m,5m \
  --trigger-tf 1min --mode incremental \
  --target-template config/max_target_template.json \
  --trailing --trail-after 0.002 --trail-distance 0.0015
```

Environment overrides (see `.env.example`): `LIVE_FEED_MODE`,
`LIVE_FEED_WARMUP_DAYS`, `LIVE_FEED_FEED_MODE`, `LIVE_FEED_TRIGGER_TF`,
`LIVE_FEED_RUN_UNTIL`, `LIVE_FEED_PERSIST_TICKS` and related settings.

## Historical Replay (market closed)

Replay runs the same live pipeline on a past trading date using historical
REST 1-minute bars and a simulated clock. It works after hours, on weekends,
and on holidays (the replay date itself must be a trading day). Replay is
paper-only.

> **Data plan required:** replay downloads 1-minute history through DhanHQ's
> Data APIs. A Free Plan account returns
> `DH-902 Invalid_Access -- This API requires a Data APIs Plan`. Upgrade the
> Dhan account to a Data APIs plan (or supply a data source that includes
> historical 1-minute bars) before replaying.

Menu:

1. Run `python main.py` and choose `[2] Replay live pipeline on a past date`.
2. Choose `[1] Live feed backtest replay` or `[2] Live scanner replay`.
3. Enter the replay date and speed.
4. Complete the same manual strategy setup as backtesting: symbol, run plan,
   EMA periods, slope, preset, quantity, targets and entry methods.
5. Enter warm-up days and, for feed replay, the feed mode and recompute
   cadence.

At the `Replay date` prompt you can enter either `YYYY-MM-DD` for one session,
or a plain number `N` (for example `5`) to replay every NSE trading session
from `today-N` through today. A shorthand range runs one full session per
trading day, in date order. Each session downloads its own warm-up window and
writes to its own `exports/replay_YYYYMMDD/` directory.

The strategy setup is the existing `InputHandler.collect(live_mode=True)`
flow, so every EMA/preset/risk/target/entry option behaves exactly as it does
in `[1] Backtesting`. The data source is implied by the replay mode: feed
replay uses historical 1-minute bars, and scanner replay uses the as-of
historical repository.

### Replay speed vs runtime

`Replay speed` only controls how long the replay **waits** between simulated
minutes. It does not reduce the compute cost of each backtest run. The real
runtime levers are:

| Setting | Effect |
|---|---|
| `snapshot` mode | one full-day run (fastest) |
| `Run plan: single` | one pass over all timeframes (choose `single`; faster than `gradual`) |
| `Run plan: gradual` | five-stage funnel on every trigger (default, slowest) |
| recompute cadence 15 min | ~25 runs/day instead of ~375 |
| recompute cadence 3 min | ~125 runs/day (single-preset default) |
| recompute cadence 1 min | ~375 runs/day (realistic, slowest) |
| single preset instead of `0=ALL` | ~30x less work |

Runtime also scales with the number of presets and timeframes. `0=ALL` runs
all 29 presets, so the menu defaults `0=ALL` to `snapshot` mode (and, if you
choose `incremental`, to a 15-minute cadence). A 1-minute cadence with
`0=ALL` can take hours even at `instant` speed because the process is
CPU-bound, not sleep-bound.

Recommended fast full-day replay:

- `snapshot` mode (one full-day run, unpaced), or
- `incremental` + `single` plan + 15-minute cadence for `0=ALL`, or
- `incremental` + `single` plan + 3-minute cadence for one preset.

For a minute-by-minute single-preset day, use `instant` + `single` plan and a
1–3 minute cadence. For all 29 presets, use `snapshot`; incremental all-preset
replay is inherently much heavier.

Example wall times for one 375-minute session:

| Configuration | Wall time |
|---|---|
| `0=ALL` + `snapshot` + `single` | ~18 s |
| 1 preset + `incremental` + 3-min cadence + `single` + `instant` | ~76 s |
| 1 preset + `incremental` + 1-min cadence + `gradual` + `60x` | ~20 min |

The last row is the old default behaviour. The first two rows are the
recommended replacements.

For `0=ALL` specifically, time scales with the cadence:

| Cadence | Checkpoints | Approx. wall time |
|---|---|---|
| 1 min | 375 | ~2 hours |
| 15 min | 25 | ~7 minutes |
| 30 min | 13 | ~4 minutes |
| 60 min | 7 | ~2 minutes |
| `snapshot` | 1 | ~18 seconds |

All 29 presets × 375 minutes = 10,875 preset-backtests. That is why
1-minute all-preset replay is inherently slow. Use `snapshot` for the final
full-day ranking, or a 15–60 minute cadence for intraday checkpoints.

`[1]` uses the same `TimeframeOptimizer` + `BacktestService` pipeline,
pre-run guards, validation, and run-plan dispatch as `[1] Backtesting
(historical data)`: `plan=single`, `plan=gradual`, and `0=ALL presets` behave
the same way. Replay only swaps the data feed and clock. `[2]` deliberately
mirrors the live scanner loop instead.

The live market-feed backtest and its replay share one session loop
(`Application._run_live_feed_session`) and one per-iteration backtest
(`Application._run_live_feed_iteration`). `LiveFeedDriver` feeds
WebSocket-built bars into that loop; `ReplayFeedDriver` feeds closed historical
bars from `HistoricalReplayFeed`.

### File-backed replay (exact reproduction)

By default replay re-downloads the warm-up window and drops non-trading days
from it. To reproduce a historical live session exactly, pass the original
session CSVs instead:

```
python runners/live_feed_backtest.py --replay-date 2026-11-11 --mode snapshot --speed 0 \
  --preset 14 --qty 325 --capital 100000 --timeframes 1min,1h --plan single \
  --target-template config/max_target_template.json \
  --crossover-entry --pattern-free-entry --pattern-free-tfs 1min,2min \
  --max-same-direction-losses 0 \
  --replay-warmup-file exports-reply-old/live_feed_20261111/warmup_1m.csv \
  --replay-bars-file exports-reply-old/live_feed_20261111/bars_1m.csv
```

`--replay-warmup-file` seeds `warmup_1m.csv` directly and skips the REST
warm-up fetch, so sessions that the normal trading-day filter would exclude
(for example 2026-11-08) are preserved. `--replay-bars-file` replaces the
replay-day REST download. Using the original `bars_1m.csv` keeps the afternoon
live-built bars; the morning bars come from the seeded warm-up, exactly as
they did in the original session. Use `source_bars_1m.csv` instead if you want
the full REST day replayed from 09:15.

Both files must contain a `datetime` column in the same format as
`exports/live_feed_*/warmup_1m.csv` and `bars_1m.csv`.

Headless usage:

```
python runners/live_feed_backtest.py --replay-date 2026-11-13 --speed 60 --mode incremental
python runners/live_feed_backtest.py --replay-date 2026-11-13 --mode snapshot --speed 0
python runners/live_feed_backtest.py --replay-date 2026-11-13 --mode incremental --plan single --recompute-on interval --recompute-interval-sec 900 --preset 0
python runners/live_feed_backtest.py --replay-date 2026-11-13 --mode incremental --plan single --recompute-on interval --recompute-interval-sec 180 --preset 1 --speed 0
python runners/live_scanner_replay.py --replay-date 2026-11-13 --speed 60 --step 1 --execution paper
```

For the headless runner, `--recompute-interval-sec 900` runs the pipeline
once every 15 simulated minutes. The same value can be set with
`LIVE_FEED_RECOMPUTE_INTERVAL_SEC`.

Replay outputs are written under `exports/replay_YYYYMMDD/` (separate from the
real `exports/live_*` state). By default warm-up data ends before the replay
date; file-backed replay uses the supplied warm-up verbatim. Only bars that are
fully closed at the simulated time are visible to the pipeline.

Environment overrides: `REPLAY_ENABLED`, `REPLAY_DATE`, `REPLAY_MODE`,
`REPLAY_SPEED`, `REPLAY_STEP_MINUTES`, `REPLAY_START_TIME`,
`REPLAY_END_TIME`, `REPLAY_FORCE_PAPER`.

 Get-Content .\quick_replay_answers.txt | .\.venv\Scripts\python.exe main.py     