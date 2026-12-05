# Live Code Replay Plan

**Run the live pipeline against a past backtesting date while the market is closed.**

Status: Implemented (bars replay; tick replay deferred)
Related plan: `docs/live_market_feed_backtest_plan.md` (live WebSocket feed for today)

Implementation notes:
- Menu entry: `[2] Replay live pipeline on a past date`.
- Live scanner entry points `[2]`/`[3]` were removed from `main.py`; the replay
  submenu's live-scanner replay remains available.
- New modules: `src/services/replay_clock.py`, `src/repositories/replay_feed_client.py`,
  `src/repositories/as_of_repository.py`.
- New runner: `runners/live_scanner_replay.py`.
- `replay_mode=ticks` is accepted by config but raises a clear error until implemented.
- Snapshot feed replay ignores pacing and runs the final backtest immediately.

---

## 1. Goal

Right now the "live" code paths are hard-wired to **today** and to **real wall-clock time**:

| Live path | Entry point | Data source | Runs when market is closed? |
|---|---|---|---|
| Live feed backtest | `[1] Backtesting` -> `[C] Custom` -> `[2] Live market feed` | DhanHQ WebSocket + REST warm-up | Only as a one-shot snapshot of today's REST data |
| Live Scanner | `[2] Live Scanner (scan only)` | Dhan REST, today only | Yes, but it repeatedly scans **today**, not a past date |
| Live Scanner + Auto-Execute | `[3] Live Scanner + Auto-Execute` | Dhan REST + `TradeExecutor` | Yes, but today only and can place live orders |

This plan adds a **Replay mode** that runs those same live code paths on a **chosen historical trading date**, using historical REST 1-minute data (and optionally recorded ticks) instead of the WebSocket. A simulated clock replaces `datetime.now()` / `ist_now()` so every live-only behaviour still fires exactly as it would intraday:

- incremental backtest on each trigger bar,
- forming-bar suppression,
- EOD / session-close handling,
- live tables, open positions, execution-state JSON,
- scanner auto-execution (paper only).

**Non-goals for v1**

- No real orders in replay. Paper mode only, hard-enforced.
- No tick-level replay by default (v1 replays finalized 1-minute bars at 1x/60x/instant speed). Recorded-tick replay is a follow-up.
- No continuous multi-day replay in v1: each date is replayed as an
  independent session. The menu can still queue several sessions by entering a
  days-back number (for example `5` = today-5 through today), running one full
  session per NSE trading day.
- No changes to the behaviour of the existing historical `[1]` flow or the real-time `[2]`/`[3]` flows.

---

## 2. How you will run it (after implementation)

### Menu flow

```
python main.py

[1] Backtesting (historical data)
[2] Replay live pipeline on a past date     <-- new
```

After choosing `[2]`:

```
=== Replay live pipeline (market closed) ===
  [1] Live feed backtest replay
  [2] Live scanner replay (paper only)
Choose replay mode [1/2] default 1:
```

Then the replay collector asks for the date, speed (`1x`, `60x`,
`instant`), preset, and (for the feed replay) `snapshot` or `incremental`.
The run prints simulated session timestamps, e.g. `09:15`, `09:16`, and
produces the same reports as a live session.

### Headless flow

```powershell
# Live feed backtest replayed on a past date
python runners/live_feed_backtest.py --replay-date 2026-11-13 --speed 60 --mode incremental --trigger-tf 1min

# Full-day snapshot replay
python runners/live_feed_backtest.py --replay-date 2026-11-13 --mode snapshot --speed instant

# Live scanner replay (paper only)
python runners/live_scanner_replay.py --replay-date 2026-11-13 --speed 60 --step 1m --execution paper
```

---

## 3. What works today (and why it is not enough)

### 3.1 Live feed backtest is today-only

`Application.run_live_feed_backtest()` (`src/application.py:757`) hard-codes today:

- session directory: `exports/live_feed_{ist_today}` (`src/application.py:796-799`),
- market-open gate and snapshot fallback (`src/application.py:829-846`),
- deadline from `ist_now()` (`src/application.py:1100-1114`),
- iteration/state date from `ist_today()` (`src/application.py:948-1016`),
- warm-up end clamped to `ist_today()` (`src/repositories/live_feed_repository.py:105-154`),
- daily data inclusion based on `ist_today()` / `ist_now()` (`src/repositories/live_feed_repository.py:178-214`, `311-323`).

If the market is closed, it runs a **snapshot on latest available REST data** (`src/application.py:842-846`). It cannot replay a past date through the live loop.

### 3.2 Live scanner is today-only

`Application.run_live_scanner()` (`src/application.py:1307`) collects live config with dates `today-5 .. today` (`src/ui/input_handler.py:226-238`), loops on wall-clock `time.sleep` (`src/application.py:1362-1389`), and filters trades with `datetime.now().date()` (`src/application.py:1484-1506`). There is no as-of boundary, so a historical repository would expose the whole day and leak future bars.

### 3.3 Scattered real-time references

The live paths call the real clock directly:

| Location | Current call | Needed in replay |
|---|---|---|
| `src/services/timeframe_optimizer.py:209-238` | `datetime.now()` for "today bias" | replay session date |
| `src/services/pandas_guard.py:242-306` | `ist_now()` for forming bars | simulated now |
| `src/services/live_bar_builder.py:108-120` | `ist_now()` fallback in `flush_expired()` | simulated now |
| `src/services/trade_executor.py:38-41` | `date.today()` for state file | replay date |
| `src/application.py:1711-1735` | `datetime.now()` in output filenames | replay date |
| `src/application.py:1928-2009` | `exports/` + today in executor lookup | replay output dir |
| `src/repositories/live_feed_repository.py` | `ist_today()` / `ist_now()` | replay date/now |

Without a clock abstraction, replaying a past date would either mark every bar as "not forming" or use the wrong day for filters, execution state, and daily anchors.

---

## 4. Design

### 4.1 Architecture

```
main.py / runners/*
  -> Application
       -> ReplayClock (new)                       simulated IST clock
       -> InputHandler.collect(replay=...)        replay prompts
       -> DataSource factory                      dhan | dhan_live_feed | dhan_replay
            -> AsOfHistoricalRepository (new)     scanner replay (REST + as-of slice)
            -> LiveFeedRepository                 feed backtest (extended for replay)
                 -> HistoricalReplayFeed (new)    past-date bar/feed source
                 -> LiveBarStore                  finalized bars only
       -> TimeframeOptimizer + BacktestService    unchanged
       -> TradeExecutor                           forced paper, replay state dir
```

Key principle: **the strategy, backtester, indicators, MTF logic, costs, trailing, partial exits, EOD rules, and reporting stay unchanged**. Replay only changes where data comes from and what "now" means.

### 4.2 New components

| Component | File | Responsibility |
|---|---|---|
| `ReplayClock` / `RealClock` | `src/services/replay_clock.py` | Simulated IST now/today, session open/close, pacing (`1x`, `Nx`, `instant`), `advance_to()`, `sleep_until()` |
| `HistoricalReplayFeed` | `src/repositories/replay_feed_client.py` | Load a past session's 1m bars once; emit only bars already closed at simulated now; same lifecycle API as `LiveFeedClient` (`start/stop/join/running/fatal_error/status`) |
| `AsOfHistoricalRepository` | `src/repositories/as_of_repository.py` | Wrap `DhanRepository`; cache loaded frames and slice to `datetime + bar_minutes <= replay_now`; used by scanner replay |
| `runners/live_scanner_replay.py` | `runners/live_scanner_replay.py` | Headless scanner replay (paper only) |

### 4.3 Modified components

| File | Change |
|---|---|
| `src/models/backtest_config.py` | Add replay fields (Section 5) |
| `src/ui/input_handler.py` | Add replay date/source/speed prompts; set `replay_enabled`, dates, `today_only`, `live_mode` |
| `src/application.py` | Replay branch in `run_live_feed_backtest()`; new `run_live_scanner_replay()`; clock-aware deadline/market-open; date-aware filters and output paths; parameterize `_execute_from_export()` |
| `src/repositories/live_feed_repository.py` | Replay session date for warm-up/daily; as-of defence in `_merged_1m_df()` |
| `src/services/live_bar_store.py` | Session-date-based tick filename (only needed for tick replay) |
| `src/services/pandas_guard.py` | Use `config.replay_now` (or injected clock) in `identify_forming_bars()` |
| `src/services/timeframe_optimizer.py` | Use replay session date for "today bias" instead of `datetime.now()` |
| `src/services/trade_executor.py` | State file date and created-at timestamps from replay date/clock; force paper when replay enabled |
| `src/factories/dependency_container.py` | Register `dhan_replay`; route replay-configured `dhan_live_feed` correctly |
| `runners/live_feed_backtest.py` | Add `--replay-date`, `--speed`, `--replay-source`, `--step` |
| `.env.example`, `README.md` | Document replay mode |
| `tests/*` | New replay tests (Section 10) |

---

## 5. Configuration additions

Add to `BacktestConfig` with defaults that preserve current behaviour:

| Field | Default | Purpose |
|---|---|---|
| `replay_enabled` | `False` | Master switch |
| `replay_date` | `""` | Session date to replay (`YYYY-MM-DD`) |
| `replay_mode` | `"bars"` | `bars` (REST 1m) or `ticks` (recorded tick CSV) |
| `replay_speed` | `60.0` | `1` = real time, `60` = 1 minute per second, `0` = instant (no sleep) |
| `replay_step_minutes` | `1` | Scanner replay step between scans |
| `replay_start_time` | `"09:15"` | Start of simulated session |
| `replay_end_time` | `""` | End of simulated session; empty = official session close |
| `replay_ticks_path` | `""` | Optional `ticks_YYYYMMDD.csv` for tick replay |
| `replay_skip_reconcile` | `True` | Replay bars are already official; skip REST reconciliation |
| `replay_force_paper` | `True` | Hard safety: replay never calls order placement |
| `replay_now` | `None` | Internal: simulated now passed to repository/optimizer/guard |
| `replay_session_dir` | `""` | Internal: `exports/replay_YYYYMMDD` |

Environment overrides (loaded through the existing `LIVE_FEED_*` style in `src/repositories/live_feed_repository.py:21-63`):

```ini
REPLAY_ENABLED=false
REPLAY_DATE=
REPLAY_MODE=bars
REPLAY_SPEED=60
REPLAY_STEP_MINUTES=1
REPLAY_FORCE_PAPER=true
```

Validation rules:

- Replay date must be `<= today`, a valid ISO date, and a trading day (weekend/holiday rejected unless an explicit `--allow-non-trading-day` debug flag is added).
- Replay date must not be in `date_auto_trim_future` territory.
- `replay_enabled` and an active WebSocket live feed must not be combined.
- `replay_enabled` with `EXECUTION_MODE=live` must abort (see Section 8).

---

## 6. Replay engine

### 6.1 Replay clock

```python
class RealClock:
    def now(self) -> datetime: ...      # ist_now()
    def today(self) -> date: ...        # ist_today()

class ReplayClock:
    def __init__(self, session_date, start_time="09:15", speed=60.0):
        self._now = combine(session_date, start_time)
        self._speed = speed

    def now(self) -> datetime: return self._now
    def today(self) -> date: return self._now.date()
    def set_now(self, ts): self._now = ts
    def advance(self, minutes): self._now += timedelta(minutes=minutes)
    def pace_until(self, ts):
        # sleep only when speed > 0; simulated seconds / speed
```

Rules:

- `speed=1` -> real-time pacing (a 375-minute session takes 375 minutes).
- `speed=60` -> one simulated minute per real second (default; full session in ~6 minutes).
- `speed=0` -> instant; process all bars, no sleeps.
- In replay, every "current time" decision uses `clock.now()`; wall-clock timestamps are still written to logs as `wall_ts` for audit.

### 6.2 Historical replay feed

`HistoricalReplayFeed`:

1. On `start()`, fetch `DhanRepository.fetch_intraday(replay_date, replay_date, 1, config)` once.
2. Normalize to `volume_quality = 1.0`, sort by `datetime`, de-duplicate.
3. Restrict to the official session window (`get_special_session()` when present).
4. Emit bars progressively:
   - a bar is due when `bar.datetime + 1 min <= clock.now()`;
   - the feed does **not** expose the forming bar;
   - never expose a bar after `replay_end_time`.
5. Expose `drain_bars()` / `next_bars(now)`, `running`, `fatal_error`, `stop()`, `status()`, so `Application` can treat it like `LiveFeedClient` without WebSocket.

Why bars instead of synthesizing ticks:

- The backtest engine is bar-based; bars preserve exact exchange OHLCV.
- No volume-delta reconstruction risk.
- No reconciliation needed (`replay_skip_reconcile=True`).

Tick replay (`replay_mode=ticks`) is a later extension: read `exports/live_feed_YYYYMMDD/ticks_*.csv`, feed `LiveTick` objects through the existing `LiveBarBuilder`, and keep the same clock. It exercises tick handling but is not required for the first release.

### 6.3 Replay-aware live-feed repository

Extend `LiveFeedRepository`:

- Add `session_date` (replay date) and `as_of` (simulated now) derived from config.
- `warm_up()` for replay fetches `start_date .. replay_date - 1 day` only. **Never fetch the replay day during warm-up.**
- `fetch_intraday()` (replay branch) returns `_merged_1m_df()` filtered to `datetime + 1min <= as_of`; in feed-backtest replay the store is progressive already, but this filter is defence in depth.
- `fetch_daily()` uses `session_date` instead of `ist_today()`:
  - history through `replay_date - 1`,
  - replay-day daily bar only if `as_of >= session_close` (or if replaying a completed session after close).
- `_daily_includes_today()` uses `replay_date` and simulated close.
- `_daily_from_live_1m()` uses `replay_date`.

No strategy or backtest code changes are needed.

### 6.4 As-of historical repository (scanner replay)

The live scanner path uses `DhanRepository` directly. For replay, wrap it:

```python
class AsOfHistoricalRepository:
    def __init__(self, historical, config): ...
    def fetch_intraday(self, from_date, to_date, interval, config=None):
        # fetch/cache once, then slice to bars closed at config.replay_now
    def fetch_daily(self, from_date, to_date, config=None):
        # history through replay_date-1; today's daily only after simulated close
```

Rules:

- The 1m cache key includes `replay_date`; never share cached frames with a real live run.
- Slice at the source: include a 1m bar only when `bar_start + 1min <= replay_now`.
- Higher-timeframe bars are produced by the existing `closed="right", label="right"` resample; the last bucket may still be forming, and `identify_forming_bars()` (with simulated now) suppresses signals on it.
- Daily timeframe data must not include the replay date before simulated close.

---

## 7. Orchestration details

### 7.1 Live feed backtest replay

In `Application.run_live_feed_backtest()`:

1. If `config.replay_enabled`:
   - validate `replay_date`; build `ReplayClock(replay_date, replay_start_time, replay_speed)`;
   - set `cfg = replace(config, live_feed_enabled=True, data_source="dhan_live_feed",
     live_mode=True, today_only=True, replay_now=clock.now())`;
   - session dir = `exports/replay_YYYYMMDD/feed_backtest/`;
   - warm-up only through the previous trading day;
   - create `LiveBarStore` with the replay session dir;
   - create `HistoricalReplayFeed` instead of `LiveFeedClient`;
   - **skip** `_live_market_open()` / `_prompt_live_feed_closed()`; replay is explicitly allowed after hours;
   - deadline = `replay_end_time` (default official close for `replay_date`), not `ist_now()`.
2. Loop:
   ```python
   while clock.now() < deadline and replay_feed.running:
       due_bars = replay_feed.next_bars(clock.now())
       for bar in due_bars:
           store.append_bar(bar)
           clock.set_now(bar["datetime"] + 1min)
       # identical trigger logic to the live path
       if trigger_due:
           result = self._run_live_feed_iteration(cfg, repo, session_dir, iteration)
       clock.pace_until(next_due)
   ```
   - `bar_close` trigger: same `_is_live_trigger_bar()` using bar timestamps.
   - `interval` trigger: use `clock.now()` and `replay_speed`, not `time.monotonic()`.
   - `snapshot` mode: drain the whole replayed day (respecting the clock), then run one final backtest.
3. Date-aware helpers:
   - `_run_live_feed_iteration()`: `state_date = replay_date` (not `ist_today()`).
   - `_filter_to_today()`: derive target date from `config.replay_date` / `config.session_date` when `target_date is None`.
   - `_run_all_presets()`: pass `per_day_date=replay_date` in replay so the existing per-day filter works.
   - `_write_backtest_execution_state()`: write `execution_state_<replay_date>.json` under the replay session dir.
   - `_live_feed_deadline()`: use `replay_date` + special-session close.
   - `_live_feed_log()`: log `wall_ts` and `sim_ts`.

### 7.2 Live scanner replay

Add `Application.run_live_scanner_replay(config, execution_mode=False)` (and a `runners/live_scanner_replay.py` entry point):

1. Collect live config (`InputHandler.collect(live_mode=True)`) with added replay prompts; force `selected_timeframes = list(TimeFrame.optimizer_set())` as the live scanner does.
2. Build `ReplayClock(replay_date, replay_start_time, replay_speed)`.
3. Build `AsOfHistoricalRepository(DhanRepository(), config)` and inject it via the dependency container (`data_source="dhan_replay"`). Do **not** construct `TradeExecutor` with the raw historical repo; give it the same repo so paper fills are consistent.
4. Scanner loop:
   ```python
   while clock.now() < session_close:
       cfg = replace(config, replay_now=clock.now(), today_only=True)
       export_dir = exports/replay_YYYYMMDD/scanner/scan_HHMM/
       self._live_single_iteration(cfg, export_dir, iteration)
       if executor is not None:
           self._execute_from_export(cfg, executor, base_dir=export_dir,
                                     replay_date=replay_date)
       clock.advance(replay_step_minutes)
       clock.pace_until(clock.now())
   ```
5. Date-aware output and execution:
   - `_print_live_table()` header uses `clock.now()`, not wall clock.
   - `_filter_to_today()` target = `replay_date`.
   - `_resolve_signal_path()`, `_print_active_signal_table()`, `_execute_from_export()` use `replay_date` in filename suffixes and use the replay `base_dir`.
   - `TradeExecutor` state directory = `exports/replay_YYYYMMDD/execution_state/`; state file = `execution_state_<replay_date>.json`. This cannot collide with the real live state.
6. `[3]` replay always uses paper mode. The real `[3] live` path remains unchanged.

### 7.3 Trigger/cadence parity

| Setting | Live today | Replay |
|---|---|---|
| Trigger source | WebSocket tick -> finalized 1m bar | historical 1m bar |
| Trigger clock | wall clock | simulated clock |
| `bar_close` | every trigger TF close | every trigger TF close at simulated time |
| `interval` | `time.monotonic()` | simulated elapsed time |
| `run_until=market_close` | today 15:30 | replay date 15:30 (special session aware) |
| Ctrl+C | stop feed, final snapshot | stop replay, final snapshot |
| Sleep | `time.sleep(0.5)` polling | `clock.pace_until(next_due)` |

---

## 8. Safety rules (must be non-negotiable)

1. **Replay never places orders.**
   - If `replay_enabled` and `EXECUTION_MODE=live`, abort at startup with a clear message.
   - `TradeExecutor` constructed by replay is forced to `paper`; `is_live()` returns `False`.
   - Optionally add a guard in `TradeExecutor.process_scan()`: if `config.replay_enabled`, never call `place_order()`.
2. **Replay never uses the WebSocket.** No `LiveFeedClient`, no Dhan feed credentials required.
3. **Replay never writes into the real live state.**
   - Separate root: `exports/replay_YYYYMMDD/`.
   - Separate execution state directory and date.
4. **No lookahead.** At every scan/trigger, the repository exposes only bars that are fully closed at simulated now. This must be tested explicitly.
5. **Warm-up excludes the replay day.** Fetch through `replay_date - 1` only.
6. **Fail loudly.** Missing data, holiday, future date, bad replay date, or a live-mode collision aborts with a specific message; do not silently fall back to today's snapshot.

---

## 9. Output layout

```
exports/replay_YYYYMMDD/
  replay_run.log                         # wall + simulated timestamps, replay config
  replay_session_summary.csv             # one row per replay scan / backtest iteration
  source_bars_1m.csv                     # bars loaded for the session (audit)
  warmup_1m.csv                          # REST warm-up snapshot (must end before replay date)
  execution_state/
    execution_state_YYYYMMDD.json        # paper-only executor state for the replay date
  feed_backtest/
    run_HHMMSS_presetN_.../
      timeframe_optimization.csv
      signals_<tf>.csv
      trades_<tf>.csv
      top10_trades_all_timeframes.csv
      latest_values.csv
      open_positions.csv
      best_timeframe.txt
    preset_comparison_HHMMSS.csv
  scanner/
    scan_0915/
    scan_0916/
    ...
```

Use `exports/replay_*` (not `exports/live_*`) so replay results are easy to identify and cannot be mistaken for a real session. Apply the existing retention policy (`live_feed_keep_last_runs`) or a replay-specific `replay_keep_last_runs`.

---

## 10. Implementation phases

### Phase 0 - Design sign-off (0.5 day)

- Confirm menu placement: new `[4]` vs a data-source sub-choice.
- Confirm v1 replays bars only (ticks later).
- Confirm scanner replay step default (`1m`) and speed default (`60x`).
- Confirm output root and retention.

### Phase 1 - Clock, config, and date plumbing (0.5-1 day)

- Add `src/services/replay_clock.py` (`RealClock`, `ReplayClock`).
- Add replay fields to `BacktestConfig`.
- Add replay env overrides.
- Inject clock into `Application`; replace live-only `datetime.now()` / `ist_now()` / `ist_today()` call sites listed in Section 3.3.
- Pass replay date/now into `_filter_to_today()`, `_execution_state_date()`, execution state path, and output filenames.
- Tests: clock arithmetic, session boundary, date derivation, defaults unchanged.

### Phase 2 - Replay feed and repositories (1-1.5 days)

- Implement `HistoricalReplayFeed` (load, order, de-dupe, session window, due-bar emission).
- Implement `AsOfHistoricalRepository` (cached 1m/daily frames + as-of slice).
- Extend `LiveFeedRepository` for `session_date` / `as_of`; warm-up must end before the replay date.
- Register `dhan_replay` and replay-configured `dhan_live_feed` in `DependencyContainer`.
- Tests: feed ordering, no forming bar, warm-up boundary, as-of slice, higher-TF resample parity.

### Phase 3 - Live feed backtest replay (1-1.5 days)

- Add replay branch to `Application.run_live_feed_backtest()`.
- Replace market-open prompting with replay validation.
- Use simulated deadline, trigger cadence, and iteration state date.
- Add replay flags to `runners/live_feed_backtest.py`.
- Tests: snapshot replay, incremental replay, all-presets replay, final report on Ctrl+C/end.

### Phase 4 - Live scanner replay + paper executor (1-1.5 days)

- Add `Application.run_live_scanner_replay()`.
- Parameterize `_execute_from_export()` (`base_dir`, `replay_date`).
- Give `TradeExecutor` a replay state directory/date and force paper mode.
- Add `runners/live_scanner_replay.py`.
- Tests: scan loop advances clock, filters to replay date, writes execution state for replay date, refuses live execution.

### Phase 5 - Safety, parity, docs (1 day)

- Add hard paper-only guard and live-mode collision abort.
- Add replay-vs-historical parity integration test on a known date.
- Update `README.md`, `.env.example`, and this plan's runbook.
- Add regression tests proving the historical `[1]` and real live `[2]` paths are unchanged.

**Estimated total:** 4-6 working days.

---

## 11. Testing plan

### Unit tests

- `tests/test_replay_clock.py`
  - `1x` vs `60x` vs `instant` pacing,
  - `advance_to()` never moves backwards,
  - session open/close and special-session handling,
  - `today()` follows the simulated date.
- `tests/test_replay_feed.py`
  - bars emitted in order, no duplicates,
  - no forming bar ever emitted,
  - session window respected,
  - replay ends at the configured end time.
- `tests/test_as_of_repository.py`
  - at `09:30`, 1m data stops at `09:29`;
  - at `15:30`, the full session is available;
  - daily history excludes the replay date before close;
  - no cache contamination between replay dates.
- `tests/test_replay_config.py`
  - defaults preserve existing behaviour;
  - invalid date/holiday/future date rejected;
  - replay + live execution rejected.

### Integration tests

- Replay a known date through the **live feed replay** pipeline and through the **normal historical** pipeline; compare:
  - finalized 1m bars used (must match REST),
  - signals per timeframe,
  - closed trades and PnL,
  - summary/ranking.
  Document any differences caused by live-only rules (e.g. forming-bar exclusion, EOD timing).
- Replay a known date through the **live scanner replay** and assert:
  - each scan sees no future bars,
  - `trades_*.csv` are filtered to the replay date,
  - `execution_state_<replay_date>.json` is created under `exports/replay_*`,
  - `EXECUTION_MODE=live` aborts,
  - no `place_order` call is made.
- Replay with `--speed instant` and with `--speed 60`; outputs must be identical (only timing/log timestamps differ).

### Regression tests

- `[1]` historical run with no replay fields behaves exactly as before.
- Real live `[2]`/`[3]` still use today and the WebSocket path.
- `LiveFeedRepository` live warm-up is unchanged when `replay_enabled=False`.

### Manual acceptance checklist

1. After market close, replay a recent trading date via the menu.
2. Confirm the log shows the replay date and simulated timestamps at the expected cadence.
3. Confirm `warmup_1m.csv` ends before the replay date.
4. Confirm no signal/trade has a timestamp later than the simulated now at the moment it was generated.
5. Confirm reports update on each trigger (incremental) and once at the end (snapshot).
6. Replay a holiday/weekend: clear abort message.
7. Replay with `EXECUTION_MODE=live`: clear abort message, no orders.
8. Run `pytest` and the historical regression run.

---

## 12. Acceptance criteria

1. A past date can be selected for both the live feed backtest and the live scanner when the market is closed.
2. Replay uses historical REST 1m bars (or recorded ticks) and never opens the WebSocket.
3. Warm-up history ends before `replay_date`; the replay date is never visible during warm-up.
4. At any simulated time, no repository call exposes a bar that is not closed by that time.
5. The existing `TimeframeOptimizer` + `BacktestService` run unmodified on replayed data.
6. Incremental and snapshot modes both work; trigger cadence follows the simulated clock.
7. `today_only` metrics, trade filters, execution state, and output filenames use `replay_date`, not the real date.
8. `[3]`-style replay is paper-only; the process aborts if live execution is requested.
9. Replay outputs live under `exports/replay_YYYYMMDD/` and cannot collide with real live state.
10. Replay results match a normal historical run on the same date, except for documented live-only timing differences.
11. Existing historical and real-time live flows are unchanged (regression tests pass).
12. Weekend/holiday/future/missing-data cases fail with clear messages.

---

## 13. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Lookahead: repository returns the whole day | Replay looks perfect, results are fake | As-of slice at the repository boundary; warm-up excludes replay day; explicit tests |
| Real order placement during replay | Financial loss | Force paper mode; abort on `EXECUTION_MODE=live`; guard in `TradeExecutor` |
| Real-clock leakage | Wrong "today" bias, forming bars, filters, state files | Clock injection audit of live-only call sites; integration test asserts replay date |
| State collision with real live run | Corrupted live execution state | Separate `exports/replay_*` tree and state directory |
| Missing/incomplete 1m data | Wrong bars or empty session | Preflight data validation; abort with a clear message; optional REST reconcile for tick replay |
| Replay slower than trigger cadence | Missed triggers | Coalesce triggers like live mode; allow `instant`; warn on overrun |
| REST rate limits when loading a full day plus warm-up | Fetch failures | One-time fetch per date, repository cache per replay date, existing rate limiter |
| Holiday/special session mismatch | Wrong session window | Use `is_trading_day()` and `get_special_session()` for the replay date |
| Timezone conversion errors | Wrong buckets | Use `IST` everywhere; derive simulated now from bar timestamps, not wall clock |
| Replay outputs confused with real live outputs | Misleading operations | Separate directory prefix and session summary header |
| Multi-day replay scope creep | Larger implementation | v1 single date; multi-day is a follow-up |

---

## 14. Workaround before replay mode (historical note)

Before replay mode was implemented, there was no supported way to run the live scanner or WebSocket live-feed loop against a historical date. The closest existing options were:

- **Historical backtest on a past date:** `python main.py` -> `[1]` -> `[C]` -> choose "From date / To date". This runs the same strategy/backtest engine, but with `live_mode=False`; it does not exercise the live-only pipeline (incremental triggers, forming-bar suppression, live tables, executor).
- **Live feed snapshot after hours:** `python main.py` -> `[1]` -> `[C]` -> `[2] Live market feed`. If the market is closed, `run_live_feed_backtest()` runs a one-shot snapshot on the latest REST data (`src/application.py:842-846`). It is still today-only.
- **Live scanner after hours:** `python main.py` -> `[2]` or `[3]`. It loops on today's REST data (`src/application.py:1346-1389`); selecting a past date is not supported.

The Replay mode described above closes this gap while keeping all existing behaviour intact.

---

## 15. Open questions

1. Should replay be a new top-level menu item `[4]`, or a sub-choice inside `[1]`/`[2]`/`[3]` when the market is closed?
2. Is `60x` the right default replay speed, or should the default be `instant`?
3. Should replay support a date range (multiple consecutive sessions) in v1, or strictly one date?
4. Should tick replay be part of v1, or deferred until bar replay is validated?
5. Should the replay session summary include the warm-up backtest metrics as a separate "context" table?
6. Should replay allow the current date after market close (useful for post-session review), or strictly past dates only? Recommendation: allow today after close, because the data is complete.
7. How many replay run directories should be retained (`replay_keep_last_runs`)?
8. Should scanner replay step be fixed at 1 minute, or configurable down to the smallest selected timeframe?
