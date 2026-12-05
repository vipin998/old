# Live Market Feed Backtest Plan

**Status:** Draft (planning only, no code changes yet)
**Scope:** When the user selects `[1] Backtesting (historical data)` -> `[C] Custom (full manual setup)`, allow the system to source data from the **live market over WebSocket** (DhanHQ MarketFeed v2) and run the **same backtesting logic** that is used for historical REST data.

---

## 1. Goal

Add a second data source to the custom backtesting flow:

| Data source | Transport | Use case |
|---|---|---|
| `historical` (default, existing) | DhanHQ REST (`intraday_minute_data`, `historical_daily_data`) | Existing behavior, unchanged |
| `live_feed` (new) | DhanHQ WebSocket (`dhanhq.MarketFeed`, version `v2`) + REST warm-up/reconciliation | Run the full backtest engine on today's live-built candles |

The backtest pipeline must remain identical in both cases: same strategy, indicators, warm-up, ATR/SL/TP, MTF anchors, trade management (trailing, breakeven, partial exits, EOD), stability engine, preset comparison, and CSV exports.

**Non-goals for v1:**
- No real orders are placed. This is read-only market data + backtesting.
- No change to `[2] Live Scanner (scan only)` or `[3] Live Scanner + Auto-Execute`.
- No tick-level backtesting (the engine remains bar-based).
- No intra-bar path simulation beyond the existing backtest rules.

---

## 2. Current Flow (as-is)

1. `main.py:7-20` prints the top-level menu and calls `Application.run_timeframe_optimization()` for `[1]`.
2. `src/ui/input_handler.py:156` offers templates and `[C] Custom (full manual setup)`.
3. Custom flow collects dates (or `days`), plan, presets, risk settings, features, etc., and builds a `BacktestConfig` (`src/models/backtest_config.py`).
4. `Application.run_timeframe_optimization()` (`src/application.py:49`) validates config and calls `TimeframeOptimizer.optimize()`.
5. `TimeframeOptimizer` fetches REST data through `DhanRepository.fetch_intraday()` / `fetch_daily()` (`src/repositories/dhan_repository.py:469`), resamples to every timeframe, merges MTF anchors, generates signals, and calls `BacktestService.run()` (`src/services/backtest_service.py:802`).
6. Results are printed and exported by `_print_and_save()` / `_run_all_presets()`.

**Gap:** the repository only knows how to fetch completed historical ranges; there is no streaming data source and no live candle builder.

---

## 3. Proposed UX Flow

```
=== EMA 9/15 Backtesting Framework ===
[1] Backtesting (historical data)
[2] Live Scanner (scan only)
[3] Live Scanner + Auto-Execute (paper/live)
Choose [1/2/3] default 1: 1

--- Run Template ---
  [1] Intraday Extended Optimize
  ...
  [C] Custom (full manual setup)
Choose template [1-4/C] default 1: C

--- Data Source ---
  [1] Historical REST (default)
  [2] Live market feed (WebSocket)
Choose data source [1/2] default 1: 2

  Warm-up days from history (default 5): 5
  Live feed mode [snapshot/incremental] default incremental: incremental
  Recompute on [bar_close/interval] default bar_close: bar_close
  Trigger timeframe (default smallest selected TF): 1m
  Run until [market_close/manual] default market_close: market_close
```

Behavior:
- `[1]` keeps the existing prompts and code path exactly as it is.
- `[2]` skips the "Days back / From date" prompts. It computes:
  - `start_date = today - warmup_days`
  - `end_date = today`
  - `today_only = True` (metrics and exports default to today's session)
  - `live_mode = True`
  - `data_source = "dhan_live_feed"` (new value)
- If the market is closed when the run starts, print a clear message and offer:
  - wait for the next session open, or
  - exit, or
  - run a one-shot snapshot on the latest available data (today's REST data).
- `Ctrl+C` stops the feed, flushes bars/ticks to disk, and runs a final backtest on the captured session before exit.

---

## 4. Live Feed Modes

| Mode | Behavior | Recommended for |
|---|---|---|
| `snapshot` | Connect, collect bars until session close, then run the backtest once on the full session | Clean end-of-day result, lowest CPU |
| `incremental` | Re-run the backtest every time a trigger bar closes (or every N seconds), updating the report | Monitoring a strategy intraday |

Defaults:
- `live_feed_mode = incremental`
- `live_feed_recompute_on = bar_close`
- `live_feed_trigger_tf = smallest selected timeframe`
- `live_feed_run_until = market_close`

**Performance guard:** only one backtest job may run at a time. If a new trigger arrives while one is running, coalesce it into a single pending trigger (drop intermediate triggers, keep the latest). If a run takes longer than the feed interval, print a warning and automatically degrade to `snapshot`-style periodic runs (or make `interval` mode explicit).

**Preset scope:**
- v1 supports `single preset` and `[0] Run ALL presets`.
- For `[0]`, reuse the existing `_run_all_presets()` ranking/stability logic, but disable per-scan session archiving and winner-history increments (see Section 7.5).
- `plan=optimize` remains a post-session action on the captured CSVs. Do not run parameter optimization on partial live data.

---

## 5. Architecture

```
main.py
  -> Application.run_timeframe_optimization()
       -> InputHandler.collect()                     (new live-feed prompts)
       -> DataSource factory                          (new: dhan_live_feed)
            -> LiveFeedRepository                     (new; duck-types DhanRepository)
                 -> DhanRepository                    (existing; warm-up + reconciliation)
                 -> LiveFeedClient                    (new; Dhan MarketFeed WebSocket)
                 -> LiveBarStore / LiveBarBuilder     (new; ticks -> 1m bars)
       -> TimeframeOptimizer.optimize()               (unchanged)
            -> BacktestService.run()                  (unchanged)
       -> Application report/export                   (mostly unchanged)
```

### 5.1 New components

| Component | File | Responsibility |
|---|---|---|
| `LiveFeedClient` | `src/repositories/live_feed_client.py` | Wrap `dhanhq.MarketFeed` v2 in a daemon thread, push normalized ticks into a thread-safe queue, reconnect with backoff, expose health/status |
| `LiveBarStore` | `src/services/live_bar_store.py` | Thread-safe in-memory store: tick log, 1m bars, session metadata; append-only disk persistence |
| `LiveBarBuilder` | `src/services/live_bar_builder.py` | Convert ticks into finalized 1m bars, dedupe, handle out-of-order ticks, volume deltas, session reset |
| `LiveFeedRepository` | `src/repositories/live_feed_repository.py` | Implement `fetch_intraday()` / `fetch_daily()` / `fetch_data()` against the live store, delegating history to `DhanRepository` |
| `LiveFeedBacktestRunner` | `runners/live_feed_backtest.py` | Optional headless entry point, mirrors `runners/live_executor.py` |

### 5.2 Modified components

| File | Change |
|---|---|
| `src/ui/input_handler.py` | Add data-source selection inside `[C] Custom`; build live-feed config fields |
| `src/models/backtest_config.py` | Add live-feed config fields (Section 6) |
| `src/factories/dependency_container.py` | `repository("dhan_live_feed")` returns `LiveFeedRepository` |
| `src/application.py` | Add `run_live_feed_backtest()` orchestration; reuse report/export helpers |
| `src/repositories/__init__.py` | Export new repository/client |
| `src/services/__init__.py` | Export new bar store/builder |
| `.env.example` | Document new env vars |
| `README.md` | Document the new flow (brief section) |

### 5.3 What should not change

- `src/strategies/ema_strategy.py`
- `src/services/backtest_service.py`
- `src/services/timeframe_optimizer.py` (unless a preloaded-frames fast path is added later)
- `src/services/performance_analyzer.py`
- `src/stability_engine.py`

Keeping the optimizer/backtester untouched preserves existing behavior and regression tests.

---

## 6. Configuration Additions

Add to `BacktestConfig` (defaults preserve current behavior):

| Field | Default | Purpose |
|---|---|---|
| `live_feed_enabled` | `False` | Master switch |
| `live_feed_mode` | `"incremental"` | `snapshot` or `incremental` |
| `live_feed_warmup_days` | `5` | REST history before streaming |
| `live_feed_feed_mode` | `"quote"` | `ticker`, `quote`, or `full` |
| `live_feed_trigger_tf` | `"1min"` | Backtest trigger timeframe |
| `live_feed_recompute_on` | `"bar_close"` | `bar_close` or `interval` |
| `live_feed_recompute_interval_sec` | `60` | Used when `recompute_on=interval` |
| `live_feed_run_until` | `"market_close"` | `market_close`, `manual`, or `HH:MM` |
| `live_feed_use_rest_reconcile` | `True` | Replace tick-built bar with official 1m REST bar at close |
| `live_feed_rest_reconcile_retries` | `2` | Reconciliation retries |
| `live_feed_stale_tick_timeout_sec` | `30` | Warn/reconnect when no ticks arrive |
| `live_feed_reconnect_max_attempts` | `10` | Reconnect cap |
| `live_feed_reconnect_backoff_sec` | `2` | Initial reconnect delay |
| `live_feed_reconnect_backoff_max_sec` | `60` | Backoff cap |
| `live_feed_persist_ticks` | `True` | Write raw tick CSV for replay |
| `live_feed_persist_bars` | `True` | Write `bars_1m.csv` incrementally |
| `live_feed_reconcile_tolerance_pts` | `0.05` | Warn on REST vs tick-bar mismatch |
| `live_feed_max_memory_bars` | `20000` | Safety cap for the in-memory 1m frame |

Environment overrides in `.env` (read via `os.getenv` like the live executor):

```ini
LIVE_FEED_MODE=incremental
LIVE_FEED_WARMUP_DAYS=5
LIVE_FEED_FEED_MODE=quote
LIVE_FEED_TRIGGER_TF=1min
LIVE_FEED_RECONNECT_MAX=10
LIVE_FEED_STALE_TIMEOUT_SEC=30
LIVE_FEED_PERSIST_TICKS=true
```

---

## 7. Detailed Design

### 7.1 Feed client (DhanHQ MarketFeed v2)

Use `dhanhq.MarketFeed` (already available via `dhanhq>=2.2.0`; `websockets` comes as a dependency).

- Subscription tuple: `(exchange_segment_id, security_id, request_code)`.
  - Map `DHAN_EXCHANGE_SEGMENT` (e.g. `IDX_I`, `NSE_FNO`) to the SDK's numeric constants (`MarketFeed.IDX = 0`, `MarketFeed.NSE_FNO = 2`, etc.).
  - Request codes: `Ticker=15`, `Quote=17`, `Full=21` (v2 supports these three).
- Default to `Quote` (17): it carries LTP, cumulative day volume, and day OHLC - enough to build candles and volume deltas. Use `Full` only if OI/depth is explicitly needed; `Ticker` lacks volume and OHLC.
- Runtime pattern:
  - `feed = MarketFeed(dhan_context, instruments=[(segment, security_id, MarketFeed.Quote)], version="v2", on_message=..., on_error=..., on_close=...)`
  - `feed.start()` runs the WebSocket in a daemon thread.
  - `on_message` only parses/normalizes and puts a `Tick` into a `queue.Queue`; it must not run the backtest.
  - The main thread (or a dedicated bar-builder thread) consumes the queue.
- Normalize every message into a `LiveTick`:
  ```
  recv_ts_ist   # datetime.now(IST) at receive time
  exchange_ts   # today's date + LTT (SDK returns UTC HH:MM:SS) converted to IST
  ltp, volume_cum, open, high, low, close_prev
  packet_type
  ```
- Clock/date caveat: the SDK's `process_quote()` returns `LTT` as a UTC **time string only** (`marketfeed.py:521`). Build `exchange_ts` by combining it with the current IST date and converting UTC -> IST. Use `recv_ts_ist` as the fallback; log a warning if they diverge by more than a few seconds.
- Health:
  - If no tick arrives for `live_feed_stale_tick_timeout_sec`, log a warning and reconnect.
  - Handle SDK disconnect codes 805-809 (active-connection limit, data subscription required, expired token, invalid client, auth failure). Token expiry must abort with an explicit message; do not silently retry forever.
- Only one `MarketFeed` instance per process. Close it on exit/Ctrl+C.

### 7.2 Bar builder (ticks -> 1m bars)

Rules:
- Bucket by exchange time: `bucket_start = ts.floor("1min")`; the bar is **closed** when a tick for a later bucket arrives or the wall clock reaches `bucket_start + 1min`.
- OHLC: first LTP as open, max/min of LTP as high/low, last LTP as close.
- Volume: `Quote.volume` is cumulative day volume. Bar volume is the sum of non-negative deltas:
  - `delta = volume_cum - previous_volume_cum`
  - if `delta < 0`, treat as a session reset/glitch and use the current cumulative value once, then resume deltas.
- Duplicate ticks: ignore identical `(exchange_ts, ltp, volume_cum)` tuples.
- Out-of-order ticks: if `exchange_ts < last_bar_start`, drop and count them; never rewrite a finalized bar.
- Session boundaries: reset the bucket on date change and on special sessions (`src/services/ist_timezone.py:get_special_session`). Do not merge across days.
- Finalized bars are appended to `LiveBarStore`; the forming bar is **never** exposed to the backtest. `identify_forming_bars()` already supports this contract (`src/services/pandas_guard.py:242`).
- Same-bar completion parity with REST: keep `closed="right", label="right"` when resampling, matching `TimeframeOptimizer._resample()` (`src/services/timeframe_optimizer.py:23`).

Reconciliation (recommended default):
- At each 1m bar close, optionally call `DhanRepository.fetch_intraday(bar_date, bar_date, 1, config)` (cached/rate-limited) and replace the tick-built bar with the official OHLCV bar if it matches within `live_feed_reconcile_tolerance_pts`.
- Dhan's last minute may not be available immediately. Retry `live_feed_rest_reconcile_retries` times with small backoff; on failure, keep the tick-built bar and log `[LIVE-FEED] reconciliation skipped`.

Storage / performance:
- Keep a Python list of tuples for appends, then materialize a DataFrame on demand with `pd.DataFrame(...)`; avoid repeated `pd.concat` in the tick path.
- Append to `bars_1m.csv` on every finalized bar (if `live_feed_persist_bars`).
- Optional raw tick log: `ticks_YYYYMMDD.csv` with `recv_ts_ist, exchange_ts, ltp, volume_cum, packet_type`.
- Enforce `live_feed_max_memory_bars`; when exceeded, drop the oldest **warm-up** bars only (never today's session bars) or stop with a clear error.

### 7.3 Live repository

`LiveFeedRepository` implements the same duck-typed methods used by `TimeframeOptimizer`:

```python
class LiveFeedRepository:
    def __init__(self, historical_repo, bar_store, config): ...

    def fetch_intraday(self, from_date, to_date, interval, config=None):
        # interval == 1  -> history_1m + live_1m (finalized only)
        # interval == 60 -> resample(merged_1m, "60min")
        # else           -> resample(merged_1m, f"{interval}min")

    def fetch_daily(self, from_date, to_date, config=None):
        # historical daily up to yesterday via DhanRepository,
        # plus today's completed daily bar only after market close
        # (or today's partial daily bar marked as forming when config allows)

    def fetch_data(self, config):
        # same behavior as DhanRepository.fetch_data()
```

Warm-up:
- On startup, fetch 1m data from `start_date` (today minus `live_feed_warmup_days`) through the latest available REST timestamp via `DhanRepository`.
- Then start the feed and append live bars. Deduplicate by timestamp, keeping the REST bar for overlapping finalized minutes (better OHLCV fidelity) unless reconciliation says otherwise.
- Keep the warm-up boundary explicit in logs so the report can distinguish `warmup_bars` from `session_bars`.

`today_only`:
- Default `True` for live-fed runs: indicators use warm-up history, but trades/metrics/CSVs are filtered to today (existing `Application._filter_to_today()` behavior).
- Option `include_warmup_trades=false` by default; if enabled, report both warm-up and session metrics.

### 7.4 Applying "all the backtesting logic"

After each trigger, invoke the existing pipeline exactly as the historical path does:

```python
app = Application()
cfg = replace(config, live_mode=True, today_only=True, data_source="dhan_live_feed")
# single preset
app.run_live_feed_iteration(cfg)   # wraps optimizer.optimize + report/export
# or all presets
app._run_all_presets(cfg, live_mode=True)  # with per-scan side effects disabled
```

Required refactor (small, surgical):
- Extract the current print/export/report portion of `_run_all_presets()` into a reusable method, or add a `per_scan_side_effects=False` parameter so live-fed iterations do not:
  - re-archive old sessions (`archive_old_sessions`),
  - re-run stability isolation tests,
  - re-increment `preset_winner_history_*.csv` / open-position winner history every minute,
  - copy winner files repeatedly.
- Add `Application.run_live_feed_backtest(config)` that owns:
  1. warm-up fetch,
  2. feed + bar builder lifecycle,
  3. trigger loop,
  4. per-iteration backtest + report,
  5. final flush + final report,
  6. graceful shutdown.
- Trigger condition:
  - `bar_close`: when the `live_feed_trigger_tf` bar finalizes.
  - `interval`: every `live_feed_recompute_interval_sec`, regardless of bar close, but still only on finalized bars.
- If the user chose `snapshot`, run the pipeline once after the session closes or after `Ctrl+C`.

Backtesting parity checklist (must all remain true):
- Strategy/indicator code unchanged.
- Warm-up enforcement unchanged.
- MTF anchors computed from warm-up + live frames, with the same `htf_backtest_live_parity`/`htf_lag_bars` rules.
- Forming bars excluded via `live_mode=True` -> `identify_forming_bars()` -> strategy suppression (`src/strategies/ema_strategy.py:875`).
- EOD behavior uses the existing live-mode path (`eod_close`/`eod_exit_mode`); no double EOD close.
- No lookahead: only finalized bars are appended, `merge_asof(direction="backward")`, resample `right/right`.
- Costs/slippage/trailing/breakeven/partial exits unchanged.

### 7.5 Session/output layout

```
exports/live_feed_YYYYMMDD/
  ticks_YYYYMMDD.csv                 # optional raw replay log
  bars_1m.csv                        # finalized 1m bars, append-only
  warmup_1m.csv                      # REST warm-up snapshot (audit)
  run_HHMMSS_<preset>/
    timeframe_optimization.csv
    signals_<tf>.csv
    trades_<tf>.csv
    top10_trades_all_timeframes.csv
    best_timeframe.txt
    latest_values.csv
  preset_comparison_HHMMSS.csv       # for [0] Run ALL presets
  open_positions_all_presets.csv
  open_positions_preset_summary.csv
  live_feed_session_summary.csv      # final consolidated session result
  live_feed_run.log                  # feed health, reconnect, reconciliation events
```

Keep the last N run directories configurable (or overwrite the latest) to avoid disk growth during `incremental` mode.

---

## 8. Implementation Phases

### Phase 0 - Design sign-off (0.5 day)
- Confirm UX prompts, defaults, and whether `[0] Run ALL presets` is in v1 scope.
- Confirm no order placement and no changes to modes `[2]`/`[3]`.
- Confirm output directory and retention policy.

### Phase 1 - Config + menu plumbing (0.5-1 day)
- Add config fields (Section 6) to `src/models/backtest_config.py`.
- Extend `[C] Custom` in `src/ui/input_handler.py`:
  - data-source prompt,
  - warm-up days, feed mode, trigger TF, run-until.
- Set `data_source="dhan_live_feed"`, `live_mode=True`, `today_only=True`, `start_date/end_date` from warm-up data.
- Add validation: live feed requires valid Dhan credentials + data API subscription; reject `plan=optimize`.
- Tests: config construction, invalid combinations, defaults unchanged for historical path.

### Phase 2 - Feed client and bar builder (1.5-2 days)
- Implement `LiveFeedClient` (MarketFeed v2, callbacks, queue, reconnect/backoff, health).
- Implement `LiveBarStore` and `LiveBarBuilder` (1m finalization, volume deltas, dedupe, out-of-order handling, session reset, persistence).
- Add unit tests with synthetic ticks:
  - one bar from multiple ticks,
  - bucket rollover,
  - duplicate/out-of-order ticks,
  - cumulative volume reset,
  - flat/no-trade minute,
  - date rollover and special session.
- Manual smoke test against live market during market hours (or replay a recorded tick CSV when closed).

### Phase 3 - Live repository + optimizer integration (1-1.5 days)
- Implement `LiveFeedRepository` with warm-up + live merge.
- Wire `DependencyContainer.repository("dhan_live_feed")`.
- Verify `TimeframeOptimizer.optimize()` runs unmodified against the live repository for all selected timeframes.
- Add reconciliation with REST 1m bars and mismatch logging.
- Tests: repository merge/dedup, resample parity against historical-only run on the same final data.

### Phase 4 - Orchestration + reporting (1-1.5 days)
- Add `Application.run_live_feed_backtest()` and iteration wrapper.
- Refactor `_run_all_presets()` side effects behind a flag.
- Implement trigger loop with coalescing, runtime guard, and graceful `Ctrl+C` final run.
- Persist session summary and run log.
- Tests: trigger firing, coalescing, final snapshot on shutdown.

### Phase 5 - Resilience + docs (0.5-1 day)
- Token expiry, reconnect cap, stale-feed detection, market-closed handling, holiday/special-session handling.
- Document `.env`, menu flow, outputs, limitations in `README.md` and `.env.example`.
- Add a replay script/test that feeds a recorded tick CSV through the bar builder and reproduces the same backtest output.

### Phase 6 - Optional headless runner (0.5 day)
- `runners/live_feed_backtest.py` with env/arg overrides, mirroring `runners/live_executor.py`.
- Useful for scheduled tasks and long-running sessions.

**Estimated total:** 5-7 working days.

---

## 9. Failure Handling Matrix

| Failure | Detection | Behavior |
|---|---|---|
| WebSocket disconnect | SDK `on_close` / closed state | Backoff reconnect up to `live_feed_reconnect_max_attempts`; resume subscription; keep collecting |
| Expired token | SDK code 807 / auth failure | Abort with explicit message; flush captured bars; run final backtest on what exists |
| Data API not subscribed | SDK code 806 | Abort with message: enable Dhan data APIs |
| No ticks for N seconds | `live_feed_stale_tick_timeout_sec` | Warn, reconnect; if repeated, stop and run final snapshot |
| REST reconciliation fails | API error/timeout | Keep tick-built bar, log, continue |
| Out-of-order/duplicate ticks | Timestamp/volume checks | Drop duplicates; drop or flag out-of-order |
| Backtest slower than trigger | Runtime measurement | Coalesce triggers; warn; optionally switch to periodic mode |
| Market closed / holiday | `is_market_open`, `is_trading_day` | Prompt wait/exit/snapshot; never spam empty runs |
| Memory growth | `live_feed_max_memory_bars` | Compact/drop warm-up-only bars; stop with clear error if still exceeded |
| Ctrl+C | KeyboardInterrupt | Stop feed, flush, run final backtest, write summary |

---

## 10. Testing Plan

### Unit tests (pytest)
- `tests/test_live_bar_builder.py`
  - tick -> 1m OHLCV correctness,
  - bar rollover and finalization,
  - volume delta handling and reset,
  - duplicate/out-of-order ticks,
  - date/session rollover.
- `tests/test_live_feed_repository.py`
  - warm-up + live merge dedup,
  - resample parity (`1min`, `5min`, `15min`, `1h`),
  - `fetch_daily` includes today only after close,
  - no forming bar leaks.
- `tests/test_live_feed_config.py`
  - defaults unchanged for historical mode,
  - live mode sets `live_mode/today_only/data_source`,
  - invalid combos rejected.

### Integration tests (recorded feed replay)
- Record a small tick CSV from a live session (or generate a synthetic session).
- Replay through `LiveBarBuilder` -> `LiveFeedRepository` -> `TimeframeOptimizer` -> `BacktestService`.
- Compare against a historical backtest on the same finalized 1m data:
  - identical signals/trades/PnL per timeframe (or documented differences only from tick-vs-REST candle reconciliation).
- Verify exports and `preset_comparison` are produced.

### Manual acceptance
- Run `[1] -> [C] -> [2] Live market feed` before open, during open, and after close.
- Verify:
  - warm-up rows are present,
  - no signals on the forming bar,
  - reports update on each trigger in `incremental` mode,
  - reconnect works by forcing a network drop,
  - Ctrl+C produces a final report,
  - historical `[1]` path is unchanged (regression run).

---

## 11. Acceptance Criteria

1. `[1] -> [C]` shows a data-source choice; choosing historical behaves byte-for-byte like today.
2. Choosing live feed requires warm-up days and connects using DhanHQ MarketFeed v2.
3. All selected timeframes are built from finalized 1m bars and resampled with `closed="right", label="right"`.
4. The existing `TimeframeOptimizer` + `BacktestService` run unmodified on live-fed data.
5. Forming bars never produce signals or trades.
6. Incremental reports update on the trigger schedule; snapshot reports run once at the end.
7. Warm-up history is visible in logs/exports and excluded from `today_only` metrics by default.
8. Feed disconnect/reconnect, stale data, token expiry, holiday/market-closed, and Ctrl+C are handled without corrupting outputs.
9. Raw ticks and finalized bars are persisted for replay/audit.
10. No orders are placed in any code path.

---

## 12. Risks and Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Tick-built candles differ from exchange candles | Signal/PnL drift | Default REST reconciliation at bar close; log mismatches > tolerance |
| SDK LTT is UTC time-only | Timestamp shift / wrong buckets | Combine with IST date + UTC->IST conversion; cross-check receive time |
| Running 30+ presets each minute is heavy | Missed triggers, CPU spikes | Coalesce triggers; start with single preset; make all-presets optional; warn on overrun |
| Reconnect storms / duplicate subscriptions | API limits, duplicated ticks | Single feed instance; dedupe ticks; capped exponential backoff |
| Token expiring mid-session | Lost data window | Detect 807, abort cleanly, run final snapshot |
| Memory growth over long sessions | OOM | Append-only storage + bounded in-memory frame; drop warm-up-only rows |
| Partial data at session edges | Misleading metrics | Keep `today_only`, EOD live path, session composition logs, and `is_forming` exclusion |
| Dhan data API subscription absent | No ticks | Preflight check with clear error before starting |
| Output directory growth in incremental mode | Disk usage | Retention policy or overwrite-latest per preset |

---

## 13. Open Questions

1. Should `[0] Run ALL presets` be supported from day one, or should v1 require a single preset for live-fed backtests?
2. Default trigger: smallest selected timeframe (usually `1m`) or a fixed `5m` to reduce CPU?
3. Should warm-up trades be included in exported CSVs (default: no, `today_only=True`)?
4. Retention: keep every incremental run, keep last N, or overwrite the latest per preset?
5. Should live-fed mode also record a feed replay file by default (recommended yes)?
6. Should the feed subscribe with `Quote` (default) or `Full` (OI/depth) based on user preference?
7. Should the final session summary include the historical warm-up backtest as a separate "context" table?

---

## 14. Rollout

1. Merge behind `live_feed_enabled=False`; historical path untouched.
2. Ship Phase 2 with a recorded/replay harness first (works outside market hours).
3. Enable the menu option for paper/internal use; collect one week of live-fed vs historical-parity reports.
4. Promote to default available option after parity checks pass.
5. Keep the headless runner as the recommended path for scheduled sessions.
