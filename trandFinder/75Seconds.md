# 75Seconds.md — Corrected Performance Requirements for the EMA 9/15 Sweep

**Status:** Requirements / design specification only. No performance or trading-logic
changes are implemented by this document.

**Scope:** the `trandFinder` EMA 9/15 strategy pipeline used by **live market
sessions** (`DATA_MODE=LIVE`, WebSocket ticks) and historical tick replay
(`DATA_MODE=HISTORICAL`, same session loop), especially the all-presets sweep
that currently takes roughly **75–90 seconds** per full scan. **All requirements
in this document apply to both live market and replay.** Replay is a
deterministic validation harness, not a separate implementation: live-only
mode, trigger, tick-ingest, reconcile, forming-bar and option-bridge semantics
must remain intact.

**Primary rule:** reduce wall-clock time **without changing any trading output** —
signals, patterns, HTF alignment, regimes, entry/exit timestamps, SL/TP, trades,
P&L, execution-ledger state, or export contracts — in either live or replay mode.

---

## 1. Verified baseline and benchmark definition

### 1.1 What the current pipeline actually measures

Live and replay run the same `_run_live_feed_session` → `_run_live_feed_iteration`
→ `_iteration_body` path; only the tick source/clock transport differs. The
deterministic baseline below comes from replay because a full live all-presets
day has not yet been profiled by stage; live must be measured separately for
acceptance (see §1.2 and §1.3).

`exports/replay_20261228/live_feed_run.log` (2026-12-28 replay) records:

| Scan type | Observed duration |
|---|---:|
| Full all-presets scans `#1–#24` | **83.65–88.05 s** each |
| Full-refresh scan `#41` | **89.20 s** |
| Full-refresh scan `#61` (20-scan refresh) | **92.23 s** |
| Stable-winner-skip scans (`#42–#59`, 3 presets) | 12.67–13.28 s |
| Later skip-optimized scans (`#62–#70`, 3 presets) | 8.83–9.02 s |
| One-preset/skip-optimized scans (`#25–#40`) | 4.68–4.90 s |

The generic statement “full replay ~75 seconds” is therefore an approximation.
The code-verified baseline for a **full sweep** in that replay is **~84–88 s**,
with periodic refreshes up to **~92 s**. The `run_152000_all_presets` result
(8.83 s, 3 presets) is **not** a full-sweep baseline because the stable-winner
skip optimization was active (`stable_winner=3`, `LIVE_SKIP_PRESETS_ENABLED`
default enabled).

### 1.2 Required benchmark definition (live + replay)

Every before/after measurement must record:

1. Mode (`LIVE` or `HISTORICAL` replay), exact command/config, date/session
   window, replay start/end if replay, trigger timeframe
   (`live_feed_trigger_tf`) and trigger mode (`bar_close`/`interval`), run plan
   (`single`/`gradual`/all presets), and preset selection.
2. Whether preset skipping is disabled (`LIVE_SKIP_PRESETS_ENABLED=false`) so
   “all presets” means all runnable presets, not the 1–3 preset skip set.
3. Warm-up data source and size, number of 1m/1h/1d rows, live-bar/bar-store
   count at scan start, whether the scan is cold or warmed, and data revision
   (last finalized bar timestamp/row count).
4. Machine CPU count, RAM, Python/pandas/NumPy versions, and process/worker
   count.
5. Wall time per scan, stage breakdown, cache hit/miss/row counts, and **live
   trigger coalescing**: whether `backtest took ...s, longer than trigger
   interval ...` occurred in `live_feed_run.log` or `live_feed_session_summary.csv`.
6. Log bytes/lines written and exported file count/bytes.

Performance targets are **goals**, not guaranteed results:

| Stage | Baseline | Target |
|---|---:|---:|
| Full all-presets sweep (replay baseline) | ~84–88 s (2026-12-28 replay; user ~75 s) | < 45 s |
| After shared data/resample cache | measure in replay + live | < 30 s |
| After indicator/HTF/export/log optimization | measure in replay + live | < 25 s |
| After safe parallelism (if still needed) | measure in replay + live | 15–25 s |

**Live target rule:** the full sweep must finish comfortably faster than the
configured live trigger interval (e.g. < 60 s for a `1min` trigger and well
below 300 s for a `5min` trigger) so triggers do not coalesce and early
execution-state publishing is not delayed. Replay is required for deterministic
before/after equivalence; a live-session measurement is required for final
acceptance of live defaults and must report any coalesced triggers, missed
polling/pacing delay, or latency added to tick/bar handling.

Do not present skip-optimized 3-preset scans (~9 s) or single-preset scans
(~5 s) as achieving these targets. Report them separately.

### 1.3 Live-market applicability requirements

**All live execution paths are in scope, not just replay/all-presets.** The
optimizations must be implemented in the shared runtime layers so they apply to
every live trigger/mode:

| Live path | Code path | Requirement |
|---|---|---|
| Live WebSocket incremental session | `DATA_MODE=LIVE` → `LiveFeedClient`/`LiveFeedDriver` → `_run_live_feed_session` | Freeze per-trigger snapshot; non-blocking feed loop; revision-keyed refresh |
| Live single-preset plan | `SingleRunMixin._run_single` → `optimizer.optimize` | Same shared snapshot/data/feature cache; no per-call refetch/resample waste |
| Live gradual plan | `SingleRunMixin._run_gradual` → per-stage `optimizer.optimize` | Snapshot/cache reused across stages within the same scan (still frozen to one revision) |
| Live all-presets sweep | `_run_all_presets` / `_run_preset_row` → per-preset `optimizer.optimize` | Shared per-scan snapshot/features across presets; optional safe parallel workers |
| Live closed-market/snapshot one-shot | `_run_live_feed_iteration(..., snapshot)` | Same snapshot/cache/profiling/export semantics as incremental live |
| Historical replay validation | `DATA_MODE=HISTORICAL` using the same session loop | Deterministic correctness/perf comparison harness for the live path |

In particular, a cache/pool created only inside `preset_sweep.py` is **not
sufficient**: `single_run.py::_run_single` and `_run_gradual` call
`optimizer.optimize` directly in live mode and must receive the same frozen
snapshot/cache/pool lifecycle.

- `engine/live_feed_runner.py::_run_live_feed_session` polls the driver and
  calls `_run_live_feed_iteration` synchronously when a trigger fires; it logs a
  warning when a backtest takes longer than the trigger interval. Performance
  work must reduce that blocking scan time without dropping ticks/bars,
  changing trigger selection, or delaying `LiveFeedDriver.poll()`/`pace()` or
  the final iteration.
- Live `LiveBarStore`/warm-up data changes during a session:
  `LiveFeedRepository` merges warm-up + live bars on each `fetch_intraday`.
  Every scan must use a **consistent frozen snapshot** pinned at scan start;
  new bars arriving during/after the scan must be picked up by the next scan
  when its data revision changes. Never serve stale pre-scan data, and never
  mutate a snapshot while a scan is consuming it.
- Live-only semantics must be preserved exactly: forming-bar exclusion
  (`identify_forming_bars` using the live/replay wall clock and
  `live_only_closed_bars`/`live_eod_early_resolve_seconds`), Dhan REST
  reconcile behavior, warm-up truncation/seed behavior, session-date handling,
  `htf_today`/anchor date semantics, and daily-today bar construction.
- Preserve the live fast path that publishes the stable winner's
  `execution_state_<date>.json` early after its preset row completes (subject to
  the incumbent guard) so the option bridge sees exits before the full sweep
  finishes. Caching/batching/parallelism must not defer execution-state writes
  until the end of a long sweep.
- Live output directories (`exports/live_feed_<date>/`) are watched by the
  optionChain bridge. Do not change file names/formats/atomicity assumptions,
  remove watched files in `summary` mode, or enable `none` mode for live
  operation without explicit approval.
- Caches, worker pools, and profiler code must not race with tick ingestion,
  `LiveBarStore` updates, feed logging, or execution-state/ledger writers.
  Exact live/replay equivalence on the same recorded ticks is mandatory; live
  session validation is the final acceptance check for latency and operational
  behavior.

---

## 2. Current pipeline — what the code actually does

The following is verified from the current repository, not assumed.

### 2.1 Preset loop and repeated work

- `engine/live_feed_iteration.py::_iteration_body` creates the run directory and
  calls `_run_all_presets(...)` for an all-presets scan.
- `engine/preset_sweep.py::_run_all_presets` loops preset rows and calls
  `engine/preset_helpers.py::_run_preset_row` for each executable preset.
- `_run_preset_row` calls `TimeframeOptimizer.optimize(cfg, ...)` **once per
  preset**.
- Inside `execution/optimizer.py::optimize` (called per preset):
  1. Fetches base data every call using a 3-thread pool:
     - 1m intraday via `repository.fetch_intraday(...)`,
     - 1h intraday via `repository.fetch_intraday(..., 60, ...)`,
     - daily via `repository.fetch_daily(...)`.
  2. For `LiveFeedRepository`:
     - warm-up 1m is memoized once (`_warmup_done` / `_warmup_df`);
     - daily history is memoized session-scoped (`_hist_daily_cache`);
     - **1m merged data is not memoized across presets**: every
       `fetch_intraday` calls `_merged_1m_df(cfg)`, which copies
       `bar_store.bars_1m_df(include_warmup=True)`, sorts/deduplicates and
       filters the date range;
     - in `LiveFeedRepository`, the 1h request (`interval=60`) is also served by
       merging 1m again and resampling to 60min (DhanRepository can fetch 1h
       natively); the optimizer then resamples 1m again into
       2/3/5/10/15/30min and the 1h frame into 4h.
  3. Calls `isolate_ohlcv` (strict mode copies), marks frames read-only only if
     `config.read_only_dataframe` is enabled, and constructs all timeframe
     frames.
  4. Recomputes HTF anchor trends every preset:
     `_compute_trend` for **1d, 5m, 15m, 1h** plus the `htf_today` 1h-bias
     frame, using config MTF knobs (`mtf_slope_mode`, slope threshold,
     strength mode/lookback, anchor mappings, etc.).
  5. Calls `execution/optimizer_tf.py::_run_optimizer_tfs`, which per selected
     timeframe:
     - checks preset/TF suitability and insufficient-data skip/fallback;
     - makes a defensive copy of the frame;
     - canonicalizes datetime dtypes and runs `pd.merge_asof` for primary and
       secondary HTF anchors;
     - applies HTF lag shifts (`htf_backtest_live_parity`, `htf_lag_bars`);
     - marks forming bars in live mode;
     - calls `strategy.generate_signals(data, cfg)`;
     - writes `signals_<tf>.csv` if exporting signals;
     - runs `BacktestService(...).run(...)` and `PerformanceAnalyzer.analyze`;
     - writes `trades_<tf>.csv` if exporting trades.
  6. `strategies/ema.py::EMAStrategy.generate_signals` copies `data`, applies
     partial-session handling, calls
     `IndicatorEngine.compute(...)`, then runs pattern detection, raw-candidate
     extraction, TrendFilters, EntryAssembler, EntryGates, optional
     SignalDecisionEngine, SignalBuilder and exit planning.
  7. After optimization, `_run_preset_row` computes historical metrics, filters
     to today in live mode, prints/saves `timeframe_optimization.csv`,
     `top10_trades_all_timeframes.csv`, `best_timeframe.txt`, and may perform
     an early execution-state write.

### 2.2 Existing caches / related mechanisms

- **Indicator cache is off by default.** `strategies/indicator_engine.py` has an
  opt-in process-global cache controlled by `LIVE_INDICATOR_CACHE=1`. It covers
  only the classic EWM path, not the indicator-DAG path; key includes timeframe,
  fast/slow/ATR periods, `ema_adjust_true`, `ema_seed_first_valid`, row count,
  first/last datetime and an MD5 of close/high/low bytes. It returns/stores
  Series objects and is bounded to 64 entries.
- **Stable-winner skip** (`preset_sweep.py`) already skips most presets once a
  preset has `times_first >= STABLE_WINNER_MIN_FIRSTS` (5), except the stable
  winner, runners-up, and presets with open execution-ledger positions. Every
  20 scans (`LIVE_SKIP_REFRESH_EVERY`) it clears the skip set for a full
  refresh. This is separate from the shared-calculation optimization and must
  not be conflated with it.
- **Live repository memoization** covers warm-up and historical daily data,
  but not the per-scan merged 1m frame or resampled frames.
- **Repository-level `RepositoryCache`** exists in `market_data/cache.py` for
  Dhan REST responses, but optimizer fetches still build/resample frames in
  each preset call.

### 2.3 Exports and logs

- Per preset export artifacts include:
  - optimizer: `signals_<tf>.csv`, `trades_<tf>.csv`;
  - reporting: `timeframe_optimization.csv`, `top10_trades_all_timeframes.csv`,
    `best_timeframe.txt`, `latest_values.csv`;
  - sweep: `preset_comparison_<timestamp>.csv` (written to the run directory
    and, when different, also to the persistent state directory),
    `open_positions_all_presets.csv`, `open_positions_preset_summary.csv`,
    active signal tables, winner signal copy, execution-state JSON and its
    archive history.
- Some artifacts are **load-bearing**, not optional diagnostics:
  - `preset_comparison_*.csv` / persistent state feeds stable-winner skip and
    sweep ranking;
  - `trades_<tf>.csv` for a preset with an open position is read by
    `exec_state_helpers.py::_resolve_carried_close` on a winner flip;
  - `signals_<tf>.csv` is read by `_build_latest_values()` for
    `latest_values.csv` and by output/export contract tests;
  - `execution_state_<date>.json` + history feed the option bridge and ledger.
- **Live context:** in `LIVE` mode these artifacts are written under
  `exports/live_feed_<date>/` and watched by the optionChain bridge; replay
  writes under `exports/replay_<date>/` using the same `_iteration_body` and
  export paths. `live_feed_runner.py` also appends
  `live_feed_run.log` and `live_feed_session_summary.csv`, which are the
  authoritative live source for scan duration and trigger-coalescing warnings.
- `config/logging.yaml` enables DEBUG for many `trading_engine` modules.
  `monitoring/logging_config.py` already uses an asynchronous queue handler
  (`_FastQueueHandler`) so formatting is off the calling path, but record
  creation/enqueueing and listener formatting/writing still cost time. At
  inspection, `logs/` contained `application.log` plus ten rotations totaling
  roughly **1.09 GB** (~43 MB current + ~10 × 105 MB rotated). Rebuilding the
  logging framework is not the first fix; reducing routine record output is.
  This applies to both live and replay; live operational/audit messages must be
  preserved (see §4.4).

---

## 3. Corrections to the supplied generic optimization plan

| Supplied proposal | Correction for this codebase |
|---|---|
| “Fetch once per replay scan: `repository.fetch_intraday(start_date, end_date)`” | Applies to **both live and replay scans**. There are **three base requests/sources** (1m, 1h, 1d), not one; `LiveFeedRepository` currently serves 1h by merging/resampling 1m. Fetch/build them once per sweep and reuse across presets **within that scan**, while keeping session-immutable warm-up/daily history separate. Live/replay 1m data grows every scan, so a session-wide static frame would be stale. In live mode pin a frozen snapshot at scan start keyed by bar-store data revision; next scan must refresh when new bars arrive. Preserve existing date slicing, warm-up-precedence dedup, reconcile/forming semantics, and exact resample rules. |
| “Cache indicators by configuration” | Cache key must include the **complete effective configuration** that affects the computation, not just fast/slow/ATR: `ema_adjust_true`, `ema_seed_first_valid`, `indicator_dag_mode`, DAG freshness settings, NaN-guard/sanitization settings, effective resolved ATR period, timeframe, and input-frame revision/hash. Cover both classic EWM and DAG paths. Do not share mutable Series/DataFrame objects in-place without copy/read-only discipline. The existing `LIVE_INDICATOR_CACHE` is only a partial precedent, off by default and classic-only. |
| “Regime classification / pattern detection / signals are shared” | Treat these as **config-sensitive**, not automatically preset-invariant. Preset feature overrides change flags for presets 32/33/34 and the live envelope; target profiles and exit rules are preset-specific. Share only pure upstream stages whose complete config key is proven identical. Never share final entry decisions, risk/SL/TP, exits, or backtest results across different presets. |
| “HTF trend calculation and merging” | HTF anchors depend on config MTF knobs (`mtf_slope_mode`, `mtf_slope_atr_min`, strength/lookback, `mtf_anchor_1m_primary/secondary`, merge direction, lag/parity, etc.). Preset 32 overrides them (5m/15m, ATR slope, rolling strength), and the live envelope sets 5m/15m anchors. Compute the small set of distinct anchor variants once per scan and reuse merges for matching `(target_tf, anchor_variant, merge/lag config)`. Preserve current `htf_today`/date semantics exactly. |
| “Use `ProcessPoolExecutor`, start with 8 workers then benchmark 16” | Parallelism is **P2**, only after caching and profiling, and must work in live operation without blocking feed polling/trigger handling. Current preset execution lives inside mixin methods/closures with `self` (ledger, stability, execution state, cleanup) and writes per-preset files. Workers need a top-level picklable worker, immutable/copy-safe inputs frozen at scan start, separate output directories, and deterministic result ordering. On Windows, spawn-safe `if __name__ == "__main__"` entry guards and DataFrame serialization cost matter; persistent pool startup/shutdown/shared CPU with live tick handling must be benchmarked. Only the parent process may write execution state/ledger/winner history and run cleanup; worker logs must not concurrently write rotated log files. Default to serial workers in live until live-session benchmarks prove benefit. |
| “Export modes `none/summary/full/debug`; JSONL exports” | The main sweep artifacts are CSV plus JSON execution state, with opt-in candidate JSONL audit — not a generic JSONL export pipeline. More importantly, `summary`/`none` cannot blindly drop `trades_<tf>.csv`, `signals_<tf>.csv`, `preset_comparison_*.csv`, or execution state without breaking carried-close resolution, `latest_values.csv`, stability/skip logic, or the option bridge. **Live output (`exports/live_feed_<date>/`) is watched by the bridge, so keep `full` as the default for live until the bridge contract is verified**; replay may adopt `summary` earlier only after the same contract tests. `none` must never disable live/replay execution-state publishing. |
| “Optimize Pandas: avoid copies, concat, timestamp conversion” | Correct direction for **both live and replay**, but only after profiling. Preserve `_canonical_ist_datetime` dtype normalization, `merge_asof` direction/order/column order, exact resampling (`closed="right", label="right"`), NaN sanitization and HTF shift semantics. Do not remove defensive copies/read-only barriers until mutation isolation (including concurrent live bar-store updates) is tested. |
| “Add timing around pipeline stages” | Use `perf_counter`/monotonic clocks, not the replay clock or wall-clock session timestamp. Emit **one compact summary per scan** (plus optional detailed artifact), not per-bar/per-trade/per-tick timing logs. Apply the same profiling to live scans and replay (replay for deterministic baseline, live for operational latency/trigger-coalescing validation). Existing `monitoring/latency.py` has a bounded per-stage reservoir that can be reused/extended, or add a tiny sweep timer; avoid modifying Section 18 semantics. |
| “Numba for expensive Python loops” | Optional P3 only if profiling shows a genuine Python-loop hotspot after data/feature consolidation; requires no behavior change and dependency approval. Do not add it pre-emptively. |

---

## 4. Required implementation requirements

### 4.1 P0 — Stage-level performance profiling (live + replay)

Add a low-overhead stage timer (config/env-gated, e.g. `SWEEP_PERF_ENABLED`;
safe production default `True` per §4.5.5, fully disableable when `False`) that
measures at least:

- top level: iteration setup, data fetch/merge, timeframe resampling, HTF anchor
  build, preset loop total, sweep finalize, exports, execution-state write,
  old-run cleanup;
- per preset: clone/probe/config setup, optimize total, history-feedback/today
  filter, early execution-state write;
- per timeframe: copy/isolation, anchor merge + lag, forming-bar mask,
  `IndicatorEngine`, `PatternDetector`, signal pipeline components, backtest,
  analyzer, CSV export;
- cache counters: hits, misses, bytes/rows served, invalidation reason, and
  snapshot data revision;
- live timing metadata: trigger interval, scan start/end (session clock and
  monotonic duration), whether a trigger was coalesced, and time spent outside
  the scan in poll/pace handling.

Required metric field names (used consistently for replay, live and parallel
benchmark comparisons; detailed matrix in §4.5.4):

- `scan_duration_ms`
- `worker_startup_ms`
- `snapshot_load_ms`
- `serialization_ms`
- `preset_compute_ms`
- `result_collection_ms`
- `peak_memory_mb`
- CPU utilization
- `trigger_coalesced`
- `execution_state_publish_latency_ms`

Output one structured `[PERF]` INFO summary per scan and optionally a JSON/CSV
report under the session export directory. Include an aggregate across a full
replay and across a live session. Profiling must not alter outputs or add
per-tick overhead; stage timers wrap scan/iteration work, not every tick, and
must be disableable/zero-cost when off (or negligible). Capture a baseline
profile before any optimization in both modes (live baseline can be collected
during a live session; replay baseline from the recorded ticks).

### 4.2 P0 — Shared per-scan market data and timeframe cache (live + replay)

1. **Load once per scan** (parent process; applies to live `_run_single`,
   `_run_gradual` stages, `_run_all_presets`, and replay):
   - fetch/build base 1m, 1h, 1d frames once for the scan, not once per preset
     or gradual stage;
   - in **live mode**, pin/freeze a snapshot of `LiveBarStore` warm-up + live
     bars at scan start under repository/bar-store locking or via an immutable
     copy; include a data revision (bar count, last bar datetime, and/or content
     hash) with the snapshot; the same frozen snapshot is shared by every
     preset and every gradual stage in that trigger, then released/replaced on
     the next trigger;
   - preserve the existing `need_1m` / `need_1h` / `need_1d` conditions and
     failure/fallback behavior;
   - preserve warm-up + live-bar merge precedence (`keep="first"` after stable
     sort), date slicing, daily-today inclusion logic, and all resample rules.
2. **Resample once per sweep**:
   - build 1min, 2min, 3min, 5min, 10min, 15min, 30min, 1h, 4h, 1d frames once
     and pass the same immutable snapshot to every preset;
   - reset/recompute the per-scan snapshot when scan input changes (new
     finalized bar in live bar store, new iteration, clock/date boundary, config
     change); never serve data from a prior scan/day. In live mode, new bars
     arriving while a scan runs must not mutate the in-flight snapshot; they
     become visible on the next scan with a new revision.
3. **Session-level vs scan-level caches**:
   - session-immutable history (warm-up, past daily bars) may remain
     session-scoped and must purge/refresh at session/date boundaries;
   - live-bar-derived 1m/1h/1d frames, resampled timeframes, indicators, anchors
     and merges are scan-scoped and revision-keyed in live mode;
   - daily-history cache must not mask a growing today bar when
     `_daily_includes_today` is true (construct today's daily bar from the
     current snapshot/finalized 1m bars exactly as today);
   - keep cache memory bounded (no unbounded growth across 70+ scans/full live
     session).
4. **Mutation isolation**:
   - cached frames must not be mutated by any preset or by an in-flight worker;
   - strategy/backtester functions that mutate DataFrames (e.g.
     `IndicatorEngine.compute`, forming-bar columns, merges) must receive a
     safe copy or the pipeline must be refactored to avoid mutating cached
     storage;
   - in live mode, concurrent tick/bar-store writes must not mutate frames
     already handed to a scan;
   - test that preset A cannot change values seen by preset B.
5. **Repository changes allowed**:
   - memoize `_merged_1m_df` per live data revision or expose an explicit
     snapshot API (returning frame + revision) so `TimeframeOptimizer.optimize`
     does not re-copy/sort/dedup for every preset while live bars keep arriving;
   - preserve current daily-cache semantics, REST reconcile behavior, and
     offline replay behavior.

### 4.3 P1 — Shared feature computation and cache (live + replay)

Share deterministic upstream calculations across presets where the complete
key matches, with per-scan invalidation (including live snapshot revision) and
the same numerical results:

1. **Indicator cache**:
   - reuse/refactor `IndicatorEngine`'s cache into a sweep-scoped mechanism
     (or enable the existing cache deliberately) covering classic and DAG
     paths;
   - key on timeframe, effective fast/slow/ATR periods, EMA flags, DAG flags,
     sanitization/NaN-guard settings and input-frame identity/revision;
   - cache immutable results/copies and bound memory; report hits/misses;
   - no stale result after an appended bar or config change.
2. **Pattern detection cache (only if proven significant)**:
   - only cache when key includes every config value read by
     `PatternDetector` (e.g. extension multiplier, ATR floor, enabled pattern
     flags, v2/session options, big-body multiplier if applicable) plus input
     frame identity/revision;
   - if any preset differs, compute separately rather than risk label drift.
3. **HTF anchor / merge cache**:
   - precompute distinct anchor variants per scan (legacy vs preset-32/33/live
     envelope variants) once;
   - compute merged target frames per `(target timeframe, anchor variant,
     merge direction, lag/parity, config subset)` once per scan and reuse;
   - keep canonical datetime dtype conversion/tz handling and exact
     `merge_asof` column order/fill semantics.
4. **Regime / market-state / signal decisions**:
   - remain preset-specific by default;
   - only extract/cache pure helper stages after profiling proves cost and
     after a complete config-key audit; never share final signals/trades across
     presets.
5. **Ownership**:
   - prefer a scan-scoped context/cache owned by the iteration (shared across
     presets and across gradual stages of that scan), not an unbounded
     process-global dict; in live mode caches must be keyed by the frozen
     snapshot revision/effective config (or discarded between scans) so no
     stale result survives across triggers; preserve deterministic values and
     thread/process safety with concurrent tick/bar-store writers.

### 4.4 P1 — Logging and export reduction (live + replay)

1. **Routine logging mode**:
   - provide a documented routine profile or env for live **and** replay
     (existing `logging_config` override mechanism may be used) that avoids high-frequency
     per-bar/per-trade/per-preset DEBUG messages from `strategies`,
     `execution`, `indicators`, `engine` flow and targets **in both live and
     replay** while keeping:
     - WARNING/ERROR/exception traces and feed/connection/reconcile warnings;
     - execution-state writes, trade open/close summaries, ledger/promotion
       events, trigger/coalescing warnings, and audit information needed to
       reconstruct positions;
   - keep a verbose/debug switch to restore the current DEBUG detail for live
     investigations and replay;
   - do not modify unrelated logging behavior for other modules by default;
   - preserve live_feed_run.log/session-summary event lines consumed by
     operators/tooling;
   - measure and report log bytes/lines before/after for both modes.
2. **Export modes**:
   - introduce an explicit config/env option (e.g.
     `replay_export_mode` / `SWEEP_EXPORT_MODE`) with safe defaults that work
     in **live and replay**;
   - `full`: current behavior; **must remain the default for live market until
     the optionChain bridge/audit contract is verified**, and remains available
     for replay;
   - `summary`: compact routine mode that still writes all load-bearing
     artifacts listed in §2.3, or computes their consumers in memory without
     dropping required files. At minimum preserve:
     - `preset_comparison_*.csv` and persistent state/history;
     - `execution_state_<date>.json` + archive/history;
     - `trades_<tf>.csv` for ledger-open presets (and any preset needed by
       `_resolve_carried_close`);
     - whatever winner signals/latest-values/export-contract tests require, or
       update readers in the same change with tests;
     - live option-bridge-watched files in `exports/live_feed_<date>/` (do not
       remove/rename/alter schemas or write order assumptions);
   - `none`: offline/benchmark-only in-memory mode; **not allowed in LIVE mode
     or any option-bridge session** and not allowed to disable live/replay
     execution-state publishing;
   - preserve CSV metadata headers (`session_metadata_in_csv`), component
     prefix stripping, additive columns and existing export-contract tests;
   - telemetry for files/bytes written before/after.
3. **Avoid duplicate work**:
   - identify duplicate writes/reads (e.g. comparison written to both run and
     persistent state dirs, `latest_values` re-reading CSVs) and optimize only
     while preserving consumers.

### 4.5 P2 — Parallel preset backtests (live + replay, only if still needed)

Prerequisites: P0/P1 benchmarks show serial cached sweeps still miss target in
both replay and live. Parallelism is **experimental and off by default**
(`PARALLEL_PRESET_ENABLED=False`); production defaults and resource guards are
specified in §4.5.5.

#### 4.5.1 Target live architecture

```text
                         LIVE DHAN WEBSOCKET
                                  |
                             LiveBarStore
                                  |
                          Snapshot Manager
                    (freeze one revision per scan)
                                  |
                       Immutable Market Data
                                  |
                         Shared Feature Cache
                    (same-config features; parent-
                     computed and/or persisted in
                     worker-local cache per revision)
                                  |
           +----------------------+----------------------+
           |                      |                      |
        Worker 1               Worker 2               Worker 3
           |                      |                      |
         Presets                Presets                Presets
           |                      |                      |
           +----------------------+----------------------+
                                  |
                          Result Collector
                      (parent: keyed, deterministic)
                                  |
                       Main Trading Process
                   (sole writer for state/ledger/exports)
                                  |
                          Execution Ledger
                                  |
                        Execution State JSON
                                  |
                            Option Bridge
```

**Process ownership boundaries (mandatory):**

- **Main process only:** Dhan WebSocket/feed client, `LiveFeedDriver`,
  `LiveBarStore` writes, REST reconcile, Snapshot Manager, shared-feature
  coordination, result collection, winner/stability/ranking updates, execution
  ledger, `execution_state_<date>.json` + archive, option-bridge files,
  old-run cleanup, and final logs. The main process must continue servicing the
  live feed loop while workers compute.
- **Worker processes only:** pure computation on one frozen snapshot revision
  plus a preset config; they never open Dhan/WebSocket/broker sessions, never
  touch `LiveBarStore`/`LiveFeedRepository`, never write execution state,
  ledger, option-bridge files, or shared log files. Each worker writes only to
  its own unique per-preset export directory (or returns in-memory compact
  results) and returns a result DTO keyed by preset key.
- New finalized bars arriving during a scan go into `LiveBarStore` for the
  **next** snapshot revision; they must not mutate the in-flight snapshot or
  worker inputs.

#### 4.5.2 Snapshot Manager and worker-local snapshot caching

One immutable snapshot is created per scan and shared with all workers:

1. Snapshot Manager freezes warm-up + finalized live bars from `LiveBarStore`
   at scan start (same data the serial optimizer would use), assigns a
   `snapshot_revision` (bar count + last bar timestamp +/or content hash), and
   makes the snapshot immutable/read-only for the whole scan.
2. Workers load the snapshot **once per scan/revision**, not once per preset.
   A persistent worker then processes multiple presets against that snapshot
   and caches decoded frames/features in worker-local state keyed by
   `snapshot_revision`. Evict older revisions when a new snapshot arrives and
   bound total memory.
3. **Do not pass large DataFrames to every worker task.** Submit a small task
   descriptor containing the snapshot ID/path/revision, preset key/config,
   output directory, and required options; the worker resolves the snapshot
   from its local cache or loads the snapshot file/array dump once for that
   revision. Return compact metrics/results plus paths to exported files;
   avoid sending back full `signals_*` DataFrames when files already contain
   them.
4. Suggested implementation order for the current Pandas pipeline:
   - **first:** snapshot file/object loaded once per persistent worker and
     cached locally per revision (`PARALLEL_SNAPSHOT_CACHE_ENABLED=True`);
   - **only if profiling proves load time/memory is a bottleneck:** memory-
     mapped NumPy arrays or shared-memory arrays with read-only worker views.
     Do not start with shared-memory complexity.
5. Guarantee exact values after snapshot serialization/loading (datetime dtype,
   timezone, column dtypes/order, NaN handling, float precision). Compare
   worker-loaded snapshot vs parent snapshot in tests.
6. Clean up old snapshot files/caches only after all workers finish using that
   revision; failed/crashed workers must not leave stale data visible to the
   next scan.

#### 4.5.3 Windows `ProcessPoolExecutor` and persistent worker pool

- Use Windows-safe **spawn** semantics:
  `ProcessPoolExecutor(max_workers=..., mp_context=multiprocessing.get_context("spawn"))`.
- Worker functions must be top-level importable functions (e.g.
  `run_preset_worker`), not closures/lambdas/bound mixin methods, with
  picklable arguments and return DTOs. On Windows, spawn re-imports the main
  module; scripts/entry points must keep the `if __name__ == "__main__":`
  guard and avoid side effects at import time.
- **Persistent workers are required for repeated live scans.** Create the pool
  lazily once per live session/parent process, keep it alive across scans, and
  shut it down cleanly (`shutdown(wait=True, cancel_futures=True)` or
  equivalent) on session end/fatal error. Do not create a new pool per scan or
  per gradual stage; reuse the same pool for `_run_single`, `_run_gradual`
  stages, and `_run_all_presets` when parallel mode is enabled. Measure
  `worker_startup_ms` on the first scan and report steady-state scans
  separately.
- Reference lifecycle (conceptual, with worker initializer/state added by
  implementation):

```python
class PresetWorkerPool:
    def __init__(self, workers=2):
        self.workers = workers
        self.executor = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=mp.get_context("spawn"),
        )

    def submit(self, task):
        return self.executor.submit(run_preset_worker, task)

    def shutdown(self):
        self.executor.shutdown(wait=True)
```

- The pool worker initializer/config must not receive live broker/feed
  objects; pass only pickleable worker settings (logging level, snapshot cache
  limits, temp/export roots). If pool startup fails, is unsupported, or a
  worker dies, fall back to serial execution or recreate the pool once with a
  warning; never lose presets silently or leave hung futures.
- Do **not** share mutable `LiveFeedRepository`, `LiveBarStore`, strategy
  instances, execution state, ledger, stability/history objects, or output
  directories between workers. Consider threads only if profiling shows
  GIL-releasing/I/O-bound work; measure before choosing.
- Each worker writes only to a unique per-preset export directory; parent
  collects results keyed by preset key and restores deterministic preset order
  before finalize. Handle worker crashes/validation errors with the same
  per-preset skip/error shape as serial execution.
- Worker logging must not race on `logs/application.log`; return diagnostics to
  parent or use a process-safe queue (or suppress routine worker logs and send
  only errors/summary). Parent alone writes final logs/tables/state.
- Worker count configurable; benchmark persistent workers in replay and live
  with the matrix in §4.5.5; keep serial (`1`) as live default until a live
  session shows measurable benefit without trigger coalescing or tick/feed
  degradation.

#### 4.5.4 Profiling, correctness and scheduling requirements

**Stable-winner protection (mandatory under parallel execution):**

1. Freeze the current market snapshot (Snapshot Manager).
2. Submit the **stable-winner** preset first (when one exists and is runnable);
   then submit the remaining presets.
3. Process completed results as they arrive (no need to wait for slow presets
   before handling the stable winner), but keep result collection keyed and
   deterministic for finalization.
4. Publish the stable winner's execution state from the **parent** as soon as
   its result passes the existing guards (same validation, stability status,
   incumbent guard, partial/negative-day rules, early-write path as serial —
   see `_run_preset_row`/`_write_backtest_execution_state`). Workers must never
   write execution state or the ledger.
5. Finalize ranking/comparison/open positions and write final ledger/state
   only after all required presets complete, exactly matching serial semantics.
6. If the stable winner is skipped/cloned/invalid/fails, preserve current
   serial fallback behavior (no special-case silent winner).
7. Measure `execution_state_publish_latency_ms` from the scan trigger to the
   parent's execution-state write becoming visible; it must not regress versus
   serial baseline under equivalent conditions.

**Benchmark matrix (replay and live separately):**

| Configuration | Purpose |
|---|---|
| Serial, no cache | Existing baseline |
| Serial, shared cache | Cache benefit |
| 4 workers, shared cache | Parallel benefit |
| 6 workers, shared cache | Scaling benefit |

Record all of these metrics per configuration:

- `scan_duration_ms`
- `worker_startup_ms` (first scan/pool creation vs steady-state scans)
- `snapshot_load_ms` (parent freeze + per-worker load/cache hit)
- `serialization_ms` (task/result payload; excludes snapshot cached reuse)
- `preset_compute_ms`
- `result_collection_ms`
- `peak_memory_mb`
- CPU utilization
- `trigger_coalesced` (must be false under configured live trigger; report
  trigger interval and any coalescing warning)
- `execution_state_publish_latency_ms`

Also record which implementation was used (serial/in-process workers/persistent
Windows spawn pool), cache hit/miss counts, snapshot revision, data sizes, and
whether the measurement is cold-start or steady-state.

#### 4.5.5 Safe production defaults and resource guards

Use these as the **safe production defaults** (equivalent env/config keys):

```dotenv
# Safe production defaults
LIVE_BACKTEST_WORKERS = 1

SWEEP_SHARED_CACHE_ENABLED = True

SWEEP_PERF_ENABLED = True

# Experimental parallel mode
PARALLEL_PRESET_ENABLED = False

PARALLEL_WORKER_MAX = 4

PARALLEL_RESERVED_CPU_CORES = 2

PARALLEL_RESERVED_RAM_GB = 4.0

PARALLEL_SNAPSHOT_CACHE_ENABLED = True
```

Semantics:

- `LIVE_BACKTEST_WORKERS=1` keeps live scans serial by default;
  `PARALLEL_PRESET_ENABLED=False` keeps parallel mode disabled even if a worker
  count is configured. Parallel mode activates only when explicitly enabled
  and `LIVE_BACKTEST_WORKERS > 1` (effective workers capped by
  `PARALLEL_WORKER_MAX`).
- Before dispatching workers, verify resource reservations: leave at least
  `PARALLEL_RESERVED_CPU_CORES` logical CPUs and `PARALLEL_RESERVED_RAM_GB` GB
  free for the live feed/main process; if insufficient (or pool creation
  fails), fall back to serial execution with a warning and record why.
- `PARALLEL_SNAPSHOT_CACHE_ENABLED=True` enables persistent worker-local
  snapshot caching keyed by snapshot revision; disabling it must still work
  correctly (at the cost of `snapshot_load_ms`).
- `SWEEP_SHARED_CACHE_ENABLED=True` enables shared per-scan data/feature
  caching; `SWEEP_PERF_ENABLED=True` enables the low-overhead per-scan `[PERF]`
  summary; `SWEEP_PERF_ENABLED=False` must add negligible/zero overhead.
- All flags are rollback controls and must not alter trading outputs. These are
  target production defaults **after** P0/P1 equivalence gates pass in live and
  replay; during staged development, ship new behavior behind explicit opt-in
  flags and flip defaults only when their tests and benchmarks pass.

**Best practical architecture (implementation summary):**

- Keep Dhan WebSocket and execution management in the main trading process.
- Freeze one immutable market snapshot per scan (revision-keyed).
- Share/cache cached indicators and HTF features where effective configurations
  match; workers load the snapshot once per scan/revision and reuse it across
  multiple presets.
- Start with one worker; benchmark persistent Windows spawn workers at 2 then
  4 (and optionally 6) only if they provide measurable benefit.
- Publish stable-winner execution state from the parent as soon as permitted.
- Never let worker processes update the execution ledger, execution state, or
  option bridge.

### 4.6 P2/P3 — Profiled Pandas/hotspot optimization (live + replay)

Only after the profile identifies hotspots in the relevant mode:

- precompute canonical IST datetime/merge-ready anchor frames once per scan;
- remove redundant copies/conversions where mutation tests prove safety;
- avoid `pd.concat` inside loops and repeated identical `merge_asof` calls;
- compute diagnostic/trace-only columns only when trace/debug is enabled
  (never drop columns that affect signals, decisions, exits, or required
  export schemas);
- keep exact resampling, NaN fill/limit, sorting, merge direction, shift/lag,
  forming-bar and live/replay parity semantics;
- defer NumPy/Numba rewrites until a measured Python/NumPy bottleneck justifies
  them; no new runtime dependency without approval.

---

## 5. Correctness protection (mandatory)

Performance work must not change, **in live market or replay**:

- EMA values, ATR values, slopes/sanitization;
- HTF anchor values, lags, merges, alignment;
- regime classifications, market-state gates, candidate/entry decisions;
- candlestick patterns and rejection/clear reasons;
- entry timestamps/prices, stop-loss/target levels, exit timestamps/prices,
  P&L, trade counts/order, tie-breaks, winner/ranking/stability status;
- execution ledger open/closed positions and carried-close resolution;
- live-only semantics: trigger bar selection/coalescing behavior, forming-bar
  exclusion, REST reconcile, warm-up truncation/seed, daily-today bar
  construction, early execution-state write timing, session-date/clock behavior;
- export schemas/metadata, live output paths, and option-bridge state files.

### 5.1 Required regression command

```powershell
.\.venv\Scripts\python.exe -m pytest `
  tests\regression\test_live_session_equivalence.py `
  tests\integration\test_historical_same_flow.py `
  tests\integration\test_export_contract.py `
  -q
```

Run before and after each optimization stage. Record known pre-existing failures
separately:

- `tests/unit/test_candle_angle.py` and `tests/unit/test_forming_bars.py` are
  pre-existing collection errors on this host.
- `test_live_session_equivalence.py::test_preset10_signals_and_trades_match_recorded_session`
  has a known pre-existing one-ULP ATR mismatch on the 2026-12-21 09:15 bar
  (`10.324532175224435` recorded vs `10.324532175224437` actual). Do not weaken
  tolerance to hide a new mismatch; classify it against baseline separately.
- Any other pre-existing failures must be recorded separately before/after; do
  not “fix” unrelated failures (e.g. `optionChain/*`) as part of this work.

### 5.2 Required equivalence comparison

For identical input data and effective config compare original vs optimized:

- **Exact equality**: row count/order, `datetime`/timestamps, `signal`,
  `pattern`, `entry_method`, `signal_stage`, `signal_block_reason`, direction,
  exit reason, timeframe/preset keys, trade membership/order, discrete
  winner/ranking/status fields, file presence and CSV columns/metadata headers.
- **Floating tolerance**: `ema_fast`, `ema_slow`, `ema_fast_slope_deg`,
  `ema_slow_slope_deg`, `atr`, `entry_price`, `stop_loss`, `target`,
  `exit_price`, `pnl`, aggregate `total_pnl` at `rtol=1e-9, atol=1e-6` (prefer
  bitwise equality first; NaN/NA positions must match exactly). Any difference
  beyond tolerance is a blocker.
- Compare both a cold/cache-miss run and a warm/cache-hit run; compare serial
  vs parallel results if P2 is implemented.
- Compare live-mode behavior with a mocked/recorded live bar store: same
  trigger sequence and finalized bars must produce the same snapshots, signals,
  execution-state writes, and early-write ordering as before; compare live vs
  historical-replay bar construction/results for the same ticks.

### 5.3 Required new tests

1. Cache key: same data/config hits; changing each key input (data revision,
   EMA/ATR periods, EMA flags, MTF variant, lag/parity, preset feature
   overrides, sanitization flags) forces recompute; no cross-preset/cross-config
   leakage.
2. Invalidation: append a new bar / next replay **or live** iteration produces
   updated frames/signals (no stale cache); new trading date purges session
   caches; offline replay and live warm-up precedence behave identically.
3. Live snapshot isolation: bars added to `LiveBarStore` during a running scan
   do not alter the in-flight scan; the next trigger refresh sees the new bars;
   the snapshot revision/invalidation path is covered.
4. Mutation isolation: frozen/shared frames and indicator results cannot be
   mutated by any preset; read-only mode/strict isolation tests pass.
5. HTF variant isolation: preset 32 / Trend Runner / live-envelope anchors do
   not reuse the legacy anchor when their MTF config differs.
6. Equivalence: cached/shared vs uncached single-preset and all-preset sweeps
   produce identical signals/trades/P&L/comparison/execution state in replay
   and live-mode simulation.
7. Live-only path tests: forming bars at bar boundaries, REST reconcile and
   warm-up truncation semantics, stable-winner early execution-state write
   still happens before sweep finalize when incumbent guard permits, trigger
   loop/poll pacing not blocked by caching or worker execution, and no
   trigger-coalescing regression in the benchmark. Explicitly verify shared
   snapshot/cache behavior in live `_run_single`, `_run_gradual` (all stages
   reuse one frozen revision), `_run_all_presets`, and live snapshot mode.
8. Export contract: `summary` mode preserves all load-bearing files needed by
   `_resolve_carried_close`, `_build_latest_values`, stability/skip logic,
   live option-bridge-watched outputs and execution-state tooling; `full`
   remains default for live; metadata headers/additive columns preserved.
9. Parallel (if implemented): serial vs worker-pool outputs/trades/comparison/
   execution state match exactly after deterministic ordering; worker crash
   handling preserves skip/error rows; no concurrent log-file corruption;
   parent-only ledger/execution-state writes verified in live-mode simulation.
10. Profiling: timer output is emitted once per scan/stage summary, zero
    per-bar/per-tick timing logs, and does not alter outputs; disabled mode adds
    no meaningful overhead; live metadata reports trigger/coalescing fields and
    all metrics in §4.1/§4.5.4.
11. Persistent workers/Windows spawn: top-level worker pickling under spawn;
    pool created once per session (not per scan); worker-local snapshot cache
    loads once per `snapshot_revision`, refuses stale revisions and evicts old
    ones; small task descriptors do not carry large DataFrames per preset;
    `PARALLEL_SNAPSHOT_CACHE_ENABLED` on/off both produce identical results.
12. Stable-winner scheduling: stable-winner task is submitted first; its result
    is processed/published through the parent fast path before slow remaining
    presets finish when guards permit; finalize waits for all required presets
    and matches serial ranking/ledger/state; execution-state publish latency is
    measured.
13. Resource guards/defaults: `PARALLEL_PRESET_ENABLED=False` and
    `LIVE_BACKTEST_WORKERS=1` keep serial behavior; enabling parallel respects
    `PARALLEL_WORKER_MAX`, `PARALLEL_RESERVED_CPU_CORES`,
    `PARALLEL_RESERVED_RAM_GB`; insufficient resources or pool failure falls
    back to serial with a warning and no missing presets.
14. Live feed isolation: worker execution does not block `LiveFeedDriver.poll()`
    pacing/tick ingestion; simulated new bars during a scan are not seen by the
    in-flight snapshot and are seen by the next scan; no child writes to
    ledger/execution-state/option-bridge/live logs.

---

## 6. Implementation order and deliverables

| Priority | Deliverable | Required verification |
|---|---|---|
| **P0** | Stage timer + baseline profile report (per scan, preset, timeframe, cache stats; live trigger/coalescing metadata) | Profiling disabled/enabled outputs equal; baseline report stored for replay and live |
| **P0** | Shared per-scan 1m/1h/1d fetch + resample + HTF-ready frozen snapshot (live revision-keyed, replay revision-keyed) applied to live `single`/`gradual`/`all-presets`/snapshot paths and replay; scan invalidation; mutation isolation | Equivalence tests; new-bar/stale-cache/live-snapshot tests; single/gradual/all-presets parity; cache hit/miss metrics; live+warm-up parity |
| **P1** | Indicator cache (classic + DAG, complete key), HTF anchor/merge variants cache; pattern/regime sharing only if proven pure & keyed | Equivalence + key isolation + preset-32 HTF variant tests; memory bound; live invalidation |
| **P1** | Routine logging reduction (live + replay) + export modes preserving all load-bearing artifacts; `full` default for live | Export contract tests; log output measurement; live default/option-bridge files verified |
| **P2** | Parallel preset execution only if benchmarks still require it: persistent Windows spawn `PresetWorkerPool`, revision-keyed worker-local snapshot cache, small task descriptors, resource guards, stable-winner-first scheduling, deterministic parent consolidation, non-blocking live feed; serial default in live | Serial-vs-parallel equivalence; snapshot load-once/revision tests; stable-winner early-publish tests; live-mode simulation/early-write checks; Windows spawn/worker-crash/log-safety tests; resource-guard fallback tests |
| **P2/P3** | Hotspot-driven Pandas optimizations; optional Numba only if justified | Profile evidence before/after in replay + live; equivalence tests |
| **Live validation** | Live-session validation of final implementation (paper/observation or approved market-hours window) | No trigger coalescing under configured interval, unchanged live execution-state/option-bridge behavior, latency/coalescing metrics recorded |
| **Docs** | Update `docs/liveBacktest.md` and `indentified_logger.md`; document flags/commands and benchmark matrix/results | Reproducible benchmark commands and results recorded for live + replay |

Safe production defaults / rollback controls (equivalent env/config keys; see
§4.5.5):

```dotenv
LIVE_BACKTEST_WORKERS = 1
SWEEP_SHARED_CACHE_ENABLED = True
SWEEP_PERF_ENABLED = True

PARALLEL_PRESET_ENABLED = False
PARALLEL_WORKER_MAX = 4
PARALLEL_RESERVED_CPU_CORES = 2
PARALLEL_RESERVED_RAM_GB = 4.0
PARALLEL_SNAPSHOT_CACHE_ENABLED = True
```

Additional operational controls:

- `SWEEP_EXPORT_MODE=full|summary|none` (or `replay_export_mode`; `full`
  default for live until bridge/audit sign-off; `none` forbidden in live)
- verbose logging switch/mode restoring current DEBUG output (live + replay)

Production defaults apply to **both live and replay** after the P0/P1
equivalence and live-safety gates pass; during staged development new behavior
stays behind explicit opt-in flags until its tests pass. Never change unrelated
defaults (e.g. existing `signal_decision_engine_enabled` default) as part of
this work.

---

## 7. What is needed before implementation starts

1. **Confirm the benchmark workload for both modes**: replay command/date/data
   and live run plan (`single`/`gradual`/all presets); trigger timeframe/interval
   (`1min` vs `5min` vs interval) and trigger mode; whether stable-winner skip is
   disabled for benchmarking; live SLA/target wall time, acceptable trigger
   coalescing, and memory limits.
2. **Baseline profile run**: implement/run the stage timer first (or
   `cProfile`/`py-spy`) on the exact replay and on a live session so optimization
   follows measured hotspots in real operation. Replay alone is not sufficient
   for live acceptance.
3. **Live validation window**: provide/approve a market-hours paper/observation
   window (or equivalent live-feed harness) to measure live scan latency, tick
   handling, trigger coalescing and execution-state/option-bridge behavior.
4. **Consumer/audit contract confirmation**: which export files must remain in
   `summary` mode for the live optionChain bridge, ledger carry/close resolution,
   audit/compliance and tests; confirm `full` stays the live default until
   verification.
5. **Logging expectations**: confirm routine log level reduction is acceptable
   for live and replay, whether any external parser depends on specific DEBUG
   lines (`[flow]`, `[targets]`, `[strategy]`, `live_feed_run.log` events, etc.),
   and that verbose mode remains available in live.
6. **Machine/parallel budget and defaults**: confirm the §4.5.5 safe production
   defaults (`LIVE_BACKTEST_WORKERS=1`, `PARALLEL_PRESET_ENABLED=False`,
   `PARALLEL_WORKER_MAX=4`, reserved CPU/RAM values), CPU cores/RAM of the live
   host, whether persistent Windows spawn workers are acceptable if serial
   cached sweeps miss target, and approval of worker-local cached snapshots as
   the first implementation (shared memory/memmap only later if profiling
   justifies it).
7. **Dependency approval**: no NumPy/Numba/py-spy/new logging dependencies
   unless explicitly approved; prefer standard library + existing pandas stack.
8. **Files in scope**: permission to modify `execution/optimizer.py`,
   `execution/optimizer_tf.py`, `market_data/live_repository.py`,
   `strategies/indicator_engine.py`, `strategies/ema.py`,
   `engine/preset_helpers.py`, `engine/live_feed_iteration.py`,
   `engine/live_feed_runner.py`/`live_feed_helpers.py` only if required for
   live-safe snapshot/profiling, `monitoring/logging_config.py`/
   `config/logging.yaml`, export/reporting code, and add tests — while leaving
   unrelated files (`optionChain/*`, unrelated working-copy changes) untouched.
