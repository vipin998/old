# 75Seconds1.md — In-Depth Implementation Plan for `75Seconds.md`

**Derived from:** `C:\Users\ADMIN\old\trandFinder\75Seconds.md`

**Purpose:** turn the requirements in `75Seconds.md` into a concrete, safe,
code-level implementation sequence for **live market (`DATA_MODE=LIVE`) and
historical tick replay (`DATA_MODE=HISTORICAL`)**. This document is a plan only;
no implementation changes are made by this file.

**Non-negotiables carried over from `75Seconds.md`:**

- Applies to **all live paths**: live WebSocket incremental session, live
  `_run_single`, live `_run_gradual` stages, live `_run_all_presets`, live
  closed-market/snapshot mode, and historical replay validation.
- Main process owns Dhan WebSocket/feed, `LiveBarStore`, Snapshot Manager,
  result collection, execution ledger/state, option bridge, cleanup, final
  logs.
- Behaviour preservation is exact (discrete fields exact; numerical tolerances
  per `75Seconds.md` §5.2); no change to EMA/ATR/HTF/patterns/signals/trades/
  SL/TP/timestamps/P&L/execution-state/export schemas.
- Safe production defaults (final target after equivalence/live gates):
  `LIVE_BACKTEST_WORKERS=1`, `SWEEP_SHARED_CACHE_ENABLED=True`,
  `SWEEP_PERF_ENABLED=True`, `PARALLEL_PRESET_ENABLED=False`,
  `PARALLEL_WORKER_MAX=4`, `PARALLEL_RESERVED_CPU_CORES=2`,
  `PARALLEL_RESERVED_RAM_GB=4.0`, `PARALLEL_SNAPSHOT_CACHE_ENABLED=True`.
- `full` export mode remains the live default until option-bridge/audit
  sign-off; `none` is forbidden in live/option-bridge sessions.
- Pre-existing unrelated failures/files remain untouched (record baseline
  failures separately).

---

## 1. Implementation touch map

### 1.1 New modules (proposed)

| File | Responsibility |
|---|---|
| `src/trading_engine/execution/scan_snapshot.py` | `SnapshotRevision`, `MarketDataSnapshot`, `SnapshotManager`; freeze live/replay base data once per scan; lazy/revision-scoped timeframe resampling and HTF anchor/merge preparation; serialization for workers |
| `src/trading_engine/execution/preset_runner.py` | Pure preset-compute core shared by serial and worker execution: config cloning/validation, `TimeframeOptimizer` invocation on a snapshot, export-policy-aware writes, compact result DTO |
| `src/trading_engine/execution/preset_worker.py` | Top-level Windows-spawn-safe worker functions, task/result DTOs, persistent `PresetWorkerPool`, worker initializer, worker-local revision snapshot cache |
| `src/trading_engine/execution/feature_cache.py` | Scan-scoped shared feature cache (classic + DAG indicators, HTF merge helpers, optional pure pattern results); complete config key builders; immutable cache storage |
| `src/trading_engine/monitoring/sweep_perf.py` | `StageTimer`, `SweepPerfCollector`, required metric fields, per-scan `[PERF]` summary + JSON/CSV report writer, live metadata/coalescing capture |
| `src/trading_engine/execution/system_resources.py` | CPU/RAM availability checks for parallel admission (`PARALLEL_RESERVED_CPU_CORES`, `PARALLEL_RESERVED_RAM_GB`), no mandatory new dependency |

### 1.2 Existing files to modify

| File | Current role | Planned change |
|---|---|---|
| `models/backtest_config.py` + `config/schema.json` + `config/live_config.py` | Config fields/schema/TOML/env overrides | Add performance/cache/worker/export flags with safe defaults; parse env overrides in `apply_live_feed_env_overrides` (or shared helper) |
| `candles/store.py` (`LiveBarStore`) | Warm-up/live 1m bars | Add lock-protected data revision/bar-count/last-bar timestamp snapshot accessor; `append_bar`/`set_warmup_bars` bump revision; no behaviour change |
| `market_data/live_repository.py` | Warm-up + live merge, daily memo | Add frozen snapshot/revision API used by Snapshot Manager; keep existing `fetch_intraday`/`fetch_daily` contracts and warm-up precedence (`keep="first"`) |
| `execution/optimizer.py` | Fetches data/resamples/anchors and runs TF loop per `optimize()` call | Factor data fetch/resample/HTF anchor code into `scan_snapshot.py`; accept optional `snapshot`, `feature_cache`, `perf`, `export_mode`; preserve exact return contract and default fallback |
| `execution/optimizer_tf.py` | Per-TF merge/lag/forming/signals/backtest/export | Consume snapshot frames/anchors; cache merges keyed by snapshot/anchor/lag config; isolate copies; route export policy; instrument stages |
| `strategies/indicator_engine.py` | Classic EWM/ATR + opt-in `LIVE_INDICATOR_CACHE`; DAG path | Integrate with scan-scoped `FeatureCache` via context var; add DAG cache; keep legacy env fallback; immutable cache values/copies |
| `strategies/ema.py` | Signal pipeline; copies data; calls indicators/patterns/filters | Preserve pipeline; wire context-local perf/feature cache safely; optional sub-stage timers; no logic changes |
| `engine/live_feed_iteration.py` | Creates run dir + optimizer; branches single/gradual/all-presets; cleanup | Create one `MarketDataSnapshot` per scan/iteration before branching; pass snapshot into all paths; own perf collector; capture execution-state publish timestamp |
| `engine/live_feed_runner.py` | Live session loop | Record trigger/iteration timing, coalescing, publish latency; close persistent worker pool in `finally`; no change to trigger/feed semantics |
| `engine/single_run.py` | `_run_single`, `_run_gradual` | Accept optional snapshot/context; pass frozen snapshot to every stage/call; use same preset runner/cache lifecycle |
| `engine/preset_sweep.py` | Stable-winner skip + preset loop | Use snapshot; route serial or pool scheduler; stable winner first; deterministic result order; keep skip/clone logic unchanged |
| `engine/preset_helpers.py` | `_run_preset_row` compute + post-processing + early exec-state write | Split compute-only phase (shared with worker) from parent-only post-processing/result/early-write phase; preserve exact ordering/guards |
| `engine/sweep_finalize.py` | Ranking/comparison/open-position/state finalize | Ensure worker results are consolidated identically; preserve comparison duplicate-write semantics/output |
| `engine/output_reporting.py` | Prints/CSV reporting | Honour export policy; allow in-memory/selected artifacts without breaking consumers |
| `monitoring/logging_config.py` / `config/logging.yaml` | Async queue logging config | Add routine/verbose profile overlay for live+replay; keep audit/error/warning lines; `TRADING_ENGINE_TRACE=1` verbose path intact |
| `monitoring/latency.py` | Section 18 latency reservoir | Leave semantics intact; optionally reuse timer pattern, do not change Section 18 stages |

---

## 2. Data structures and contracts

### 2.1 Snapshot Manager / immutable market data

Proposed structures in `execution/scan_snapshot.py`:

```python
@dataclass(frozen=True)
class SnapshotRevision:
    rev_id: str                 # e.g. "<date>-<trigger_ts>-<bar_count>-<hash8>"
    mode: str                   # "LIVE" | "HISTORICAL"
    trading_date: str
    warmup_bars: int
    live_bars: int
    last_bar_ts: str
    content_hash: str           # hash of base frames/revision payload
    created_monotonic: float

@dataclass
class MarketDataSnapshot:
    revision: SnapshotRevision
    base_frames: Mapping[str, pd.DataFrame]     # 1m/1h/1d canonical copies
    # Lazy, lock-protected caches owned by this scan only:
    _tf_frames: dict[str, pd.DataFrame]         # 1min..1d canonical frames
    _htf_variants: dict[tuple, HtfAnchorBundle]
    _merged_cache: dict[tuple, pd.DataFrame]
    _snapshot_file: str | None                  # for worker loading
```

Rules:

- Parent `SnapshotManager.freeze(repo, config, clock, required_tfs)`:
  1. Compute required base sources using the existing `need_1m` / `need_1h` /
     `need_1d` logic over the union of TFs needed by the plan (`_stage_sets()`
     union when `run_plan=gradual`; `config.selected_timeframes or
     TimeFrame.optimizer_set()` otherwise).
  2. For `LiveFeedRepository`: call a new revisioned method once under its
     lock; merge warm-up + live bars with existing stable sort + dedup
     (`keep="first"`), slice dates, daily-today logic exactly as current
     `fetch_intraday`/`fetch_daily`.
  3. For non-live/offline/test repositories: use existing
     `fetch_intraday`/`fetch_daily`; derive `rev_id` from config/date/bar
     metadata/content hash. Keep graceful fallback when fetch fails/empty
     (same warnings/None behavior as current optimizer).
  4. Store canonical frames read-only (`df.flags.writeable = False` on a copy
     or immutable wrapper). Never expose mutable references directly to
     callers; `get_frame(tf, copy=True)` returns the defensive copy the
     pipeline already expects.
- **Timeframe methods**:
  - `get_or_build_timeframe(tf_name, config)` replays exact existing resample
    rules (`_resample` closed/label right; optimizer source mapping: 1m →
    2/3/5/10/15/30min, base 1h → 4h, base 1d → 1d).
  - Cache per snapshot; lock around lazy build; ensures one resample per
    scan across presets/gradual stages.
- **HTF anchor bundle**:
  - Standalone pure functions extracted from `optimizer.py::_compute_trend`
    and `htf_today` block.
  - Key `MtfVariantKey` must include every config field read:
    `mtf_slope_mode`, `mtf_slope_atr_min`, `mtf_strength_mode`,
    `mtf_strength_lookback_bars`, `mtf_anchor_1m_primary`,
    `mtf_anchor_1m_secondary`, `mtf_merge_asof_direction`,
    `htf_backtest_live_parity`, `htf_lag_bars`, plus live/date context used by
    `htf_today` and target anchor maps.
  - Preserve exact `_compute_trend` formulas, `rolling` strength behavior,
    `datetime.now()`/date usage, logging/print side-effect behavior where
    relevant (avoid duplicate anchor prints per preset if serial parity permits;
    if suppressed, ensure outputs unchanged; consider summary log once).
- **Merged frame cache**:
  - Key `(snapshot_rev_id, target_tf, mtf_variant_key, merge_dir, parity, lag,
    live_mode/forming config)`; returns exact `merge_asof` output/columns/fills
    and lag shifts currently produced in `optimizer_tf.py`.
  - Cached result is immutable; callers receive a copy before
    `identify_forming_bars`/strategy/backtest runs.
- **Snapshot file for workers** (only when parallel enabled):
  - Prepared once per revision under a cache root **outside**
    `exports/live_feed_<date>/` (option bridge watches that tree). e.g.
    `exports/.scan_cache/snapshots/<rev_id>.pkl` or OS temp dir.
  - Atomic write (temp + replace); preserve pandas datetime dtypes/timezone,
    column order, NaNs/floats exactly (verify with `assert_frame_equal`);
    load once per worker per revision; cleanup only after all tasks for that
    revision complete.
- **Replay** uses the same Snapshot Manager API; `rev_id` changes per replay
  iteration/new bars; no live-only bypass.

### 2.2 Feature cache

`execution/feature_cache.py`:

- `FeatureCache` owned by scan iteration; injected via a context var
  (`feature_cache_scope(cache)`) set around strategy/optimizer execution.
  This avoids breaking custom/fake strategy signatures in existing tests.
- Keys:
  - Indicator key class/dataclass:
    `(snapshot_rev_id or frame_token, tf_name, fast, slow, atr_period,
      ema_adjust_true, ema_seed_first_valid, indicator_dag_mode,
      DAG freshness/dependency flags, nan_guard_enabled,
      nan_guard_ffill_limit, sanitization-relevant flags, algorithm/version
      tag)`.
  - Include frame identity via snapshot token; for direct calls without a
    snapshot fall back to current classic-cache key (MD5 close/high/low,
    row count, first/last timestamp, params) so existing callers/tests work.
- Store immutable copies/arrays; hit path copies into target `df` (never stores
  a mutable Series referenced by a preset's DataFrame). Preserve DAG
  `df.attrs["_dag_computed"]` freshness semantics by recreating expected attrs
  metadata on hit.
- Bounded LRU (entry and/or byte cap; default scan-scoped so it dies at end of
  scan); hit/miss counters reported to `SweepPerfCollector`.
- Pattern-detection caching is **deferred/optional** behind a later phase gate:
  only if profile shows it material and key includes every config value read by
  `PatternDetector` + input frame token. Do not block initial rollout on it.
- Regime/market-state/final signals remain preset-specific; do not share final
  decision/output objects across configs.

### 2.3 Preset task / result DTOs

`execution/preset_runner.py` (serial + worker shared core):

```python
@dataclass(frozen=True)
class PresetTask:
    preset_key: str
    label: str
    desc: str
    p_sl: float; p_tp: float; p_rr: float
    p_use_atr: bool; p_high_wr: bool
    snapshot_id: str
    snapshot_path: str | None
    snapshot_revision: str
    export_dir: str
    live_mode: bool
    per_day_date: str | None
    run_plan: str
    export_mode: str
    config_payload: bytes | dict       # pickleable effective base config
    stable_key: str

@dataclass
class PresetComputeResult:
    preset_key: str
    label: str
    best_tf: str
    summary_df: pd.DataFrame
    top10: pd.DataFrame
    trades_by_tf: dict[str, pd.DataFrame]  # start compact; switch to paths if serialization too large
    history_metrics: dict
    error: str = ""
    timings: dict = field(default_factory=dict)  # worker-side stage metrics
```

- `PresetTask` is small (no DataFrames). Snapshot path/revision resolves through
  worker-local cache/loader.
- `PresetComputeResult` returns only data needed by parent post-processing
  (summary/top10/trades, metrics, paths); signals DataFrames stay in exported
  files, never returned across process boundary. If `trades_by_tf` payload
  proves too large in `serialization_ms`, write parquet/CSV per preset and
  return file paths; parent reloads using a helper that preserves dtypes.
- Parent still performs exactly the current post-optimize steps from
  `_run_preset_row`: history metrics/today filter (can be in runner, but
  side-effect order must match), `_print_and_save`, open-position collection,
  stability metrics, row dictionary construction, early execution-state write
  when applicable. Keep one shared helper so serial and parallel paths are
  identical.

### 2.4 Config flags and precedence

Add to `BacktestConfig` (or a `PerfConfig` nested field subset) and
`config/schema.json`; env values override config/answers values using a typed
parser similar to `apply_live_feed_env_overrides`:

| Env / config concept | Safe default | Meaning |
|---|---:|---|
| `SWEEP_PERF_ENABLED` | `True` | Low-overhead `[PERF]` summary/collector; `False` disables |
| `SWEEP_SHARED_CACHE_ENABLED` | `True` | Shared per-scan data/feature cache; `False` forces legacy per-call computation |
| `LIVE_BACKTEST_WORKERS` | `1` | Requested worker count; serial when `1` or parallel disabled |
| `PARALLEL_PRESET_ENABLED` | `False` | Master opt-in for parallel preset execution |
| `PARALLEL_WORKER_MAX` | `4` | Hard ceiling for effective workers |
| `PARALLEL_RESERVED_CPU_CORES` | `2` | Logical cores reserved for live feed/main process |
| `PARALLEL_RESERVED_RAM_GB` | `4.0` | RAM reserved for live feed/main process |
| `PARALLEL_SNAPSHOT_CACHE_ENABLED` | `True` | Persistent worker-local snapshot cache by revision |
| `SWEEP_EXPORT_MODE` / `replay_export_mode` | `full` (live) | `full|summary|none`; `none` forbidden live |
| `SWEEP_LOG_PROFILE` | routine after sign-off | `routine|verbose`; existing `TRADING_ENGINE_TRACE=1` forces verbose |

Notes:

- Final defaults in the table are the target after Phase 0/1/2 equivalence
  gates. During development, keep risky new behavior opt-in until its gate
  passes; never ship a flag default that changes output without parity proof.
- Effective workers when parallel enabled:
  `min(LIVE_BACKTEST_WORKERS, PARALLEL_WORKER_MAX, cpu_count - reserved_cores)`
  (clamped ≥1), plus RAM admission check; insufficient resources or pool
  failure → serial fallback with explicit warning/log.
- For 6-worker benchmark, temporarily set `PARALLEL_WORKER_MAX=6` and
  `LIVE_BACKTEST_WORKERS=6` (production default remains max 4).

---

## 3. Phased implementation plan

Follow the order strictly; each phase ends with equivalence tests before next
phase. Do not jump to parallelism before P0/P1 passes.

### Phase 0 — Baseline and profiling (P0)

**Goal:** measure where the ~75–90 s goes in replay and live, without behaviour
changes.

1. Add `monitoring/sweep_perf.py`:
   - `StageTimer` context manager using `time.perf_counter()`; no timing on
     individual ticks/bars unless explicitly sampled debug mode.
   - `SweepPerfCollector` with per-scan, per-preset, per-timeframe stage totals,
     counters, live metadata; required field names from `75Seconds.md`:
     `scan_duration_ms`, `worker_startup_ms`, `snapshot_load_ms`,
     `serialization_ms`, `preset_compute_ms`, `result_collection_ms`,
     `peak_memory_mb`, CPU utilization, `trigger_coalesced`,
     `execution_state_publish_latency_ms`.
   - Context-var access (`current_perf_collector`) so strategies/indicators can
     report substage durations without signature changes; workers create their
     own collector and return metrics dict to parent.
   - Output one compact `[PERF]` INFO log per scan plus
     `perf_scan_<date>_<iteration>.json` (and optional session CSV aggregate)
     under session/perf dir; include config flags/effective worker count/data
     revision/bar row counts/cache hits/misses. Disabled mode returns no-op
     timer with negligible/zero overhead.
2. Instrument exact current stages:
   - `live_feed_iteration._iteration_body` (setup, snapshot/data fetch,
     optimizer/total sweep, finalize, cleanup) and `live_feed_runner` trigger
     timing + coalescing detection + early-state write visibility timestamp.
   - `optimizer.optimize`: data fetch 1m/1h/1d, resample/frames, HTF anchor
     build, `_run_optimizer_tfs`; `optimizer_tf`: defensive copy, anchor merge,
     lag, forming bars, `generate_signals`, export.
   - `EMAStrategy.generate_signals`: copy/partial handling, indicators,
     pattern detect, candidate extraction, trend/entry/gates, decision engine,
     signal build/exit plan.
   - `BacktestService.run`, analyzer, presets/sweep post-processing, export
     writes, state/ledger/cleanup.
   - Cache counters: hits/misses/bytes/rows/reason.
3. Add baseline capture runbook (commands in §5): replay baseline and live
   baseline, including trigger interval/coalescing; store report files as
   evidence before optimization.

**Exit gate P0a:** instrumentation on/off produces identical outputs/files;
replay baseline profile exists with stage breakdown and live baseline captured
or scheduled; tests for timer fields/no per-bar logs pass.

---

### Phase 1 — Shared per-scan snapshot, resampling, HTF preparation (P0)

**Goal:** eliminate per-preset repeated fetch/merge/resample/HTF-anchor work
for live and replay across `single`, `gradual`, and `all-presets`.

1. `LiveBarStore` (`candles/store.py`):
   - Add lock-protected `revision_snapshot()` returning bar counts, revision
     counter, last live bar timestamp, tick count; increment revision on
     `append_bar`/`set_warmup_bars`; expose copy of `bars_1m_df(include_warmup=True)`
     under same lock/consistent snapshot.
   - Do not alter bar-building/ordering/persistence behavior.
2. `LiveFeedRepository` (`market_data/live_repository.py`):
   - Add `freeze_market_snapshot(config, clock)` (or equivalent) that copies
     warm-up + live bars once under its `RLock`, performs existing stable sort +
     `drop_duplicates(keep="first")`, date slice, daily-today construction
     exactly as current methods, and returns frames + revision metadata.
   - Add revision-aware `_merged_1m_df` memoization for internal callers if
     needed, keyed by live revision; preserve `fetch_intraday`/`fetch_daily`
     results exactly (same columns/NaNs/index) for direct callers.
   - Keep offline/replay stubbing and daily cache semantics working.
3. `execution/scan_snapshot.py`:
   - Implement `SnapshotManager.freeze(...)` supporting `LiveFeedRepository`,
     `DhanRepository`, offline/test repositories, and replay/historical mode.
   - Move/replicate exact fetch/resample/HTF-anchor logic from
     `optimizer.py::optimize` lines 63–324 into pure helpers; keep existing
     `TimeframeOptimizer._resample` behavior identical.
   - Lazy/lock-protected `get_timeframe(tf)` and `get_htf_bundle(key)`; each
     entry cached once per snapshot revision.
   - For gradual plans, build/serve union of stage TFs from one snapshot; all
     stages in a single trigger use the same immutable revision.
4. Refactor `TimeframeOptimizer.optimize`:
   - New signature (backward compatible):
     `optimize(config, export_dir=None, export_signals=True, export_trades=True, *, snapshot=None, feature_cache=None, perf=None, export_mode=None)`.
   - If `snapshot is None`, build a one-scan snapshot internally using current
     repository/fetch behavior; if `SWEEP_SHARED_CACHE_ENABLED=False`, bypass
     shared feature cache (but still refactor-safe path should equal legacy).
   - Pass snapshot frames/anchors and perf/cache context into
     `_run_optimizer_tfs`; ensure each strategy call gets a copy equivalent to
     current `defensive_copy`/`isolate_ohlcv` flow (exact column order/dtypes).
5. Wire scan lifecycle:
   - `live_feed_iteration._iteration_body`: create one `MarketDataSnapshot`
     before branching on `run_all_presets`; pass into
     `_run_all_presets`, `_run_single`, or `_run_gradual`.
   - `_run_gradual`: pass the same snapshot to every `optimizer.optimize`
     call (stages differ only by `selected_timeframes`/config overrides; no
     refetch/resample per stage).
   - `_run_single`: pass same snapshot.
   - `_run_preset_row` / `_run_all_presets`: same snapshot; no snapshot build
     inside per-preset loop.
   - Replay uses identical path because `_run_historical_session` calls
     `_run_live_feed_session`.
6. Add mutation guards/tests (see §4): shared snapshot cannot be mutated by
   presets/backtests; live bar-store updates during scan don't affect frozen
   snapshot; next scan sees new revision.
7. Benchmark again (`Serial, shared data cache`); profile numbers recorded.

**Exit gate P1:** all regression/equivalence tests pass across replay +
live-mode simulation; new snapshot invalidation tests pass; serial baseline
vs snapshot path outputs identical for single/gradual/all-presets/snapshot
mode; no stale cache across triggers; cache/work reductions measured.

---

### Phase 2 — Shared feature cache, logging/export modes (P1)

#### 2A. Feature cache

1. Implement `execution/feature_cache.py`:
   - `FeatureCache` with LRU/scan lifetime, hit/miss counters, contextvar scope.
   - Key builders as §2.2; unit tests mutate every relevant config attribute
     and data revision to assert cache miss/no leakage.
2. Refactor `IndicatorEngine.compute` (`strategies/indicator_engine.py`):
   - If `current_feature_cache()` present and `SWEEP_SHARED_CACHE_ENABLED`:
     look up/store classic EWM and DAG results by complete key.
   - Classic cache: keep `LIVE_INDICATOR_CACHE=1` behavior compatible; route
     through new cache or preserve old global cache when requested. Store
     immutable values; on hit assign fresh Series/arrays.
   - DAG cache: cache `compute_indicators_dag` result columns/attrs; preserve
     dependency/freshness checks; test `df.attrs["_dag_computed"]` behavior.
   - Never cache per-bar values across snapshot revisions; key includes
     snapshot revision/frame token.
3. Wire FeatureCache through `_run_optimizer_tfs` / `EMAStrategy` via context
   manager. No changes to signal formulas.
4. HTF anchor/merge reuse is already provided by `MarketDataSnapshot`; add
   merge cache in `optimizer_tf` keyed per §2.1 and verify exact
   `merge_asof`/lag output for legacy, preset 32/33, and live-envelope configs.
5. Optional pattern cache: leave disabled/deferred until profile evidence;
   only implement with complete config key if it is material.

#### 2B. Logging reduction (live + replay)

1. Add logging profile overlay (e.g. `SWEEP_LOG_PROFILE=routine|verbose`,
   with existing `TRADING_ENGINE_TRACE=1` forcing verbose):
   - Routine profile suppresses high-frequency per-bar/per-trade-target/per-preset
     DEBUG from `strategies`, `execution`, `indicators`, `engine` flow/targets
     and `market_data` per-tick chatter while preserving:
     - WARNING/ERROR/exception tracebacks;
     - execution-state writes, ledger/promotion/carry events, trade
       open/close summaries, trigger/coalescing warnings, live connection/
       reconcile warnings, and any audit lines needed to reconstruct positions;
     - `live_feed_run.log`/`live_feed_session_summary.csv` event lines.
   - Add concise INFO summaries where an existing DEBUG line is required as
     audit (e.g. trade open/close summary) rather than keeping full verbose
     lines.
   - Do not alter formatting/rotation/audit config for non-`trading_engine`
     loggers; keep async queue handler intact.
2. Benchmark log bytes/lines before/after in replay + live; document verbose
   env instructions in `docs/liveBacktest.md`.

#### 2C. Export modes

1. Add `ExportPolicy`/mode resolution (`full` default; live default `full`):
   - `full`: current files/metadata/headers/duplicate writes exactly.
   - `summary`: keep all load-bearing artifacts from `75Seconds.md` §2.3:
     - `preset_comparison_*.csv` in run dir and persistent state dir;
     - stable-winner history/state/stability files;
     - `execution_state_<date>.json` + archive history;
     - `trades_<tf>.csv` for any preset currently open in execution ledger
       (and presets needed by `_resolve_carried_close`) + current winner;
     - winner/needed `signals_<tf>.csv` or in-memory consumer replacement so
       `_build_latest_values`/output-contract behavior is preserved;
     - live option-bridge-watched files under `exports/live_feed_<date>/` with
       unchanged paths/schemas/write atomicity assumptions;
     - summary/reporting artifacts required by existing consumers (audit matrix
       per file before removal).
   - `none`: in-memory results only; **rejected/forced off for live and
     option-bridge sessions**; allowed for offline profiling/benchmarks only.
2. Modify `optimizer.optimize`/`optimizer_tf` to accept `export_mode`/booleans;
   pass `ExportPolicy.should_write_signals(tf, preset, ledger_state)` etc.
   Avoid full diagnostic columns/exports only when genuinely unused by
   consumers; preserve additive columns/schema/metadata header behavior and
   component prefix stripping (`column_export_strip_prefix`).
3. Optimize duplicate writes carefully (comparison written to both run/state
   dirs, latest-values CSV re-read): only change after contract tests; keep
   exact file contents/headers where watched/tested.
4. Test export contract with existing `tests/integration/test_export_contract.py`
   plus new `summary`/`none`/carried-close tests.

**Exit gate P2:** feature cache key/mutation/invalidation tests pass; full
output equivalence replay+live; export contract tests pass; log-output
measurements recorded; benchmark (`Serial shared cache`, plus log/export
variants) recorded.

---

### Phase 3 — Optional persistent Windows worker pool (P2)

Only proceed if serial cached runs still miss targets in replay/live. Keep
production defaults serial (`LIVE_BACKTEST_WORKERS=1`,
`PARALLEL_PRESET_ENABLED=False`).

#### 3A. Extract shared pure preset runner

1. In `execution/preset_runner.py`, factor the compute part of
   `_run_preset_row`:
   - clone/validate preset config exactly as current;
   - call `TimeframeOptimizer.optimize` on snapshot with same export policy;
   - produce `PresetComputeResult` DTO.
   - Serial `_run_preset_row` calls this runner in-process, then executes the
     existing parent-only post-processing (reports, open positions, stability
     row, early exec-state guard). This refactor must be verified **before**
     enabling workers; it removes duplicated logic risk.
2. Keep parent-only logic in one `PresetResultProcessor`/helper:
   - `_filter_to_today`/recompute summary/top10, `_print_and_save`, open
     positions collection, stability metrics, results row dict, early
     execution-state write guard. Workers never execute these.

#### 3B. Worker DTO and snapshot loading

1. `execution/preset_worker.py`:
   - Top-level `run_preset_worker(task: dict | PresetTask) -> PresetComputeResult`
     (picklable, no closures/default process state dependencies).
   - Worker initializer receives lightweight settings (snapshot cache root,
     logging verbosity, export roots); maintains process-local
     `_SNAPSHOT_CACHE: dict[str, MarketDataSnapshot]`.
   - On first task with new `snapshot_revision`, load snapshot file once,
     enforce read-only/copy semantics, cache; subsequent presets on same
     worker reuse it. Evict older revision (`keep latest`/bounded default 1–2;
     config/constant) to bound RAM. If `PARALLEL_SNAPSHOT_CACHE_ENABLED=False`,
     load per task (still not per preset DataFrame payload).
   - Worker computes perf submetrics and returns them in result; no direct
     writes to `logs/application.log`, ledger, execution state, option bridge,
     `LiveBarStore`, or `LiveFeedRepository`.
   - If snapshot loading/dtype check fails, mark preset error / fail cleanly
     to parent; never silently substitute stale snapshot.
2. Snapshot serialization:
   - Parent Snapshot Manager writes one immutable snapshot payload per
     revision when parallel enabled (atomic temp→replace) under cache root
     outside `exports/live_feed_*`.
   - Include base+prepared frames (or enough to reconstruct), revision, config
     metadata; verify frame equality round-trip in tests.
   - Evict/delete snapshot files only after all in-flight tasks for that
     revision complete/acknowledged.

#### 3C. Persistent `PresetWorkerPool`

1. Implement class with Windows spawn:
   ```python
   class PresetWorkerPool:
       def __init__(self, workers, initializer=None, initargs=()):
           self.executor = ProcessPoolExecutor(
               max_workers=workers,
               mp_context=multiprocessing.get_context("spawn"),
               initializer=initializer,
               initargs=initargs,
           )
       def submit(self, task): return self.executor.submit(run_preset_worker, task)
       def shutdown(self): self.executor.shutdown(wait=True, cancel_futures=True)
   ```
2. Lifecycle:
   - Owned by `Application` (or session runtime), created lazily on first
     enabled parallel scan, reused across all live scans and live
     `single`/`gradual`/`all-presets` tasks. Do not create per scan/stage.
   - Close in `Application.run_live_feed_backtest` `finally` (and replay exit
     path/atexit/test fixtures). Handle `BrokenProcessPool`/worker crash:
     cancel pending, mark affected presets error or retry serially once per
     policy, recreate pool once if still parallel; log warning; never leave
     hung futures.
   - Pool admission guard uses `system_resources.py`:
     effective workers = min(LIVE_BACKTEST_WORKERS, PARALLEL_WORKER_MAX,
     max(1, cpu_count - PARALLEL_RESERVED_CPU_CORES)); verify available RAM
     ≥ PARALLEL_RESERVED_RAM_GB (and reasonable worker memory); otherwise
     serial fallback with warning; record decision in `[PERF]`.
3. Scheduling stable winner first:
   - In `preset_sweep._run_all_presets`, build task list in existing stable
     winner-first order; submit stable winner first, then remaining presets.
   - As futures complete, process result through shared parent post-processor;
     if stable winner result arrives and passes existing guards, parent calls
     the same early execution-state write path (`_write_backtest_execution_state`,
     `partial=True`) **before** waiting for remaining presets. Record
     `execution_state_publish_latency_ms`.
   - Keep `results` keyed by preset key and assemble in deterministic original
     preset order for `_finalize_preset_sweep`; preserve `open_positions_all`
     ordering/final ranking/comparison output exactly.
   - Preserve early-write incumbent guard, negative-day/partial rules, skip/
     clone logic, validation errors, and post-sweep final state write overwrite
     semantics.
4. Single/gradual live paths:
   - Use same snapshot/caches; parallel optimization applies where multiple
     preset/preset-row tasks exist (all-presets). Single has one preset (no
     process benefit); gradual stages remain sequential by plan but share the
     persistent pool for any parallel preset work if introduced later; do not
     change gradual stage order/state writes.

**Exit gate P3:** bench matrix (§5) shows measurable live/replay benefit;
serial-vs-parallel equivalence exact; stable-winner early-write test; Windows
spawn/pickle/snapshot-load-once tests; resource fallback tests; worker crash
tests; live validation shows no trigger coalescing/feed degradation.

---

### Phase 4 — Profile-driven Pandas/hotspot work (P2/P3)

Only if Phase 0 profile shows remaining hotspots after Phases 1–3:

- Precompute canonical IST datetime/merge-ready anchor frames once per snapshot.
- Remove redundant copies/conversions where mutation tests prove safe; never
  remove `defensive_copy`/`isolate_ohlcv` without proof.
- Avoid repeated `pd.concat`, repeated `merge_asof`, repeated resampling; keep
  exact column order/dtypes/NaN/rounding/lag semantics.
- Compute trace/diagnostic columns only when trace/debug mode enabled; verify
  these columns are not part of signal/backtest decisions or required export
  schemas.
- Numba/NumPy rewrite only after profiling proves a Python/NumPy hotspot; no
  new dependency without approval.

---

## 4. Test plan and verification artifacts

### 4.1 Baseline/final regression commands

Run before and after every phase in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pytest `
  tests\regression\test_live_session_equivalence.py `
  tests\integration\test_historical_same_flow.py `
  tests\integration\test_export_contract.py `
  -q
```

Record known pre-existing failures separately (collection errors:
`tests/unit/test_candle_angle.py`, `tests/unit/test_forming_bars.py`; known
one-ULP ATR mismatch in
`test_live_session_equivalence.py::test_preset10_signals_and_trades_match_recorded_session`
on 2026-12-21 09:15 bar as documented in `75Seconds.md`). Do not loosen tests
to hide new mismatches.

### 4.2 New unit/integration tests (proposed files)

| Test file | Coverage |
|---|---|
| `tests/unit/test_sweep_perf.py` | timer fields/enable-disable, no per-bar logs, live metadata/coalescing/publish latency, output invariance, worker metrics aggregation |
| `tests/unit/test_scan_snapshot.py` | base frame fetch/merge/slice/resample exact parity; revision changes on new bar; live revision freeze isolation; gradual stages reuse one snapshot; mutation/read-only guard; replay vs live path |
| `tests/unit/test_feature_cache.py` | key sensitivity for every config/data input; classic+DAG hit/miss; copied outputs prevent mutation; eviction/bounds; stale revision recompute; legacy `LIVE_INDICATOR_CACHE` compatibility; `df.attrs` freshness |
| `tests/unit/test_htf_merge_cache.py` | anchor variants legacy/preset32/33/live envelope distinct; exact `_compute_trend`/`htf_today`/merge_asof/lag outputs; config-key isolation |
| `tests/integration/test_live_snapshot_flow.py` | live-mode simulation with LiveBarStore + new bars during scan; single/gradual/all-presets/snapshot paths use one snapshot; early execution-state write/guard ordering; option-bridge files unchanged |
| `tests/unit/test_export_modes.py` | full/summary/none policies; required artifacts per §2.3; carried-close reader still works; live `none` rejected; metadata/additive columns/prefix stripping preserved |
| `tests/unit/test_preset_worker.py` | top-level worker picklability under Windows spawn; persistent pool created once across scans/stages; snapshot loaded once per revision and cached, evicted/reloaded on revision change; small task descriptors; deterministic result order; worker crash/fallback; parent-only ledger/state writes; resource guard fallback; stable-winner first submission/early publish with mocked slow workers |
| `tests/unit/test_logging_profiles.py` | routine vs verbose levels; required audit/warning/order lines retained; `TRADING_ENGINE_TRACE=1` restores DEBUG; live_feed_run.log unchanged format |
| `tests/unit/test_config_perf_flags.py` | env/config parsing, defaults, validation bounds, precedence, kill switches; existing config defaults test unaffected |

### 4.3 Equivalence harness

Create a small comparison helper/script (or test fixture) that runs the same
inputs through:
- `original` baseline commit/behaviour snapshot (or uncached serial mode
  generated before optimization),
- optimized serial cached mode,
- optimized parallel mode (when enabled),
across `single`, `gradual`, `all-presets`, live snapshot mode, and replay.

Compare:
- exact: row count/order, timestamps, `signal`, `pattern`, `entry_method`,
  `signal_stage`, `signal_block_reason`, direction, exit reason, preset/tf
  keys, trade membership/order, ranking/status, file presence/columns/metadata;
- floats (`ema_fast`, `ema_slow`, slopes, `atr`, `entry_price`, `stop_loss`,
  `target`, `exit_price`, `pnl`, aggregate PnL): `rtol=1e-9, atol=1e-6` with
  exact NaN/NA matching (prefer bitwise equality);
- execution-state JSON ledger open/closed positions/realized_pnl/promotion
  history; report any difference beyond tolerance as blocker.

---

## 5. Benchmark and live validation runbook

### 5.1 Configurations

Run each configuration on the **same** 2026-12-28 replay data (and a live
session/approved live harness) with stable-winner skipping disabled for
full-sweep baseline (`LIVE_SKIP_PRESETS_ENABLED=false`) and record trigger
mode/timeframe/run plan:

| Config | Settings (env) |
|---|---|
| Serial no cache (baseline) | `SWEEP_SHARED_CACHE_ENABLED=false`, `PARALLEL_PRESET_ENABLED=false`, `SWEEP_PERF_ENABLED=true` |
| Serial shared cache | `SWEEP_SHARED_CACHE_ENABLED=true`, `PARALLEL_PRESET_ENABLED=false` |
| 4 workers + shared cache | `PARALLEL_PRESET_ENABLED=true`, `LIVE_BACKTEST_WORKERS=4`, `PARALLEL_WORKER_MAX=4` |
| 6 workers + shared cache | `PARALLEL_PRESET_ENABLED=true`, `LIVE_BACKTEST_WORKERS=6`, `PARALLEL_WORKER_MAX=6` (benchmark override; production default max 4) |

Record required metrics for every run: `scan_duration_ms`, `worker_startup_ms`
(first scan/pool creation vs steady-state), `snapshot_load_ms`,
`serialization_ms`, `preset_compute_ms`, `result_collection_ms`,
`peak_memory_mb`, CPU utilization, `trigger_coalesced`,
`execution_state_publish_latency_ms`; plus cache hit/miss counts, data
revision/sizes, worker count, cold/steady-state flag, log bytes/lines, export
counts/bytes.

### 5.2 Live acceptance checklist

- Run during an approved live paper/observation/market-hours window with real
  Dhan WebSocket feed and normal trigger configuration.
- Confirm no `backtest took ...s, longer than trigger interval ...` coalescing
  warning; record edge cases if any.
- Confirm live `LiveFeedDriver.poll()`/pace/tick ingestion continues unaffected
  while scan runs; no dropped ticks/bars/duplicate bars.
- Confirm live execution-state early publish matches existing guards/timing;
  option bridge receives unchanged files/schemas and reacts normally.
- Confirm export/log reductions preserve live operational/audit messages;
  option-bridge-watched directory has no new unrelated files (snapshots live
  outside it).
- Confirm rollback flags restore serial/no-cache/full-export/verbose behavior
  without restart hazard.

---

## 6. Rollout, defaults, and rollback checklist

1. **Development rollout order:** Phase 0 → Phase 1 → Phase 2 → Phase 3 →
   Phase 4. Each phase ships with tests passing; new behavior behind opt-in
   flags until its equivalence/live gate passes.
2. **Production defaults (after gates):**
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
   `SWEEP_EXPORT_MODE=full` for live (until bridge/audit sign-off); `none`
   rejected in live. `SWEEP_LOG_PROFILE` routine for live/replay after audit
   review; verbose restores current DEBUG.
3. **Kill switches/rollback:** set `SWEEP_SHARED_CACHE_ENABLED=false` to return
   to uncached computation; `PARALLEL_PRESET_ENABLED=false` and
   `LIVE_BACKTEST_WORKERS=1` to return serial; `SWEEP_EXPORT_MODE=full` to
   restore all exports; `TRADING_ENGINE_TRACE=1` / verbose profile to restore
   debug logs. Every flag must be independent and tested.
4. **Documentation/log change:** update `docs/liveBacktest.md` with flags,
   benchmark commands, live validation results; update `indentified_logger.md`
   after each implementation phase.

---

## 7. Risk register and mitigations

| Risk | Mitigation |
|---|---|
| Stale cache across live scans | Revision from LiveBarStore/repo; scan-scoped snapshot; next trigger rebuilds on revision change; tests append live bars during scan |
| Shared frame mutation by strategy/backtest | Store read-only/canonical copies; return defensive copies; test preset A cannot alter preset B; keep existing isolation semantics |
| HTF/date/clock drift from moving anchors | Extract exact `_compute_trend`/`htf_today` code; include all config knobs in variant key; golden comparison tests for legacy/preset 32/33/live envelope |
| Worker snapshot serialization changes dtypes/floats | Use dtype-preserving binary format (pickle/pandas); round-trip `assert_frame_equal`; exact equivalence tests; snapshot load once/read-only |
| Snapshot files flood option bridge watcher | Store under cache root **outside** `exports/live_feed_<date>/`; atomic writes; cleanup after tasks finish |
| Windows spawn errors/recursion/pickling | Top-level worker functions; `if __name__ == "__main__"` guard; spawn context; picklability tests; pool fallback |
| Worker crash/hang blocks live sweep | Timeouts/cancel, `BrokenProcessPool` handling, serial retry/fallback with warning, pool recreation once, deterministic results preserved |
| Stable winner delayed/duplicated state writes | Parent-only writer; stable task submitted first; early result processed via same guard; test mocked slow workers; final write still overwrites as before |
| Export/log reduction hides audit or breaks bridge/carried close | Explicit artifact/consumer matrix; full default live; export contract tests; `trades_<tf>.csv` for ledger-open presets; audit lines preserved; verbose switch |
| Moving too fast changes trading results | Phase gates: regression + equivalence before defaults; every phase has kill switch; pre-existing failures recorded separately |
| Resource exhaustion in live host | CPU/RAM admission check, reserved core/RAM config, serial fallback, worker count max 4 default, benchmark persistent startup/memory |

---

## 8. First implementation tasks (ordered checklist)

1. [ ] Capture replay baseline profile and live baseline plan/measurement;
       record known pre-existing failures.
2. [ ] Add config/env flags with safe defaults + tests
       (`SWEEP_PERF_ENABLED`, `SWEEP_SHARED_CACHE_ENABLED`,
       `SWEEP_EXPORT_MODE`, worker/parallel/resource/snapshot-cache flags).
3. [ ] Implement `monitoring/sweep_perf.py` and instrument
       `_iteration_body`/`optimizer`/`optimizer_tf`/`EMAStrategy` pipeline.
4. [ ] Add `LiveBarStore.revision_snapshot()` and
       `LiveFeedRepository.freeze_market_snapshot()`; add revision tests.
5. [ ] Extract `execution/scan_snapshot.py` from `optimizer.py` data prep and
       anchor helpers; route `TimeframeOptimizer.optimize` through snapshot
       (no positional behavior change); add golden parity tests.
6. [ ] Wire one snapshot per scan into `_iteration_body` → `_run_single`,
       `_run_gradual` (shared across stages), `_run_all_presets`, and replay.
       Add live snapshot-isolation/invalidation tests; benchmark Phase 1.
7. [ ] Implement `execution/feature_cache.py` and integrate classic+DAG
       indicators and HTF merge/anchor caches; add key/mutation/equivalence
       tests; benchmark Phase 2A.
8. [ ] Add routine logging profile + export policy (`full` default live,
       `summary` preserving load-bearing artifacts, `none` forbidden live);
       run export contract/log tests and measure.
9. [ ] Refactor `_run_preset_row` into shared pure preset runner + parent
       post-processor; verify serial equivalence before any worker code.
10. [ ] Implement `preset_worker.py` (top-level worker, snapshot cache,
        persistent `PresetWorkerPool`, resource guards), stable-winner-first
        scheduling, parent-only state/ledger writes; run full bench matrix and
        Windows spawn tests; keep defaults serial until live validation passes.
11. [ ] Run live validation checklist, finalize defaults/docs/logger, record
        benchmark and live validation results.
