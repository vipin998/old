# Architecture

## Purpose

`trandFinder` is the **live market-feed execution path** of the original
`ema_backtesting_framework` project, extracted into an independent package.
This build implements the "Live market feed backtesting (WebSocket)" flow,
plus a **HISTORICAL replay mode** that runs the exact same live pipeline on
recorded ticks (`DATA_MODE=HISTORICAL`, see `docs/liveBacktest.md`): the
WebSocket is swapped for `HistoricalTickSource` and the wall clock for
`ReplayClock` — nothing downstream changes. Historical REST backtesting,
scanner replay, parameter optimization and the paper/live trade executor
remain out of scope. The only historical-REST code that runs is the warm-up
fetch, which is part of the live flow.

## Execution flow (Quick-Live)

```
answers file ──► answers.py (strip '#', keep blanks) ──► main.py
                                                          │ choice "1"
                                                          ▼
                                       prompts.input.InputHandler.collect()
                                       (43 prompts: same defaults as original
                                        + data-mode LIVE/HISTORICAL line)
                                                          │ BacktestConfig
                                                          ▼
                                       engine.Application.run_timeframe_optimization()
                                          ├─ _prepare_backtest(): pandas strict mode,
                                          │    negative-shift ban, normalization
                                          │    lookahead check, merge_asof audit,
                                          │    config validation
                                          └─ run_live_feed_backtest()
                                              ├─ env overrides
                                              ├─ LiveBarStore (exports/live_feed_<date>)
                                              │    ├─ repository.BarMemoryStore (memory + trim)
                                              │    └─ persistence.BarCsvWriter / TickCsvWriter
                                              ├─ market_data.LiveFeedRepository
                                              │    └─ DhanRepository REST warm-up (10 days)
                                              ├─ candles.LiveBarBuilder (reconcile_fn=repo)
                                              │    ├─ dedup.TickDedupRing
                                              │    └─ bucket.BucketAccumulator (+VolumeDeltaTracker)
                                              ├─ market_data.LiveFeedClient (DhanHQ MarketFeed v2)
                                              │   └─ HISTORICAL: market_data.HistoricalTickSource
                                              │      (recorded ticks, same interface; clock → ReplayClock,
                                              │       session dir → exports/replay_<date>)
                                              ├─ monitoring.LiveFeedDriver
                                              └─ _run_live_feed_session()
                                                  └─ per finalized 1m bar:
                                                     _run_live_feed_iteration()
                                                       └─ _run_all_presets()  [33 presets]
                                                          per preset:
                                                            risk.presets overrides
                                                            execution.TimeframeOptimizer.optimize()
                                                              ├─ fetch 1m/1h/1d (store + cache)
                                                              ├─ resample 10 TFs (right/right)
                                                              ├─ MTF anchor trends (5m/15m/1h/1d)
                                                              ├─ strategies.EMAStrategy.generate_signals()
                                                              │    (indicators DAG, regime, entries,
                                                              │     volume filter, SL/TP, blocklist)
                                                              └─ execution.BacktestService.run()
                                                                   (bar-close exits, partials,
                                                                    trail, breakeven, EOD)
                                                          stability engine ranking
                                                          preset_comparison / open positions /
                                                          signal monitor CSVs
                                                          execution_state_<date>.json ledger
```

## Timestamp convention (canonical for ORB / HTF / look-ahead checks)

- **Bars are right-labelled IST** (`candles/multi_timeframe.py:58-72`,
  `bucket_label`): `datetime` is the bucket **END** completion label.
  `bucket_label` matches pandas `resample(..., closed="right", label="right")`,
  which is what `indicators/regime.py::_resample_ohlcv` uses (and the
  multi-timeframe resampling in `execution/optimizer_tf.py`).
- `execution/optimizer_tf.py::_canonical_ist_datetime` normalizes both sides of
  every `merge_asof` to the same IST-aware nanosecond dtype, so primary and
  secondary HTF anchors agree with the right-labelled base frame.
- **As-of rule:** a feature at decision time `T` may only use rows with
  `datetime <= T` (right label = completion time). ORB `[orb_start, orb_end)`
  is complete only at the bar labelled `orb_end`, and only when every expected
  ORB bucket is present (`orb_window_complete`); before that `orb_high`,
  `orb_low`, `orb_position` are NaN and `orb_available=False`. HTF anchors keep
  the existing forward lag (`htf_backtest_live_parity=True`, `htf_lag_bars=1`)
  so every `htf*` / `htf2*` column is shifted before gates read it.

## Signal-pipeline additions (Phases 1–4, shadow/flag first)

Pipeline order in `strategies/ema.py`:

```
IndicatorEngine.compute
  → PatternDetector.detect          (legacy labels + additive raw/reasons/guards)
  → RawCandidateExtractor.extract   (ctx-based; raw per-method candidates, pre-TrendFilters)
  → funnel.snap("pattern")
  → TrendFilters.apply → EntryAssembler.apply (regime split + veto reasons) → EntryGates.apply
  → SignalDecisionEngine.evaluate   (only when signal_decision_engine_enabled=True)
  → SignalBuilder.apply → ExitPlanner.apply → suppressors (warmup/forming/partial)
  → SignalDecisionEngine.finalize   (legacy_signal + candidate audit/shadow, never mutates `signal`)
```

New modules and responsibilities:

| Module | Responsibility | Default / flag |
|---|---|---|
| `strategies/candidate_extraction.py` | `RawCandidateExtractor.extract(ctx)` builds raw per-method masks from raw pattern/EMA evidence before restrictive TrendFilters; never mutates legacy masks | `raw_candidates_enabled=False` (also active when decision engine or `section18_shadow_mode` on) |
| `strategies/signal_decision_engine.py` | `SignalDecisionEngine.evaluate(ctx)` classifies `EntryCandidate`s into `EARLY`/`CONFIRMED`/`STRONG`/`REJECTED`/`NO_SIGNAL`/`NOT_SELECTED`, applies hard-veto invariants + deterministic arbitration (≤1 entry/bar), snaps stage funnel masks, writes additive diagnostic columns; `finalize(ctx)` attaches `legacy_signal` and writes candidate audit + shadow comparison when an output dir is configured | `signal_decision_engine_enabled=False` |
| `strategies/pattern_eligibility.py` | `PatternEligibilityEvaluator.evaluate(ctx, candidates)` / `compute_evidence(ctx)` applies method-specific Big Body / Pin Bar / Engulfing / body-position / EMA-extension quality filters and publishes evidence columns only under the master flag | `pattern_quality_filters_enabled=False` + per-filter flags |
| `monitoring/candidate_audit.py` | Append-only JSONL writer with exact 21-field `CANDIDATE_AUDIT_FIELDS`, deterministic `CAND-` ids (`symbol|tf|bar_end|direction|method`), `join_early_entry_state` post-hoc lifecycle join | gated by shadow/decision-engine output dir |
| `indicators/regime.py` | Five-state `market_state`; right-labelled ORB as-of masking (`orb_high_raw`, `orb_low_raw`, `orb_available`, `orb_window_complete`) | `orb_asof_enabled=True` (validated safe default; legacy branch preserved) |
| `utils/guards.py` | Typed config getters (`get_nonnegative_float`, `get_positive_float`, `get_nonnegative_int`, `get_positive_int`, `get_boolean`) + `resolve_config_value` strict/shadow bridge | zero semantics preserved; `config_validation_strict=False` default |
| `utils/validation.py` | Schema validation rejects bool as int/float, wrong list items, invalid enum values, non-finite floats | always on for config validation |
| `models/backtest_config.py`, `config/schema.json` | All Phase 1–4 config keys, bounds and cross-parameter rules | schema + dataclass agree (canonical `pattern_position_atr_mult=1.5`) |
| `engine/section18_runtime.py` | Feeds candidate audit from early-entry lifecycle events, keeps stable first-event `bar_end` / `CAND-` id, selective terminal flush; shadow comparison unchanged | existing `section18_shadow_mode` / `signal_decision_engine_enabled` |

Key contracts: `signal_stage` (per-bar quality) is independent of the
`EarlyEntryState` lifecycle enum (`WATCH`/`READY`/`TRIGGERED`/`CONFIRMED`/
`REJECTED`/`EXPIRED`; no `STRONG`); hard vetoes force `signal_executable=False`
even for `EARLY`; `ShadowModeComparator._norm_signal` keeps its six-field
shape; new CSV columns are additive only and `strip_component_prefixes` leaves
them intact.

## Module map (original → new)

| Original (`ema_backtesting_framework`)          | New (`trading_engine`)                  |
|-------------------------------------------------|-----------------------------------------|
| `src/application.py` (live path)                | `engine/live_engine.py`                 |
| `src/stability_engine.py`                       | `stability/engine.py`                   |
| `src/models/backtest_config.py`, `trade.py`     | `models/`                               |
| `src/config/dhan_config.py`                     | `config/settings.py`                    |
| (new)                                           | `config/live_config.py` (TOML)          |
| `src/factories/dependency_container.py`         | `factories/`                            |
| `src/factories/strategy_factory.py`             | `strategies/factory.py`                 |
| `src/repositories/dhan_repository.py`           | `market_data/dhan_rest.py`              |
| `src/repositories/base_repository.py`           | `market_data/base.py`                   |
| `src/repositories/repository_cache.py`          | `market_data/cache.py`                  |
| `src/repositories/live_feed_client.py`          | `market_data/feed_client.py`            |
| `src/repositories/live_feed_repository.py`      | `market_data/live_repository.py`        |
| (new, transport for DATA_MODE=HISTORICAL)       | `market_data/historical_tick_source.py` |
| `src/services/live_bar_builder.py`              | `candles/builder.py`                    |
| `src/services/live_bar_store.py`                | `candles/store.py`                      |
| `src/services/live_feed_driver.py` (live half)  | `monitoring/driver.py`                  |
| `src/strategies/indicator_dag.py`               | `indicators/dag.py`                     |
| `src/strategies/regime_detector.py`             | `indicators/regime.py`                  |
| `src/strategies/ema_strategy.py`                | `strategies/ema.py`                     |
| (new, Phase 2 raw candidates)                    | `strategies/candidate_extraction.py`    |
| (new, Phase 2 candidate audit)                   | `monitoring/candidate_audit.py`         |
| (new, Phase 3 shadow decision engine)            | `strategies/signal_decision_engine.py`  |
| (new, Phase 4 quality filters)                   | `strategies/pattern_eligibility.py`     |
| `src/ui/input_handler.py` (RR presets)          | `risk/presets.py`                       |
| `src/ui/input_handler.py` (collect)             | `prompts/input.py`                      |
| `src/services/backtest_service.py`              | `execution/backtester.py`               |
| `src/services/timeframe_optimizer.py`           | `execution/optimizer.py`                |
| `src/services/performance_analyzer.py`          | `execution/analyzer.py`                 |
| `src/services/session_manager.py`               | `storage/session.py`                    |
| `src/services/file_io.py`                       | `storage/file_io.py`                    |
| `src/services/ist_timezone.py`                  | `utils/timezone.py`                     |
| `src/services/pandas_guard.py`                  | `utils/guards.py`                       |
| `src/services/column_registry.py`               | `utils/columns.py`                      |
| `src/services/json_loader.py`                   | `utils/json_loader.py`                  |
| `src/services/config_validator.py`              | `utils/validation.py`                   |
| `src/services/lint_rules.py`                    | `utils/lint.py`                         |
| `src/services/worker_guard.py`                  | `utils/workers.py`                      |
| `src/services/replay_clock.py` (Real + Replay)  | `utils/clock.py`                        |

Removed (still out of scope): `trade_executor.py`,
`parameter_optimizer.py`, `winrate_optimizer.py`, `dtype_guard.py`,
`rate_limiter.py`, `as_of_repository.py`, `replay_feed_client.py` (the
original WebSocket-replay client; replaced by the recorded-ticks
`historical_tick_source.py`), `visualizer.py`, the scanner/historical-REST
entry points in `application.py`, and the historical data-source branch of
the dependency container. The `data_mode`/`replay_*` config fields, the
`DATA_MODE`/`REPLAY_*` environment overrides and the replay prompt line were
re-added for HISTORICAL replay of recorded live sessions (not the original
REST replay mode).

## Design decisions

- **Verbatim port, minimum rewrites.** Trading correctness and behaviour
  preservation outrank stylistic refactoring (per the project's priority
  order). The ported modules keep their original logic, calculation order
  and defaults; the extraction is validated by byte-identical outputs
  against the original source (see `docs/EXTRACTION.md`).
- **Answers file remains the canonical config.** Blank lines are meaningful
  answers, so `answers.py` preserves them exactly. The TOML loader is an
  additional, declarative surface that maps onto the same
  `BacktestConfig` and applies the same per-preset overrides.
- **Forming bars never reach the backtest.** The store only receives
  finalized bars; `identify_forming_bars` additionally excludes any bar
  whose bucket is still open at scan time (live parity).
- **Execution-state ledger is atomic and persistent.** `.tmp` +
  `os.replace` writes; positions carried forward across scans with
  price-drift normalization and winner-flip close resolution.
- **Clock abstraction.** The engine depends on a `RealClock`; tests freeze
  `ist_now` for determinism.
- **Type safety.** New code (entry points, presets, config, monitoring,
  clock, tests) is fully type-hinted and checked by mypy. The ported legacy
  modules are typed at their public boundaries and checked incrementally —
  they are deliberately excluded from strict mypy runs (documented in
  `pyproject.toml`) to avoid behaviour-risking rewrites.
- **Logging.** The engine keeps the original `live_feed_run.log` +
  console reporting (callback-based logger handles), while the process-wide
  stdlib logger (IST/Asia-Kolkata timestamps, stderr) covers startup/config/connection
  lifecycle. Credentials are never logged.
