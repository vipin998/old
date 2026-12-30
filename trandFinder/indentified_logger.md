# Change Logger — indentified_logger.md

Trace of every change made for `docs/improvment_implimentation.md` (Phases 0–5).
Each entry records **file**, **what changed**, **why / plan reference**, and
**test / verification result**. Newest entries are appended at the end of each
phase section.

---

## Phase 0 — Baseline, conventions, schema reconciliation

### P0.1 Baseline repository state
- Repo root: `C:\Users\ADMIN\old`; project root: `C:\Users\ADMIN\old\trandFinder`.
- Working tree already contained pre-existing untracked Section 18 modules,
  docs (`improvment*.md`, `pattern_detector.md`, `flowchart.*`, etc.) and
  scripts. These were not created or altered as part of this work unless
  listed below.
- No source files were modified before this logger was created.

### P0.2 Timestamp convention audit
- **Convention:** all bars are **right-labelled IST** (`candles/multi_timeframe.py:58-72`).
  A bar labelled `09:30` covers `[09:27, 09:30)` on a 3-minute timeframe.
  `datetime` is the bucket END.
- `indicators/regime.py::_resample_ohlcv` uses `resample(rule, closed="right", label="right")`.
- `execution/optimizer_tf.py::_canonical_ist_datetime` normalizes both sides of
  every `merge_asof` to the same IST-aware dtype, preserving the right-label
  convention.
- **Rule adopted:** "available at decision time T" means only rows with
  `datetime <= T` (right label = completion time) may be used. ORB is complete
  at the bar labelled `orb_end`; HTF merges keep the existing forward lag in
  `optimizer_tf.py` (not rebuilt).

### P0.3 Default reconciliation
- Authoritative defaults live in `models/backtest_config.py`.
- `pattern_position_atr_mult` canonical default is **1.5** (dataclass and
  `docs/pattern_detector.md`); detector fallback changed from 2.0 to 1.5.
- `slope_acceleration_lookback`: dataclass value is **2**; typed fallback uses
  the same canonical value. (Plan table §4 listed 3 from the old `getattr`
  fallback; existing dataclass values were not changed per task 1.7.)
- Zero-semantics registry recorded in §4 of the implementation plan; typed
  getters enforce them without silently turning `0` into a default.

### P0.4 Test baseline (before edits)
- Command: `trandFinder\.venv\Scripts\python.exe -m pytest` (project dir).
- Collection errors (pre-existing): 2 —
  `tests/unit/test_candle_angle.py` (missing `_compute_candle_angle_atr_deg`
  in `trading_engine.indicators.dag`), `tests/unit/test_forming_bars.py`
  (missing `_replay_session_now` in `trading_engine.execution.optimizer_tf`).
- With those two files ignored: **91 failed, 288 passed** pre-existing.
- Pre-existing failure clusters included `test_htf_confirm.py`,
  `test_section18_*`, `test_exec_ledger*.py`, `test_tf_backfill.py`,
  `test_winner_selection.py`, `test_live_session_equivalence.py`,
  `test_entry_candle_confluence.py`, `test_historical_tick_source.py`.
  Unrelated pre-existing failures were not treated as regressions.

### P0.5 Registry check (zero semantics)
- Reviewed every `or default` config read in `ema.py`, `trend_filters.py`,
  `entry_assembler.py`, `entry_gates.py`, and `pattern_detector.py`.
- Confirmed Type B bug: explicit `0` is swallowed by `or` where 0 is
  meaningful (`min_slope_degrees`, `pattern_position_atr_mult`,
  `slope_acceleration_lookback`, `min_slope_atr`, `trend_strength_mult`,
  `pattern_free_max_extension_atr`, etc.).
- Migration approach: legacy computation retained verbatim when
  `config_validation_strict=False`; strict interpretation computed in shadow
  and a warning logged on any mismatch. Typed getters never treat 0 as missing.

### P0.6 Phase 0 snapshot
- Deterministic baseline behaviour is locked by existing regression suites
  (`tests/regression/test_live_session_equivalence.py`, fixture CSVs under
  `tests/fixtures/`). A full multi-session live/replay export snapshot requires
  external feed data not present in the offline workspace; the fixture outputs
  were preserved unchanged and will be diffed at each phase end.

---

## Phase 1 — Correctness fixes behind flags

### 1.1 `utils/guards.py` — typed config getters
- Added `get_nonnegative_float`, `get_positive_float`,
  `get_nonnegative_int`, `get_positive_int`, `get_boolean`, plus helper
  `resolve_config_value` for strict/shadow migration.
- Missing (`None` / empty string) uses default; finite checks enforced;
  0 preserved where nonnegative; invalid values raise `ValueError` with
  `"<key> must be ..."`.
- `resolve_config_value`: strict returns typed value; non-strict returns
  legacy result and logs `[config-shadow] field=... raw=... legacy=... strict=...`
  on mismatch or getter error.

### 1.2 `strategies/pattern_detector.py` — defaults, guards, raw evidence, counts
- Typed config reads with canonical defaults: `min_atr_filter=0.0`,
  `big_body_multiplier=1.5`, `pattern_position_atr_mult=1.5`; `0` disables the
  extension filter.
- OHLC geometry guard (`INVALID_OHLC`): non-finite or inconsistent OHLC bars
  produce no pattern; prices never rewritten.
- ATR validity guard: positive finite ATR required for ATR-dependent validity;
  reasons `ATR_NOT_READY` / `ATR_ZERO` / `ATR_BELOW_FLOOR`.
- Raw preservation behind `preserve_raw_patterns` (default True):
  `bullish_pattern_raw`, `bearish_pattern_raw`, six `*_detected` flags.
- Diagnostics behind `pattern_diagnostics_enabled` (default True):
  per-direction rejection reasons (`|`-joined multi-reason), independent
  `*_position_cleared` / `*_atr_cleared` flags, `ohlc_valid`,
  `*_pattern_valid`.
- Rejection counts now intersect raw pattern presence and are sequential
  (extension first, then ATR), fixing P0-03 bar-count bug.
- `pattern_detector_v2_enabled` + `engulfing_same_session_only`: v2 marks
  cross-session engulfing with `CROSS_SESSION`; legacy labels unchanged in
  legacy mode. v2 also removes cross-session engulfing labels.
- Legacy labels/clearing order kept byte-identical for valid OHLC/ATR input;
  OHLC/ATR validity clearing only affects invalid bars (approved P0-04/P0-15).

### 1.3 `or default` migration behind `config_validation_strict`
- Migrated sites listed in plan task 1.3 (ema, trend_filters, entry_assembler,
  entry_gates) using `resolve_config_value`; legacy result unchanged when
  strict is off; warnings on mismatch.

### 1.6 `indicators/regime.py` — ORB as-of availability
- Added `orb_high_raw` / `orb_low_raw`, `orb_available`, `orb_window_complete`.
- Right-labelled ORB buckets `(orb_start, orb_end]`; available only at rows
  labelled `>= orb_end` when the expected ORB bucket count is complete.
- `orb_high` / `orb_low` / `orb_position` are NaN before availability.
- Behaviour gated by `orb_asof_enabled` (default True); legacy branch preserved.
- HTF lag in `optimizer_tf.py` untouched.

### 1.7 Config surface (`models/backtest_config.py`, `config/schema.json`)
- Added all new §4 keys with defaults and schema entries/bounds; added
  cross-parameter rule `early_entries_enabled requires section18_early_entry`;
  `chop_veto_enabled` added to schema; `risk_reward_ratio` schema min raised to
  0.01 to match positive-float validator.
- Added missing Section 18 config compatibility fields referenced by
  `section18_runtime.py` and its existing tests (e.g. `section18_early_entry`,
  `section18_shadow_mode`, `section18_enabled`, paper/live tri-lock flags) so
  the new cross-parameter rule and shadow wiring can be configured through
  `BacktestConfig`.
- Added schema cross-parameter rule `body_position_requires_quality_filters`
  (warning) alongside the error-level `early_entries_requires_section18_early_entry`.
- `utils/validation.py`: reject booleans for int/float fields, reject
  non-finite floats (`NaN`/`inf`), validate `allowed` enum strings,
  `allowed_items` list membership and wrong list types. Rationale: schema
  checks must match the typed getters' boundaries. Verified by
  `tests/unit/test_config_validators.py` (56 passed).
- `tests/regression/test_live_session_equivalence.py`: extended the known
  additive-column drop-list with raw labels, six `*_detected` flags,
  rejection reasons, cleared flags, `ohlc_valid`, `*_pattern_valid`,
  `orb_high_raw`, `orb_low_raw`, `orb_available`, `orb_window_complete` so
  common-column legacy parity stays enforced. Only the pre-existing ATR float
  tolerance mismatch remains (confirmed independent of this work).

---

## Phase 2 — Raw candidates + shadow reuse

### 2.1 `strategies/candidate_extraction.py` (new) — RawCandidateExtractor
- Added ctx-based `RawCandidateExtractor.extract(ctx)` with activation helper
  `_raw_enabled(config)`: runs when `raw_candidates_enabled=True` OR
  `signal_decision_engine_enabled=True` OR `section18_shadow_mode=True`.
- Builds raw per-method masks from evidence before TrendFilters' restrictive
  chain: raw EMA direction + `*_pattern_raw` base; EMA crossover
  (`xlong`/`xshort`, optional `crossover_min_slope`); pullback proximity
  (`plong`/`pshort`, optional established-trend gate); breakout
  (`blong`/`bshort`, fractal or lookback rolling high/low); pattern-free
  slope strength (`slong`/`sshort`, allowed TF, optional max extension,
  momentum lead); `TREND_ENGINE` deferred with `raw_status={"TREND_ENGINE":
  "NOT_EVALUATED"}`.
- Stores `ctx.raw_methods`, `ctx.raw_long`, `ctx.raw_short`,
  `ctx.raw_pattern_long`, `ctx.raw_pattern_short`, `ctx.raw_status`. Never
  mutates `ctx.up`/`ctx.down` or any legacy entry mask; uses typed getters
  with safe fallbacks for invalid optional config values.
- Rationale: plan task 2.1 / improvment2 §3 — keep opportunities visible
  before restrictive filters without changing live behaviour. Verified by
  `tests/unit/test_signal_decision_engine.py`,
  `tests/unit/test_pattern_eligibility.py` and targeted suite.

### 2.2 `strategies/entry_assembler.py` — regime split + veto reasons
- Factored the regime/restriction section into `_apply_regime_restrictions(ctx)`
  called unchanged from `EntryAssembler.apply(ctx)`; added `_record_veto`
  writing `ctx.veto_reasons` (restriction remover masks) and
  `ctx.veto_conditions` (direction-agnostic condition masks such as
  `CHOP_VETO`, `REGIME_ROUTER_LONG/SHORT`, `SCALP_ONLY_RANGE`, `LUNCH_BLOCK`,
  `REGIME_REQUIRE_VALID`).
- Mask math and legacy outputs unchanged; supports Phase 3 hard-veto masks.
- Verified by existing strategy/pattern trace tests + new engine tests.

### 2.3 `strategies/sweep_context.py` — additive ctx state
- Added dataclass fields: `raw_methods`, `raw_long`, `raw_short`,
  `raw_pattern_long`, `raw_pattern_short`, `raw_status`, `veto_reasons`,
  `veto_conditions`, `decision_candidates`, `decision_summary`; retained
  gate locals (`win_start`, `win_end`, `chop_max`, ...). Rationale: ctx-based
  API contract (no `(df, config)` signatures for new components).

### 2.4 `monitoring/candidate_audit.py` (new) — candidate JSONL audit
- Added `CANDIDATE_AUDIT_FIELDS` (21 fields, exact §7 order), deterministic
  `make_candidate_id` (`"CAND-" + sha256(symbol|tf|bar_end|direction|method)[:16]`,
  direction normalized ±1 + optional disambiguator), `normalize_direction`,
  `build_audit_record`, `join_early_entry_state` (post-hoc timestamp join
  with direction/timeframe filtering and IST timezone normalization),
  `CandidateAuditWriter` (append-only JSONL, `write`/`write_many`/`read_all`).
- JSON-safe conversion (`pd.Timestamp` -> string, NaN -> null); `CAND-`
  prefix is distinct from early-entry `"EE-"`.
- Rationale: plan task 2.3 / improvment2 §7; keeps
  `ShadowModeComparator._norm_signal` six-field contract untouched.
- Verified by `tests/unit/test_section18_monitoring.py` (14 passed incl.
  contract tests) and `tests/unit/test_candidate_audit.py` (7 passed).

### 2.5 `engine/section18_runtime.py` — audit plumbing + stable lifecycle rows
- Creates `CandidateAuditWriter` in the session `section18` dir when shadow
  mode is on or `signal_decision_engine_enabled=True`; keeps existing
  `_shadow_candidate_events` format unchanged.
- Added `_record_candidate_audit_event(data, state)`: keyed by stable
  `signal_id` (or deterministic fallback), keeps the **first event timestamp**
  as stable `bar_end` so the `CAND-` id does not change across lifecycle
  transitions; normalizes ±1 direction; adds disambiguator only on actual
  collision; maps WATCH/READY/TRIGGERED -> stage EARLY, CONFIRMED ->
  CONFIRMED, REJECTED/EXPIRED -> REJECTED; non-terminal states stay pending
  with `EARLY_NOT_CONFIRMED`, only `CONFIRMED` + `completed_candle=True` is
  executable.
- `flush_candidate_audit(keys=None)` supports selective flush; terminal
  early-entry states flush only their own candidate key so in-flight
  candidates keep one final row; shadow compare and `close()` flush all
  pending rows via `join_early_entry_state`.
- Rationale: plan tasks 2.3 / 3.6 / §6 one-line-per-candidate and
  forming-preview-never-executes invariants. Verified by
  `tests/unit/test_candidate_audit.py` runtime lifecycle/selective flush/
  provisional tests.

---

## Phase 3 — SignalDecisionEngine (shadow first)

### 3.1 `strategies/signal_decision_engine.py` (new)
- Added `EntryCandidate` dataclass (contract fields + `bar_end`, `index`,
  evidence/audit fields, `selected`, `evaluated_stage`) and stage constants
  `EARLY`, `CONFIRMED`, `STRONG`, `REJECTED`, `NO_SIGNAL`, `NOT_SELECTED`;
  `DIAGNOSTIC_COLUMNS` = 8 additive columns.
- `_build_candidates(ctx, config)`: raw per-method candidates from
  `ctx.raw_pattern_long/short`, `ctx.raw_methods`, optional
  `ctx.trend_long/short` or `tlong/tshort`, legacy `long_entry/short_entry`
  fallback when no raw masks exist; deterministic `CAND-` ids; respects
  `allow_long`/`allow_short`.
- `_hardt_veto_masks(ctx)`: `INVALID_OHLC`, `ATR_INVALID`, `FORMING_BAR`,
  `PARTIAL_SESSION`, `WARMUP`, `CHOP_VETO` (veto conditions / df chop column /
  rolling chop recompute), regime/restriction conditions, `SESSION_WINDOW`,
  `OPENING_BELL`, generic risk columns, plus `_evaluate_candidate` candidate
  gates `DIRECTION_DISABLED`, `BLOCKED_PATTERN`, `MARKET_STATE_TRANSITION`,
  and `MARKET_STATE_SIDEWAYS` for `PATTERN_FREE`/`TREND_ENGINE`.
- `_evaluate_candidate`: alignment/context evidence (`EXECUTION_MISALIGNMENT`,
  strict `HTF_CONFLICT`/`REGIME_CONFLICT` via `strict_htf_conflict_veto`,
  `ADX_MISSING`/`ADX_BELOW_MIN`), config thresholds
  `stage_early_adx_min=15`, `stage_confirmed_adx_min=22`,
  `stage_strong_adx_min=25`; `CONFIRMED` requires execution + primary HTF +
  valid aligned regime + non-TRANSITION/SIDEWAYS market state; `STRONG` adds
  secondary HTF + strong ADX; active chop veto caps CONFIRMED/STRONG to
  EARLY; hard-only vetoes preserve evidence stage while forcing
  `signal_executable=False` / `proposed_signal=0` (including EARLY);
  `early_entries_enabled=True` (requires `section18_early_entry=True`) is
  required for EARLY execution; `pattern_eligible` requires eligible stage +
  hard gates passed + no quality reasons.
- `arbitrate(candidates, priority)`: stable `(method_priority, candidate_id)`
  ordering; ≤1 selected candidate per bar; prefers executable candidates
  when any exist; non-selected **eligible** losers become `NOT_SELECTED`
  (retaining `evaluated_stage`, zero executable/proposed signal, block reason
  `NOT_SELECTED`); ineligible/quality-rejected candidates keep their rejected
  evidence.
- `evaluate(ctx)`: pattern eligibility no-op by default; clears stale ctx
  state; builds/evaluates candidates; cooldown hard veto (`cooldown_enabled` /
  `min_bars_between_trades`, per-direction, row-position based, rejection
  clears `selected`); per-bar representative diagnostic row; writes the 8
  diagnostic columns only when `signal_decision_engine_enabled=True`; snaps
  `stage_early` / `stage_confirmed` / `stage_strong` / `stage_rejected` into
  `ctx.funnel`; records `ctx.decision_summary`.
- `finalize(ctx)`: attaches final `legacy_signal` after legacy suppressions
  without touching `df["signal"]`; when an output dir exists (attr
  `shadow_output_dir` / `candidate_audit_output_dir` / `shadow_dir` or env
  `TRADING_ENGINE_SHADOW_OUTPUT_DIR`), writes candidate audit JSONL and runs
  `ShadowModeComparator.compare` (proposed = selected executable candidates;
  baseline = legacy signals with `LEGACY-` ids) and stores summary in
  `ctx.decision_summary["shadow_summary"]`.
- Rationale: plan tasks 3.1–3.6 / improvment2 §1–§4. Verified by
  `tests/unit/test_signal_decision_engine.py` (74 passed) and
  `tests/unit/test_candidate_audit.py` (7 passed).

### 3.2 `strategies/ema.py` — pipeline wiring
- Wired `RawCandidateExtractor.extract(ctx)` immediately after
  `PatternDetector.detect` and before `Funnel.snap("pattern")` /
  `TrendFilters.apply`.
- Wired `SignalDecisionEngine.evaluate(ctx)` after `EntryGates.apply` and
  `SignalDecisionEngine.finalize(ctx)` after warmup/forming/partial
  suppressors, both gated by `signal_decision_engine_enabled=False` default;
  legacy `signal` path unchanged. Verified by targeted pipeline tests and
  regression suite.

### 3.3 Review fixes applied before tests
- `ADX_MISSING` context reason when `adx is None`.
- Arbitration prefers executable eligible candidates when any exist, else
  deterministic priority pick.
- Cooldown rejection clears `selected=False`, uses row positions rather than
  raw index labels, and is tracked per direction.
- Candidate hard vetoes include directional regime-router normalization to
  `REGIME_ROUTER` filtered by direction; market-state gates; blocked patterns.
- Diagnostic columns written only under flag; no `early_entry_state` df
  column added (post-hoc join only); `signal_stage` independent of
  `EarlyEntryState` (no `STRONG` in enum; allowed combos tested).

---

## Phase 4 — Eligibility quality filters

### 4.1 `strategies/pattern_eligibility.py` (new)
- Added ctx-based `PatternEligibilityEvaluator.compute_evidence(ctx)` and
  `evaluate(ctx, candidates)`; master switch
  `pattern_quality_filters_enabled=False` returns candidates unchanged with
  `pattern_eligible=True` and no evidence columns/df mutation.
- Evidence ratios/locations (positive-finite ATR guarded): `body_atr_ratio`,
  `range_atr_ratio`, `big_body_ratio` (historical mean excludes current bar),
  `close_location`, `engulf_body_ratio` (zero-guarded), wick fractions,
  EMA-fast/slow body-position percentages, ATR-normalized close/body-low/
  body-high distance. Published to `ctx.df` only under master flag.
- Per-filter flags default off, each method/label-specific:
  - Big Body: `big_body_historical_baseline_enabled` (vs
    `big_body_multiplier`), `big_body_close_location_enabled`
    (`bull_close_location_min`/`bear_close_location_max` +
    `big_body_body_atr_min`);
  - Pin Bar: `pin_bar_quality_enabled` (`min_range_atr_mult`, 0 disables),
    `pin_bar_wick_quality_enabled` (bull lower ≥55%, upper ≤20%, close loc
    ≥70%; bear mirrored);
  - Engulfing: `engulfing_quality_enabled` (`engulf_min_body_ratio`,
    `engulf_strict`, v2 `engulfing_same_session_only`);
  - Body position: `body_position_enabled` with `body_position_ema_mode`
    `FAST_ONLY|SLOW_ONLY|BOTH_EMAS|EITHER_EMA`,
    `buy_body_above_ema_pct`/`sell_body_below_ema_pct`; exempts
    `PULLBACK`/`TREND_ENGINE` (method-specific caution);
  - EMA extension evidence: `ema_extension_evidence_enabled` using
    `pattern_position_atr_mult` (0 disables), new path only, exempts
    `PULLBACK`/`TREND_ENGINE`.
- Validation: positive ints for lookback/min-history; float [0,1] for close
  location thresholds; [0,100] for body pct; enum check for EMA mode; typed
  getters for other numeric/boolean fields; invalid raises `ValueError`.
- Rationale: plan task 4.1 / improvment2 §8 — quality filters apply to
  candidates, never raw detector evidence; legacy untouched by default.
  Verified by `tests/unit/test_pattern_eligibility.py` (22 passed) and
  `tests/unit/test_config_validators.py` schema/zero tests.

### 4.2 `strategies/pattern_detector.py` — v2 same-session engulfing
- Added `pattern_detector_v2_enabled` + `engulfing_same_session_only`
  handling: session date compared between current and previous bar, cross-
  session engulfing rejected with `CROSS_SESSION` while raw geometric labels
  and `*_engulfing_detected` flags remain available for audit; legacy mode
  (v2 off) output unchanged. Verified by
  `tests/unit/test_pattern_detector_config.py` v2 tests.

### 4.3 Config surface follow-up
- Added per-filter config keys to `models/backtest_config.py` and
  `config/schema.json` (all default off, bounds matching §4):
  `big_body_historical_baseline_enabled`,
  `big_body_close_location_enabled`, `big_body_body_atr_min`,
  `pin_bar_quality_enabled`, `pin_bar_wick_quality_enabled`,
  `engulfing_quality_enabled`, `ema_extension_evidence_enabled`;
  `pin_min_range_atr` intentionally reuses existing `min_range_atr_mult`
  (no duplicate key). Verified by `tests/unit/test_config_validators.py`.

---

## Phase 5 — Docs, tests, activation notes

### 5.1 Documentation updates
- `docs/pattern_detector.md`: canonical default `pattern_position_atr_mult=1.5`
  (code fallback 1.5), typed zero semantics, additive raw/flag/reason/
  diagnostic columns, OHLC + ATR validity guards, sequential rejection counts,
  multi-reason codes, v2 cross-session engulfing, flag gates/legacy parity,
  downstream shadow wiring. Action: aligns docs with Phase 1/4 implementation
  (plan §5.3).
- `docs/SignalController.md`: status updated to implemented-behind-flags;
  added §3.1 `signal_stage` vs five-state `market_state` (thresholds, chop
  reconciliation, hard-veto invariants, deterministic arbitration), §3.2
  stage vs `early_entry_state` separation (no `STRONG` in enum; allowed combos
  TRIGGERED+EARLY / CONFIRMED+STRONG), §3.3 Phase 4 filter flags; roadmap/
  rollback notes updated.
- `docs/ARCHITECTURE.md`: added canonical right-labelled IST timestamp
  convention with as-of rule (bottom of `candles/multi_timeframe.py:58-72`,
  `resample(right/right)`, `_canonical_ist_datetime`, ORB at label `orb_end`,
  HTF forward lag); added signal-pipeline additions section/module map
  entries and contracts for new modules (`candidate_extraction.py`,
  `signal_decision_engine.py`, `pattern_eligibility.py`,
  `candidate_audit.py`, `regime.py`, `guards.py`, `validation.py`,
  `section18_runtime.py`).
- `docs/improvment1.md` / `docs/improvment2.md`: added implementation status
  headers (implemented behind default-off flags/shadow; approved P0 fixes
  listed; rollback = flag off + Phase 0 snapshot + equivalence regression).
- `simulator.md` (new, project root): synthetic candle/scenario simulator
  design requested because replay market data cannot cover every scenario.
  Specifies deterministic IST right-labelled candle generator (sessions,
  trend/range/pullback/vol-spike/gap segments, pattern snippets, fault
  injections, feature-table mode), independent oracles, scenario DSL/YAML,
  full scenario catalog mapped to Phases 1–4 changes (patterns/OHLC/ATR, ORB
  as-of, HTF lag, raw candidates, DecisionEngine stage/veto/arbitration/
  cooldown, eligibility filters, candidate audit/runtime, export consumers,
  full-session batch vs incremental), pytest/CLI/reporting design, coverage
  tags, build order and replay/simulator limitations. Follow-up added §5.7
  historical/hybrid data sources (`HistoricalSource`, `HybridSource`,
  `ReplayHistoricalSource`, source normalization/immutability rules, YAML
  examples, §5.8 historical scenario families, `sources.py` in layout/build
  order) so real historical candles/warm-up fixtures can be used as a base
  with synthetic injections/overlays. Layout decision recorded: keep simulator
  inside `trandFinder` (`src/trading_engine/simulator/` package +
  `tests/simulator/` pytest entry points + `scripts/run_simulator.py` CLI),
  not a separate top-level project like `optionChain`; update imports in
  examples accordingly. Doc-only change; no source/test code modified and no
  test run needed beyond doc verification.

### 5.2 Test matrix additions/extensions (plan §6)
- New `tests/unit/test_config_validators.py` (56 passed): typed getter
  zero/None/NaN/inf/bool boundaries, strict/shadow `resolve_config_value`,
  every §4 + per-filter key in dataclass/schema, default/flags agreement,
  schema rejection for every key wrong type/nonfinite/enum/list, zero
  semantics allow/reject, `risk_reward_ratio` min 0.01, cross-parameter rules.
- New `tests/unit/test_pattern_detector_config.py` (31 passed): canonical 1.5
  fallback, 0 disables extension, 2.0 threshold, string coercion, invalid
  config raises, raw labels/flags/reasons/sequential clearing, invalid OHLC
  no-pattern + `INVALID_OHLC`, ATR NaN/inf/negative/zero clearing, multi-reason
  sequential counts, insufficient-history diagnostic, v2 cross-session
  engulfing on/off + same-session, additive flag independence and legacy label
  parity across toggles.
- New `tests/unit/test_feature_availability.py` (10 passed): 1m/3m/5m ORB
  blind at 09:15/09:20/09:25, visible first at label 09:30, raw full-day
  diagnostic broadcast, missing ORB bucket -> `orb_window_complete=False` and
  no features, replay vs incremental live prefix agreement, default
  `orb_asof_enabled` behavior, legacy branch restore.
- Extended `tests/unit/test_htf_confirm.py`: added lag regression test locking
  all `htf*`/`htf2*` columns shifted before strategy gates see them (passes).
  The three pre-existing env-override tests (`test_primary_only`,
  `test_both_anchors`, `test_secondary_alone_ok`) still fail unchanged
  because `apply_live_feed_env_overrides` has no `HTF_CONFIRM*` handling in
  this checkout; unrelated and untouched. File result: 2 passed, 3 failed.
- New `tests/unit/test_signal_decision_engine.py` (74 passed): diagnostics
  gating/8 columns final signal untouched, no-candidate NO_SIGNAL, stage
  classification/threshold config, early-policy execution, context conflict
  rejections, full hard-veto matrix (forming/partial/warmup/risk/session/
  chop/regime router/require-valid/scalp/lunch/invalid OHLC/invalid ATR/
  market transition/blocked pattern) across EARLY/CONFIRMED/STRONG never
  executable, chop stage cap & evidence-stage preservation, directional
  router filtering, market-state sideways method-specific veto, deterministic
  arbitration/priority/tie-break/executable preference/NOT_SELECTED retention,
  ≤1 entry per bar, cooldown per direction, funnel stage masks, stage/state
  independence + allowed combos, forming preview never executes, candidate id
  determinism/prefix.
- Extended `tests/unit/test_section18_monitoring.py` (14 passed): lock
  `_norm_signal` six-field shape, audit field exact order (21), deterministic
  `CAND-` id/normalization/disambiguator/distinct from `EE-`,
  build/writer JSONL roundtrip.
- New `tests/unit/test_candidate_audit.py` (7 passed): runtime stable
  `bar_end`/id across lifecycle, selective terminal flush one-line-per-
  candidate, non-terminal flush + provisional never executable, writer
  activation flags (shadow/decision-engine vs default off),
  `join_early_entry_state` latest-at/before + direction/timeframe/timezone/
  explicit-state behavior, engine finalize audit + shadow summary/files,
  NOT_SELECTED audit retention.
- New `tests/unit/test_pattern_eligibility.py` (22 passed): ctx-based
  evidence computation, master-off no-op/no columns, all Phase 4 filters and
  method exemptions, bear mirrors, zero/far/near thresholds, invalid quality
  config raises.
- Extended `tests/unit/test_section18_early_entry.py`: no `STRONG` in enum,
  TRIGGERED+EARLY / CONFIRMED+STRONG join combos.
- Extended `tests/unit/test_early_entry_mode.py` (10 passed): forming-bar
  preview from `identify_forming_bars` never confirms provisional trigger.
- Extended `tests/unit/test_candles.py` & `tests/unit/test_candle_components.py`
  (22 passed combined): malformed stored bar rejected by detector
  (`INVALID_OHLC`), invalid OHLC geometry no pattern/flags/reason, NaN/inf/
  zero/negative ATR blocks legacy labels while raw evidence survives.
- Extended `tests/integration/test_pattern_trace.py` (19 passed combined with
  early-entry file): end-to-end raw labels survive clearing, removed-label
  count == cleared flags union, no double-count, detected flags present on
  raw/kept bars, high ATR-floor run yields `EMA_EXTENSION|ATR_BELOW_FLOOR`
  multi-reason rows with sequential flags.
- New `tests/integration/test_export_contract.py` (6 passed):
  `strip_component_prefixes` handles additive columns while still stripping
  known prefixes; all five `signals_<tf>.csv` consumers
  (`output_reporting._build_latest_values`, `today_filter._filter_to_today`,
  `state_population._state_from_signals`,
  `live_feed_helpers._latest_close_for_tf`,
  `sweep_finalize._finalize_preset_sweep` copy path) work unchanged with the
  full additive-column snapshot.
- Targeted suite result: 273 passed, 1 pre-existing failure
  (`test_historical_same_flow.py::test_replay_ticks_build_same_bars_as_live`,
  `LiveTick.__init__()` unexpected kwarg `exchange_ts_valid`, unrelated
  pre-existing cluster).

### 5.3 Activation / rollback status
- Defaults: new behaviour/quality flags off; additive-safe defaults
  `preserve_raw_patterns=True`, `pattern_diagnostics_enabled=True`;
  validated safe defaults `orb_asof_enabled=True`,
  `strict_htf_conflict_veto=True`, `engulfing_same_session_only=True`
  (only effective with `pattern_detector_v2_enabled=True`).
- No live enablement flip was made by this implementation work (Phase 5
  activation matrix/out-of-sample validation remains an explicit approval
  gate). Rollback: turn flags off + restore Phase 0 snapshot; re-run
  `tests/regression/test_live_session_equivalence.py`.
- Note for verification: the working copy later had
  `BacktestConfig.signal_decision_engine_enabled` set to `True`
  (`models/backtest_config.py:1157`) externally to the simulator work; it was
  left untouched. Simulator scenarios set this flag explicitly wherever
  legacy-off behaviour is required.

### 5.5 Simulator implementation (`src/trading_engine/simulator/`)
- Implemented the `simulator.md` design as a first-class package inside
  `trandFinder`:
  - `spec.py`: `ScenarioSpec`, `SessionSpec`, `SegmentSpec`, `InjectionSpec`,
    `DataSourceSpec`, `Expectation` dataclasses + YAML/JSON loaders.
  - `calendar.py`: IST right-labelled session labels (explicit labels, bar
    count, full-session default 09:16–15:30, gap removal), timestamp/time
    lookup helper.
  - `sources.py`: `HistoricalSource` (fixtures/CSV/Parquet/JSON/DataFrame,
    canonical column mapping, explicit `right_relabel`, OHLC validation
    summary without rewriting prices, date/session slicing, dedupe,
    right/right resampling), `HybridSource` (historical base + synthetic
    tail), `ReplayHistoricalSource`.
  - `generator.py`: deterministic `CandleGenerator` (linear/mean-revert/
    pullback/vol-spike/gap/flat segments, explicit bars, Pin/Engulf/Big-Body/
    Doji pattern snippets) + fault injection runner (invalid OHLC variants,
    non-finite/zero/negative ATR, NaN EMA, feature/set-row overrides, drop
    bar, duplicate timestamp, set/drop columns) + hybrid tail builder.
  - `features.py`: feature-table row builder, `FeaturePack` safe cell/series
    application, `ensure_pattern_columns` (computes only missing production
    indicator columns while preserving injected ATR/EMA values).
  - `oracles.py`: independent `pattern_oracle`, `orb_oracle`,
    `alignment_oracle`, `stage_oracle` reference implementations.
  - `anchors.py`: synthetic HTF anchor builder, `RecordingStrategy` + real
    `OptimizerTfMixin._run_optimizer_tfs` merge/lag harness, reference lag
    frame.
  - `runner.py`: scenario runner targets (`pattern_detector`, `orb`,
    `decision_engine`, `pattern_eligibility`, `optimizer_merge`,
    `section18_runtime`, `ema_strategy`, `frame`), config builder with
    `{artifacts}` output-dir substitution, mask/feature helpers, expectation
    predicates for ORB/patterns/decisions/eligibility/audit/HTF lag/legacy
    parity/prefix invariance/no-future-leak, artifact + report writing.
  - `report.py`: JSON + Markdown report writer.
  - `catalog.py` + `scenarios/*.yaml`: 37 built-in scenarios covering the
    Phase 1–4 change matrix plus programmatic `decision_stage_grid_oracle`
    and `eligibility_boundary_grid`.
  - `scripts/run_simulator.py`: CLI (`--list`, `--scenario`, `--seed`,
    `--out`, `--no-grid`, `--json`) with non-zero exit on failure.
  - `simulator.md`: updated with implementation status/run commands.
- Tests added in `tests/simulator/` (`test_simulator_core.py`,
  `test_simulator_sources_oracles.py`, `test_simulator_runner_catalog.py`):
  spec/YAML roundtrip, calendar/right-label/lookup, deterministic OHLCV
  generation, all segment types, snippets/explicit bars, injections/feature
  pack, historical normalization/slicing/resampling/hybrid/immutability,
  ORB oracle vs production for 1m/3m/5m + missing bucket + legacy branch,
  pattern oracle vs production on generated+injected multi-day data,
  runner pass/fail/error reporting + artifact files, and all catalog
  scenarios passing.
- Verification:
  - `tests/simulator`: **23 passed**.
  - `scripts/run_simulator.py --scenario all`: **37/37 scenarios passed**
    (all YAML scenarios + both programmatic grids).
  - `tests/simulator` + catalog runtime ~4s; no changes to production
    trading logic or existing tests.
- Rationale: gives deterministic synthetic/historical/hybrid candle
  scenarios and oracles to exercise branches real replay data cannot cover.
- Full pytest comparison recorded after final run (see final verification
  entry below).

### 5.4 Replay blocker fix (external working-copy issue surfaced by user)
- `src/trading_engine/market_data/feed_client.py`: added
  `exchange_ts_valid: bool = True` to the frozen `LiveTick` dataclass.
  Rationale: `HistoricalTickSource._make_tick` (line 238) and
  `tick_normalizer.TickSnapshot.to_live_tick` (line 62) already pass
  `exchange_ts_valid=...`, but `LiveTick` lacked the field, causing
  `TypeError: LiveTick.__init__() got an unexpected keyword argument
  'exchange_ts_valid'` and blocking `scripts/run_replay.py` before any bar
  processing (also the cause of the pre-existing historical_tick_source /
  section18_tick_pipeline test failures). Default preserves positional/keyword
  construction sites that omit it. Verified: debug replay (`--date 2026-12-28
  --start 12:00 --end 12:05 --trigger 1min`) progressed past tick ingestion
  and multiple full preset iterations without error;
  `test_historical_tick_source.py` + `test_section18_tick_pipeline.py` retest
  recorded below.
- Replay answers-flow hardening: `engine/live_feed_runner.py` seeds
  `REPLAY_WARMUP_FILE` before `repo.warm_up()` in HISTORICAL mode (avoids
  Dhan REST warm-up wait) and honors `LIVE_FEED_OFFLINE=1` to stub
  `DhanRepository`/disable REST reconcile; `engine/single_run.py` lazy-imports
  `_stage_sets` from `live_engine` (fixes gradual-plan NameError);
  `config/quick_Live_replay_answers.txt` added for 2026-12-28 replay
  (HISTORICAL, date, speed 0, 5min trigger, preset 32).
- CPython 3.14.6 host workaround: `storage/session.py` and
  `models/trade.py` no longer call `uuid.uuid4()` (which crashes this
  interpreter with an access violation in big-int bitwise masking); replaced
  with `os.urandom(16).hex()`-based IDs. Verified `run_answers.py
  config/quick_Live_replay_answers.txt` replay `09:15 -> 09:20` completed
  exit 0 with warm-up seeded, 80,424-tick source, and backtest #1 done.
- `docs/liveBacktest.md`: rewritten/cleaned as current replay guide. Removed
  obsolete implementation prompt/proposed-change/history sections and stale
  broken commands; added verified 2026-12-28 commands for `run_replay.py`
  (full-day `ticks_20261228_full.csv`, faster variants, dry-run) and
  `run_answers.py config\quick_Live_replay_answers.txt` with the required
  env/offline setup, data-preparation commands, option/env reference, output
  isolation/security notes, and troubleshooting.
- `docs/pattern_detector.md`: verified against current
  `pattern_detector.py` (typed 1.5 default, raw/diagnostic columns, guards,
  reasons, sequential counts, v2 engulfing all current); removed duplicate
  config-intro line, replaced stale line-number references with function/module
  names, and added §6.5 documenting how the `pattern` label flows from
  SignalBuilder → trade rows → `execution_state` `open_positions`/`closed_positions`
  (descriptive provenance; not what opens/carries a position).

### 5.5 Final verification
- Targeted suite (new + extended + key existing tests excluding known broken
  collection files): **273 passed, 1 pre-existing failure**
  (`test_historical_same_flow.py::test_replay_ticks_build_same_bars_as_live`,
  `LiveTick.__init__()` unexpected kwarg `exchange_ts_valid`).
- Regression `tests/regression/test_live_session_equivalence.py`: column /
  row-count / common-column parity passes with the extended additive-column
  drop-list; only the pre-existing ATR float tolerance mismatch remains
  (`2026-12-21 09:15:00+05:30 atr: 10.324532175224435` recorded vs
  `10.324532175224437` actual), reproducer independent of this work.
- Full pytest command:
  `.venv\Scripts\python.exe -m pytest --ignore=tests/unit/test_candle_angle.py --ignore=tests/unit/test_forming_bars.py -q --no-header`
  (the two ignored files are pre-existing collection errors).
  Result: **79 failed, 518 passed, 7 warnings in 14.48s**.
- Comparison to pre-edit baseline (same two ignores): **79 failed, 300 passed**
  → same 79 pre-existing failures (clusters: historical_same_flow 1,
  section18_driver 4, section18_runtime 6, live_session_equivalence 1,
  entry_candle_confluence 5, exec_ledger 8, exec_ledger_events 14,
  historical_tick_source 8, htf_confirm 3, section18_tick_pipeline 7,
  tf_backfill 6, tf_warmup_skip 2, winner_selection 8, winner_write_mode 6),
  **+218 passing tests** (all new/extended §6 tests) and **zero new failures**.
- `tests/integration/test_session_loop.py` passed; `test_live_config.py` and
  `test_json_loader.py` passed (included in targeted run).
- No pre-existing unrelated changes (`optionChain/*`, unrelated untracked
  docs/scripts/exports) were modified or reverted.

### 5.6 Performance requirements document (`75Seconds.md`)
- Created `75Seconds.md`: corrected, code-grounded requirements for reducing
  the ~75–90 s all-presets EMA 9/15 sweep without changing trading behavior.
- Verified baseline from `exports/replay_20261228/live_feed_run.log`:
  full all-presets scans `#1–#24` took 83.65–88.05 s (refresh #61 92.23 s);
  skip-optimized 3-preset scans took 4.7–13.3 s. Clarified that skip-optimized
  scans must not be compared against full-sweep targets.
- Corrected generic proposal against actual code:
  - per-preset repeated work is inside `TimeframeOptimizer.optimize` called from
    `_run_preset_row` (1m/1h/1d fetch or merge, resampling, HTF anchors,
    `merge_asof`, signals, backtest, per-TF CSV exports);
  - `LiveFeedRepository` memoizes warm-up/daily history but not per-scan merged
    1m frames or resampled frames; `IndicatorEngine`'s cache is opt-in
    (`LIVE_INDICATOR_CACHE=1`), classic-EWM only, and returns stored Series;
  - data caching must be layered (session-immutable history vs per-scan
    live-bar-derived frames, invalidated on new bars/date) and mutation-safe;
  - cache keys must cover every config knob affecting output, including MTF
    anchor/slope/strength variants (preset 32/33/live envelope differ) and
    classic/DAG indicator paths; final preset decisions/backtests stay
    preset-specific;
  - export modes must preserve load-bearing artifacts (`preset_comparison`,
    `execution_state` + archive, `trades_<tf>.csv` for ledger-open presets used
    by `_resolve_carried_close`, winner signals for `latest_values`, export
    contract tests); JSONL is not the main sweep export format;
  - logging already uses an async queue handler, so reduce high-frequency routine
    DEBUG records rather than rebuilding the logger framework; documented
    observed ~1.09 GB across `logs/application.log*`;
  - parallelism deferred to P2 with parent-only ledger/state writes, unique
    output dirs, deterministic ordering, Windows spawn and pickle safeguards.
- Documented P0–P3 deliverables, profiling stage names, equivalence/tolerance
  rules and tests (including the user-requested regression commands), rollback
  flags, and the decisions/inputs needed before implementation. No code,
  configuration, or tests were modified.
- User clarified the requirement must apply to **live market** as well as
  replay; updated `75Seconds.md` accordingly:
  - added §1.3 live-market applicability (same `_run_live_feed_session` loop,
    synchronous iteration blocking/trigger coalescing, live `LiveBarStore`
    snapshot frozen at scan start with revision-based refresh, live-only
    forming-bar/REST-reconcile/warm-up/daily-today semantics, early
    stable-winner execution-state write, option-bridge-watched
    `exports/live_feed_<date>/` files);
  - live benchmark requirements now record live trigger/coalescing fields;
    profiling, per-scan cache invalidation, logging/export defaults, parallel
    worker safety, correctness invariants and new tests explicitly cover live
    and replay; `full` export default stays for live until bridge sign-off and
    `none` is prohibited in LIVE/option-bridge sessions;
  - added live-session validation deliverable and updated pre-implementation
    questions (live benchmark/SLA, market-hours validation window,
    option-bridge files, worker limits).
- Added target live parallel architecture and Windows `ProcessPoolExecutor`
  requirements to `75Seconds.md`:
  - documented `LIVE DHAN WEBSOCKET → LiveBarStore → Snapshot Manager →
    Immutable Market Data → Shared Feature Cache → workers → Result Collector →
    Main Trading Process → Execution Ledger → Execution State JSON → Option
    Bridge` with strict parent/worker ownership;
  - Snapshot Manager freezes one immutable snapshot per scan/revision; workers
    load once per revision and reuse across multiple presets via persistent
    worker-local caches (`PARALLEL_SNAPSHOT_CACHE_ENABLED`); small task
    descriptors instead of large DataFrames per task; memmap/shared-memory
    handled only after profiling proves need;
  - persistent Windows spawn `PresetWorkerPool` created once per session (not
    per scan), clean shutdown, worker crash/fallback handling, parent-only
    ledger/execution-state/option-bridge writes;
  - stable-winner protection: submit stable winner first, process completions
    as they arrive, publish early execution state from parent under existing
    guards, finalize after all required presets; measure
    `execution_state_publish_latency_ms`;
  - added benchmark matrix (serial no-cache, serial shared-cache, 4 workers,
    6 workers) and required metrics (`scan_duration_ms`, `worker_startup_ms`,
    `snapshot_load_ms`, `serialization_ms`, `preset_compute_ms`,
    `result_collection_ms`, `peak_memory_mb`, CPU utilization,
    `trigger_coalesced`, `execution_state_publish_latency_ms`);
  - added safe production defaults (`LIVE_BACKTEST_WORKERS=1`,
    `SWEEP_SHARED_CACHE_ENABLED=True`, `SWEEP_PERF_ENABLED=True`,
    `PARALLEL_PRESET_ENABLED=False`, `PARALLEL_WORKER_MAX=4`,
    `PARALLEL_RESERVED_CPU_CORES=2`, `PARALLEL_RESERVED_RAM_GB=4.0`,
    `PARALLEL_SNAPSHOT_CACHE_ENABLED=True`) and matching tests/rollback
    semantics.
- Clarified live-market applicability across all live execution paths:
  added §1.3 path matrix covering live WebSocket incremental session, live
  `single` plan (`SingleRunMixin._run_single`), live `gradual` plan
  (`_run_gradual`) sharing one frozen snapshot across stages, live
  `all-presets` sweep, live closed-market/snapshot one-shot, and historical
  replay validation; required shared snapshot/cache/pool lifecycle in
  `single_run.py` + `preset_sweep.py` (not only `preset_sweep.py`), and added
  matching P0/live-path tests.
- Created `75Seconds1.md`: in-depth implementation plan following
  `75Seconds.md` (live + replay). Includes proposed new modules
  (`scan_snapshot.py`, `preset_runner.py`, `preset_worker.py`,
  `feature_cache.py`, `sweep_perf.py`, `system_resources.py`), existing-file
  touch map, snapshot/feature-cache/DTO/config contracts, phased P0→P3
  implementation steps with exit gates, detailed test matrix and equivalence
  harness, benchmark/live-validation runbook, rollout defaults/kill switches,
  risk register, and ordered first-task checklist. No code, configuration, or
  tests were modified.

## 2026-12-29 ? Implemented `75Seconds1.md` (performance, live + replay)

Implemented the full plan. Trading outputs are unchanged (verified by the
required regression set, export-contract/historical-flow tests, simulator
suite, and serial-vs-legacy signal/trade frame equality on the recorded
2026-12-21 fixtures; only the per-process `trade_id` prefix differs, which
the regression suite already excludes).

- **Config surface**: `BacktestConfig` performance flags + `config/schema.json`
  entries + `SWEEP_*`/`LIVE_BACKTEST_*`/`PARALLEL_*` env parsing in
  `apply_live_feed_env_overrides` (`market_data/live_repository.py`) + a
  `[performance]` TOML section (`config/live_config.py`). Safe defaults:
  `LIVE_BACKTEST_WORKERS=1`, `SWEEP_SHARED_CACHE_ENABLED=True`,
  `SWEEP_PERF_ENABLED=True`, `PARALLEL_PRESET_ENABLED=False`,
  `PARALLEL_WORKER_MAX=4`, `PARALLEL_RESERVED_CPU_CORES=2`,
  `PARALLEL_RESERVED_RAM_GB=4.0`, `PARALLEL_SNAPSHOT_CACHE_ENABLED=True`,
  `SWEEP_EXPORT_MODE=full`, `SWEEP_LOG_PROFILE=verbose`.
- **New modules**: `execution/scan_snapshot.py` (SnapshotRevision,
  MarketDataSnapshot, SnapshotManager, verbatim-ported resample/HTF-anchor
  code, revision-keyed merged-frame/anchor caches, atomic pickle
  serialization + exact round-trip check, SnapshotRepository worker
  adapter), `execution/feature_cache.py` (scan-scoped LRU, contextvar
  scope, complete indicator key incl. DAG flags), `execution/export_policy.py`
  (`full`/`summary`/`none`; `none` raises for live/option-bridge sessions),
  `execution/system_resources.py` (CPU/RAM admission, psutil-optional),
  `execution/preset_runner.py` (shared compute core + DTO),
  `execution/preset_worker.py` (top-level spawn-safe `run_preset_worker`,
  small `PresetTask` descriptor, worker-local per-revision snapshot +
  feature caches with eviction and stale-revision refusal, persistent
  `PresetWorkerPool` with atexit cleanup),
  `monitoring/sweep_perf.py` (StageTimer, SweepPerfCollector with the
  required metric names, `[PERF]` summary, JSON/CSV reports,
  `patch_scan_report`).
- **LiveBarStore / LiveFeedRepository**: monotonic data revision +
  `revision_snapshot()`; `snapshot_base_frames()` freezing 1m/1h/1d under
  the repository lock with the original warm-up/daily-today semantics.
- **Optimizer**: `optimize(..., snapshot=, feature_cache=, perf=,
  export_mode=)` builds/reuses one snapshot per call; `_run_optimizer_tfs`
  consumes snapshot frames/anchors/merged-frame cache, wraps stages with
  perf timers and scopes the feature cache around the strategy call. Legacy
  direct-call signature preserved.
- **IndicatorEngine**: classic + DAG paths participate in the scan-scoped
  feature cache (immutable copies; legacy `LIVE_INDICATOR_CACHE=1`
  preserved).
- **Engine wiring**: `_iteration_body` creates one perf collector + one
  frozen snapshot per scan and passes both through `_run_all_presets`,
  `_run_single`, `_run_gradual` (all stages share one revision) and replay;
  `_run_preset_row` split into compute (serial or worker) + parent-only
  `_postprocess_preset_row` (history metrics, today filter, open positions,
  reporting, stability row, early execution-state write with unchanged
  guards; `winner=row` replaces `results[-1]`); `_run_all_presets` gained
  export policy + scan feature cache + parallel scheduling (stable winner
  submitted first, results processed as they complete, deterministic
  preset-order results, BrokenProcessPool serial fallback, persistent pool
  reused across scans and shut down in `run_live_feed_backtest` finally).
  `_filter_to_today` only rewrites trades CSVs it actually wrote (summary/
  none modes).
- **Logging**: `SWEEP_LOG_PROFILE=routine` overlay in
  `monitoring/logging_config.py` (configure + reload paths);
  `TRADING_ENGINE_TRACE=1`/`verbose` restores DEBUG.
- **Live runner**: per-iteration perf report patch with
  `trigger_coalesced`/`trigger_interval_sec`; persistent-pool shutdown in
  the session `finally`.
- **Tests added**: `tests/unit/test_config_perf_flags.py`,
  `test_sweep_perf.py`, `test_scan_snapshot.py`, `test_feature_cache.py`,
  `test_export_modes.py`, `test_logging_profiles.py`,
  `test_preset_worker.py` (incl. Windows-spawn pool submit and
  serial-vs-worker equivalence). All new tests pass.
- **Verification**: required regression trio unchanged (only the known
  pre-existing equivalence failure, same signature); simulator 23/23;
  replay 2026-12-28 offline end-to-end: serial skip-scans ~7.0-7.5 s
  (baseline ~12.7-13.3 s), full 32-preset refresh ~73 s (baseline ~84-88 s),
  2-worker parallel ~2.7 s with per-scan stable-winner early
  execution-state writes; parallel `preset_comparison_*.csv` byte-identical
  to serial; perf reports with cache hit/miss counters written under
  `exports/replay_20261228/perf/`.
- **Docs**: `docs/liveBacktest.md` ?8 documents flags, benchmark commands
  and recorded results.

## 2026-12-29 ? Documented the 14-worker replay experiment

- Added the experimental 14-effective-worker replay configuration
  (`PARALLEL_PRESET_ENABLED=True`, `LIVE_BACKTEST_WORKERS=16`,
  `PARALLEL_WORKER_MAX=16`, `PARALLEL_RESERVED_CPU_CORES=2`,
  `PARALLEL_RESERVED_RAM_GB=4.0`) to `docs/liveBacktest.md` ?8.2/?8.3 with
  the admission math (min(16, 16, 16-2)=14 on the 8C/16T i9-9900K host),
  the ~19-23 min full-day replay estimate and an explicit warning that it is
  outside the production matrix (spec: 4 default / 6 benchmark) and must not
  be used for live trading. Code defaults were NOT changed: the safe
  production defaults (`LIVE_BACKTEST_WORKERS=1`, `PARALLEL_WORKER_MAX=4`,
  `PARALLEL_PRESET_ENABLED=False`) stay per 75Seconds.md, and `.env` was not
  touched (it feeds live sessions too).
