# ANGLE CALCULATION SAFETY REQUIREMENTS — Verification Report

Verified: 2026-12-27
Scope: `trandFinder` (src/trading_engine) and `ema_backtesting_framework` (src)
Legend: ✅ Implemented | 🟡 Partially implemented | ❌ Not implemented

---

## Overall verdict

**The new indicator `candle_angle_atr_deg = degrees(atan((close - open) / ATR))` is NOT implemented anywhere.**
(grep across both projects for `candle_angle`, `body_atr`, `body_ratio`, `doji`, `zero.body`: 0 matches.)

The prompt describes new work. Most of the *safety infrastructure* it demands
already exists for the current indicators (EMA slopes, ATR, patterns), but it
would need to be wired up / validated for the new candle angle. Nothing in the
spec has been implemented yet.

---

## Preamble items

| Item | Status | Evidence |
|---|---|---|
| Preserve existing raw EMA slope calculations | ✅ | Unchanged, identical formula in all engines: `np.degrees(np.arctan(ema.diff()))` — `trandFinder/src/trading_engine/indicators/dag.py:111-116`, `strategies/indicator_engine.py:111-112`, `strategies/incremental_indicators.py:143-145` (incremental: `math.atan(ema - prev_ema)`), `ema_backtesting_framework/src/strategies/ema_strategy.py:196-197` |
| New `candle_angle_atr_deg` formula | ❌ | No code exists anywhere in either project |

---

## The 14 requirements

### 1. Validate finite OHLC values
**🟡 Partially.** Live tick path validates finiteness (`market_data/tick_normalizer.py:89-96`
`_finite_float` rejects non-finite LTP/volume). Batch path has price-spike
detection + flat-bar correction (`market_data/dhan_rest.py:230-260`,
`data_price_spike_pct=5.0`) and `utils/guards.py:58-99 sanitize_series`
(Inf → NaN + patch). But there is **no dedicated per-candle OHLC
finiteness validator** for a new indicator; `validate_no_nan` only covers
`ema_*`/`atr` columns (guards.py:108).

### 2. Validate finite positive ATR
**🟡 Partially.** `guards.py:169-182 validate_signals_dataframe` *warns* on
negative/zero ATR (>5% zeros). ATR-mode code neutralizes zero ATR with
`df["atr"].replace(0, np.nan)` (`strategies/trend_filters.py:37`). No
hard fail gate for a bad ATR input to an indicator computation.

### 3. Reject invalid or missing indicator values
**✅ Implemented** (for existing indicators). `guards.py:102-127
validate_no_nan` raises `ValueError` when a `ema_*`/`atr` column exceeds
`nan_guard_max_nan_pct` (5%) NaN. `sanitize_series` converts Inf→NaN and
patches. Float32 dtype guards tested in
`ema_backtesting_framework/tests/test_dtype_guard.py`.

### 4. Reject zero-body candles for entry eligibility
**❌ Not implemented.** `strategies/pattern_detector.py:32-50` computes
`body = |close - open|` but has **no minimum-body / doji rejection**:
- a zero-body dragonfly doji *can* qualify as a Pin Bar (`lower >= body*2`
  is trivially true when body=0);
- near-zero bodies pass Big Body via `body >= avg * big_body_multiplier`
  when the 10-bar average is itself ~0;
- no `min_body` / `min_body_atr` config knob exists.

### 5. Support configurable minimum ATR quality checks
**🟡 Partially.** Related knobs exist: `min_atr_filter` (pattern ATR floor,
`pattern_detector.py:24-28`, config default 0.0), `mtf_slope_atr_min` (0.10,
ATR-slope-mode floor), `atr_period_override` / `atr_use_time_window` /
`atr_time_window_minutes` (`indicators/dag.py:73-92 _resolve_atr_period`).
No configurable ATR-quality check tied to a candle-angle indicator (n/a yet).

### 6. Do not silently replace invalid angles with zero
**🟡 Partially.** Core indicator columns: ✅ no zero-fill — `sanitize_series`
patches NaN via ffill/bfill (not zero) and prints what it did
(guards.py:58-99). BUT silent-zero fallbacks exist in *scoring/reporting*
paths: `strategies/incremental_indicators.py:311`
`slope_norm = (self.slope_fast_deg or 0.0) / 45.0` (None → 0), and
`ema_backtesting_framework/src/application.py:2701` defaults missing slope
rows to 0.0. The new indicator must avoid this pattern.

### 7. Preserve normalized body/ATR ratio
**❌ Not implemented.** No `body/ATR` ratio column exists anywhere; the ratio
only exists implicitly inside the required formula itself.

### 8. Detect extreme volatility outliers
**🟡 Partially.** Price-spike detector with flat-bar replacement
(`dhan_rest.py:230-260`); slope sanity warnings for |angle| > 90°
(`guards.py:156-167`); ATR negative/zero warnings. No general
volatility-outlier detector (e.g. ATR z-score / percentile gate).

### 9. Use the same ATR definition in replay and live
**✅ Implemented** for the existing ATR. Batch: `dag.py:119-125 _compute_atr`
(TR = max of 3 components via `np.maximum`, Wilder `ewm(alpha=1/period,
adjust=False)`). Incremental/live mirrors it explicitly —
`strategies/incremental_indicators.py:147-149` comment: "Batch
IndicatorEngine builds TR via np.maximum so the first TR is NaN …
ewm skips the leading NaN". Equivalence covered by
`trandFinder/tests/regression/test_live_session_equivalence.py`.
A candle angle reading `df["atr"]` inherits this automatically.

### 10. Keep provisional and confirmed calculations separate
**✅ Implemented.** `strategies/incremental_indicators.py:403-418` —
provisional snapshots are evaluated on a deep copy, confirmed state is
never mutated; `strategies/early_entry.py:12, 283-290, 339` — a provisional
trigger is never CONFIRMED until a completed candle; `candles/builder.py:141`
forming-bar handling (Section 18).

### 11. Do not compare raw EMA degrees directly with ATR-normalized candle degrees
**✅ Satisfied today** (vacuously — no candle-degree column exists, so no
mixed comparison exists). Existing code is disciplined: angle mode compares
degrees-to-degrees, atr mode compares ATR-fractions-to-ATR-fractions
(`trend_filters.py:34-48`). Caveat for implementation: the early-score
normalizes degrees to a unitless score separately (`/45`, clipped) — the
new indicator must not cross-compare degrees vs ATR fractions.

### 12. Validate exact threshold boundaries
**🟡 Partially.** All filter comparisons are inclusive `>=`/`<=`
(`trend_filters.py:64-65`, `entry_assembler.py:66-67 crossover_min_slope`).
Boundary tests exist for flags (`ema_backtesting_framework/tests/
test_live_feed_runner_flags.py` — 12.5°, 45°, 60°) and slope-gate edges
(`test_pattern_filters.py` fading gate, `test_indicator_dag.py` slope < 90°).
No boundary tests for a candle-angle threshold (n/a yet).

### 13. Log effective ATR period and timeframe
**✅ Implemented (DEBUG level).** `strategies/warmup_planner.py:43-72` logs
override / fixed / computed `atr_period` with `window=%dm / tf=%s=%dm`;
`strategies/indicator_engine.py:37` logs `tf=%s … atr=%d`;
`strategies/trend_filters.py:171-192` debug config summary includes tf+atr.
Note: only at DEBUG, and nothing logs it for a candle-angle indicator (n/a).

### 14. Add regression tests for all edge cases
**🟡 Partially.** Rich edge-case coverage exists for current indicators:
dtype guards, DAG ordering + slope < 90°, pattern filters, regime entries,
live-session equivalence, tick pipeline, early-entry provisional.
**None exist for the new candle angle** (it doesn't exist).

---

## Footer items

| Item | Status | Evidence |
|---|---|---|
| Use the existing engine ATR by default | ✅ (trivial) | `df["atr"]` is computed in every pipeline (DAG / indicator engine / incremental); the formula as written consumes it directly |
| Do not modify existing slope-dependent strategies or exit calculations | ✅ (currently true) | No candle-angle code touches `trend_filters`, `entry_assembler`, `exit_planner` (slope adjustments at `exit_planner.py:304-324` intact) |
| Do not enable live orders automatically | ✅ Implemented | trandFinder: `models/backtest_config.py:183-190` — `execution_mode="paper"`, `paper_trading=True`, `live_order_execution_enabled=False` are required defaults, env override only; optionChain bridge: `dry_run=True` default (`config.py:85`), CLI default `--dry-run` |

---

## Bottom line

- The candle-angle indicator: **not implemented** (whole prompt = future work).
- Already in place for reuse: raw EMA slopes (9+15 span, arctan-diff), unified
  batch/live ATR, provisional/confirmed separation, NaN/Inf guards, spike
  correction, paper-by-default execution, ATR-period/timeframe debug logging.
- Must be built new: the `candle_angle_atr_deg` column, zero-body rejection
  (req 4), body/ATR ratio preservation (req 7), finite-positive-ATR hard
  validation for it (req 2), no silent-zero fallbacks (req 6), and its own
  edge-case regression tests (req 14, incl. exact threshold boundaries req 12).

---

## Implementation status (2026-12-27 — IMPLEMENTED)

| # | Requirement | Status after implementation |
|---|---|---|
| — | `candle_angle_atr_deg = degrees(atan((close-open)/ATR))` | ✅ `indicators/dag.py` + classic path (`indicator_engine.py`) + live incremental (`incremental_indicators.py`) |
| 1 | Validate finite OHLC | ✅ hard `ValueError` gate (`validate_candle_angle_inputs`) |
| 2 | Validate finite positive ATR | ✅ hard gate with configurable `candle_angle_max_bad_atr_pct` (5%); rows under limit → NaN angle |
| 3 | Reject invalid/missing indicator values | ✅ invalid bars → NaN; existing `validate_no_nan`/`sanitize_series` untouched |
| 4 | Reject zero-body candles | ✅ doji → NaN angle (never 0°); `candle_angle_min_body_atr` raises the bar |
| 5 | Configurable min ATR quality checks | ✅ `candle_angle_min_atr`, `candle_angle_min_body_atr`, `candle_angle_atr_outlier_mult`, `candle_angle_max_bad_atr_pct` (+ env overrides) |
| 6 | No silent zero for invalid angles | ✅ NaN (batch) / None (incremental); candle columns excluded from `sanitize_series` |
| 7 | Preserve body/ATR ratio | ✅ raw `candle_body_atr_ratio` column, never gated |
| 8 | Detect extreme volatility outliers | ✅ `candle_angle_outlier` flag (ATR > mult × rolling-mean ATR) + NaN angle + logged counts |
| 9 | Same ATR definition replay/live | ✅ all three paths use the same engine ATR formula; classic path reads raw ATR to match DAG/incremental |
| 10 | Provisional/confirmed separate | ✅ (existing; candle fields ride the same copy-based preview) |
| 11 | No degree↔ATR cross-compare | ✅ no mixed comparisons introduced |
| 12 | Exact threshold boundaries | ✅ inclusive `>=`/`<=` + boundary tests (angle == min_deg counts, ratio == min_body excluded) |
| 13 | Log effective ATR period/timeframe | ✅ pre-existing (warmup_planner/indicator_engine DEBUG) |
| 14 | Regression tests for edge cases | ✅ 18 tests in `tests/unit/test_candle_angle.py` (404 suite green, ruff clean) |
| — | Lock EMA crosses + angle forms into the logger | ✅ `log_candle_events` (batch) + per-bar logging (incremental): `[ema-cross] UP/DOWN @ ts` and `[candle-angle] BULL/BEAR form @ ts angle=X deg body_atr=Y`, gated by `log_ema_crossovers` / `log_candle_angle_events` |
| — | Do not modify slope strategies/exits | ✅ `trend_filters`, `entry_assembler`, `exit_planner`, `pattern_detector` untouched |
| — | No auto live orders | ✅ unchanged (`execution_mode="paper"`, bridge `dry_run=True`) |
