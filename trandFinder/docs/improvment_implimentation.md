# improvment_implimentation.md — Detailed Implementation Plan

**Inputs:** `docs/improvment.md` (original plan) → `docs/improvment1.md` (corrected plan) → `docs/improvment2.md` (review of the corrections) → this document (implementation).
**Status:** Implementation plan. Every file/line reference below was verified against the checked-out repository.

---

## 0. Review verdict on improvment2.md

improvment2.md's seven corrections are adopted, with these fixes and clarifications found during independent verification:

| improvment2.md claim | Verification result |
|---|---|
| §1: EARLY must not bypass hard chop veto | ✓ Correct. Chop veto default is ON (`src/trading_engine/strategies/entry_assembler.py:245`, `chop_veto_enabled=True` in `models/backtest_config.py:480`). Adopted as-is. |
| §2: keep `signal_stage` independent of `EarlyEntryState` | ✓ Correct. The lifecycle is an event-driven machine (`early_entry.py:118`, `EarlyEntryStateMachine`) instantiated in `engine/section18_runtime.py:128-141`, keyed by signal_id — **it is not a dataframe column today**. The snippet `df['early_entry_state']` is aspirational; this plan defines how to serialize it (task 3.6). |
| §3: expose raw candidates before EntryAssembler restrictions | ⚠ Direction correct, two gaps: (a) the sketch `apply(self, df, config)` does not match the real API — `EntryAssembler.apply(ctx)` is a static method on `SweepContext` (`entry_assembler.py:31-34`); (b) bigger gap: candidates are built from `ctx.up/ctx.down` (`entry_assembler.py:38-39`), which are **final TrendFilters masks** — HTF alignment, price position and slope gates have already deleted candidates before the assembler runs. Raw extraction must happen before `TrendFilters.apply` (task 2.1). |
| §4: per-method candidates + deterministic arbitration | ✓ Correct and feasible — per-method masks already exist on `ctx.entry_methods` (`entry_assembler.py:400-405`) plus `ctx.trend_kind`. |
| §5: ORB availability via real timestamps | ✓ Correct and confirmed. Bars are **right-labelled** (`candles/multi_timeframe.py:58-72`: "Right-closed/right-labelled bucket exactly like pandas resample"). `datetime` is the bucket END. The leak is real (`indicators/regime.py:221-234`). Concrete rule derived in task 1.5. |
| §6: typed validators | ⚠ Mostly correct, one table error: `slope_acceleration_lookback` is **nonnegative int with 0 = disable** (`trend_filters.py:99-100`, `if slope_accel_bars > 0:`), not "positive integer". Also `risk_reward_ratio` is schema `min: 0.0` (`config/schema.json`) — enforcing strictly positive requires a schema change. |
| §7: candidate-level shadow diagnostics | ✓ Correct direction. Verified `ShadowModeComparator.compare()` normalizes signals to only 6 fields (`monitoring/shadow.py:43-52`); candidate-level fields need an additive audit channel (task 2.3). |
| §8/§9/§10: backlog re-prioritization, phases, test mapping | ✓ Adopted, with the test-file additions in this plan's §7. |

Additional verified facts that shape this plan:

1. **Authoritative config defaults live in `models/backtest_config.py`** (frozen dataclass): `pattern_position_atr_mult=1.5` (line 582), `big_body_multiplier=1.5` (line 58), `chop_veto_enabled=True` (line 480), `regime_exec_adx_chop_max=20.0` (line 485), `regime_adx_chop_max=18.0`, `data_ohlc_consistency_check=True` (line 1048). The detector's `getattr(..., 2.0)` fallback only fires when the attribute is missing. Canonical default for `pattern_position_atr_mult` is therefore **1.5**; the 2.0 fallback and the 1.5-vs-2.0 disagreement must be resolved to 1.5 (task 1.2).
2. **`signals_<tf>.csv`** is written at `execution/optimizer_tf.py:283-290` (with `strip_component_prefixes`) and read by `engine/output_reporting.py`, `engine/today_filter.py`, `engine/state_population.py`, `engine/live_feed_helpers.py`, `engine/sweep_finalize.py`. New columns must be additive and stripped-safe (task 3.7).
3. **Early-entry candidate IDs** use the `"EE-"` prefix (`early_entry.py:109-115`). New decision-engine candidate IDs must use a distinct prefix (`"CAND-"`) to avoid collisions.
4. **The Funnel already snapshots per-stage survivor counts** (`funnel.py`, `ctx.funnel.snap(stage, long, short)`); the new stages should snap into it rather than build a parallel tracker.

---

## 1. Ground rules and conventions (binding for all tasks)

- **Bar timestamps are right-labelled IST** (`multi_timeframe.py:58-72`). A bar labeled `09:30` covers `[09:27, 09:30)`. "Available at decision time T" means the feature only uses bars whose labels are `<= T`.
- **Zero semantics are per-field.** A field's "0 means disabled" status is documented in §4; validators enforce exactly that.
- **Legacy parity is a hard gate.** With all new flags off, `signals_<tf>.csv` must be byte-identical (except explicitly approved bug fixes) — enforced by `tests/regression/test_live_session_equivalence.py` and a snapshot diff (Phase 0).
- **Ctx-based API.** New strategy components follow the existing `apply(ctx)` static-method pattern on `SweepContext`; no `(df, config)` signatures.
- **Every new config key** gets a `models/backtest_config.py` dataclass field + a `config/schema.json` entry (+ cross-parameter rule where applicable) in the same commit as its first use.
- **No new behavior without a flag.** P1/P2 pattern-quality changes ship behind individual flags, default off.

---

## 2. Target architecture (verified against real modules)

```text
EMAStrategy.generate_signals (ema.py)
  ├─ IndicatorEngine.compute                     (indicator_engine.py)
  ├─ PatternDetector.detect                       (pattern_detector.py)
  │     └─ NEW: raw labels/flags + reasons + fixed counts + OHLC/ATR guards
  ├─ NEW: RawCandidateExtractor.extract           (candidate_extraction.py)
  │     └─ per-method raw masks BEFORE TrendFilters' restrictive chain
  ├─ TrendFilters.apply                            (trend_filters.py) — unchanged legacy masks
  ├─ EntryAssembler.apply                          (entry_assembler.py)
  │     └─ NEW: regime/restriction section factored out, records veto reasons
  ├─ EntryGates.apply                              (entry_gates.py) — unchanged
  ├─ NEW: SignalDecisionEngine.evaluate            (signal_decision_engine.py)
  │     └─ per-candidate stage, eligibility, arbitration, diagnostic columns
  ├─ SignalBuilder.apply                           (signal_builder.py) — legacy path unchanged
  ├─ SignalSuppressor.suppress                     (signal_suppressor.py) — unchanged
  └─ Export: signals_<tf>.csv (+ additive columns)
Section 18 runtime (section18_runtime.py) — EarlyEntryStateMachine + ShadowModeComparator reused
```

---

## 3. Phase-by-phase tasks

### Phase 0 — Baseline, conventions, schema reconciliation (no behavior change)

- **0.1 Snapshot.** Commit current code + config; export `signals_<tf>.csv` for ≥3 representative NIFTY sessions × all timeframes (live and replay). Store under `exports/phase0_baseline_<date>/`.
- **0.2 Timestamp convention audit.** Document in `docs/ARCHITECTURE.md` that bars are right-labelled IST (cite `multi_timeframe.py:58-72`); verify `resample(right/right)` (`ARCHITECTURE.md:55`) and `_canonical_ist_datetime` (`optimizer_tf.py:211`) agree. Record the convention in this plan's §1 so ORB/HTF as-of logic has one source of truth.
- **0.3 Default reconciliation.** Decide `pattern_position_atr_mult` canonical default = **1.5** (matches `backtest_config.py:582` and `docs/pattern_detector.md:342`); plan the detector fallback fix as task 1.2. Log a warning wherever `getattr` fallback and dataclass default disagree (currently only this field).
- **0.4 Test baseline.** Run full `pytest`. Record counts and any pre-existing failures; the refactor must not add new failures.
- **0.5 Registry check.** Enumerate every `or default` config read (see task 1.3 list) and each field's zero semantics into §4 of this plan before touching code.

### Phase 1 — Correctness fixes behind flags (config, detector, ORB)

- **1.1 Typed config validators.** Add to `src/trading_engine/utils/guards.py`:

  ```python
  def get_nonnegative_float(config, key, default): ...   # finite, >=0
  def get_positive_float(config, key, default): ...      # finite, >0
  def get_nonnegative_int(config, key, default): ...     # int, >=0
  def get_positive_int(config, key, default): ...        # int, >0
  def get_boolean(config, key, default): ...             # bool (coerce "true"/1)
  ```

  Each: `getattr(config, key, default)` → `None`/`""` → default → coerce → finite check → `raise ValueError(f"{key} must be ...")`. Never silently fall back on `0`.

- **1.2 Detector defaults + zero fix** (`pattern_detector.py:24, 30, 57`):

  ```python
  _min_atr  = get_nonnegative_float(config, "min_atr_filter", 0.0)          # 0 disables
  _mult     = get_positive_float(config, "big_body_multiplier", 1.5)        # >0, typically >1
  _pat_pos  = get_nonnegative_float(config, "pattern_position_atr_mult", 1.5)  # 0 disables
  ```

  Acceptance: `pattern_position_atr_mult=0` disables the extension filter; `1.5` and `2.0` both work; negative/NaN/inf raise; `docs/pattern_detector.md` updated to 1.5.

- **1.3 Migrate all `or default` sites** behind `config_validation_strict` (default off):
  - `ema.py:101` (`nan_guard_min_warmup_mult`, positive int), `:110` (`min_slope_degrees`, nonneg float), `:117` (`risk_reward_ratio`, positive float — see schema note §4).
  - `trend_filters.py:42` (`min_slope_atr`, nonneg), `:81` (`trend_strength_mult`, nonneg, `<=1` disables), `:90` (`absolute_min_slope`, nonneg, 0 disables), `:99` (`slope_acceleration_lookback`, nonneg int, **0 disables**).
  - `entry_assembler.py`: `crossover_min_slope`, `pullback_max_distance_atr`, `breakout_fractal_lookback`, `breakout_lookback_bars`, `pattern_free_strength_mult`, `pattern_free_max_extension_atr`, `pullback_min_trend_bars`, `regime_exec_adx_chop_max`, `regime_exec_gap_atr_chop`, `regime_adx_chop_max`, `regime_gap_atr_chop`.
  - `entry_gates.py:207` (`live_chop_veto_max_chop`, nonneg, 0 disables).
  - When `config_validation_strict=False`, run BOTH paths in shadow: if coerced value differs from the legacy `or` result, log a warning listing field, raw value, legacy result, strict result. This finds latent config bugs without changing live behavior.

- **1.4 PatternDetector raw preservation + accurate counts** (`pattern_detector.py`):
  - Add before legacy clearing: `bullish_pattern_raw`, `bearish_pattern_raw` (full label strings), six flags `bull_pin_detected`, `bull_engulfing_detected`, `bull_big_body_detected` (+ bearish), and `bullish_pattern_rejection_reason` / `bearish_pattern_rejection_reason`.
  - Legacy `bullish_pattern`/`bearish_pattern` labels and clearing order stay **byte-identical**.
  - Fix counts exactly per improvment.md P0-03: intersect with raw presence, count sequentially (extension then ATR), store independent fail flags. Verified current bug: `pattern_detector.py:65, 72` count bars, not patterns.
  - Reasons: `EMA_EXTENSION`, `ATR_BELOW_FLOOR`, `ATR_NOT_READY`, `ATR_ZERO`, `INVALID_OHLC`, `INSUFFICIENT_HISTORY`, `CROSS_SESSION` (last one added in task 4.x).
  - Gate raw-preservation behind `preserve_raw_patterns` (default True — additive only, safe on by default; toggles to False restore exact legacy output).

- **1.5 OHLC/ATR guards in detector** (`pattern_detector.py`, before pattern math):
  - Validate `np.isfinite(o/h/l/c)`, `high >= max(open,close)`, `low <= min(open,close)`, `high >= low`. On violation: mark `INVALID_OHLC`, force both raw labels empty for that bar. Never rewrite prices.
  - Reuse the existing `data_ohlc_consistency_check` result where the pipeline already ran it (`market_data/dhan_rest.py:205`); the detector check is the last line of defense, not a duplicate.
  - ATR validity: `atr_valid = np.isfinite(atr) & (atr > 0)`; ATR-dependent filters only run where `atr_valid`; reasons per 1.4. This fixes the verified NaN-ATR escape (improvment.md P0-15).

- **1.6 ORB as-of fix** (`indicators/regime.py:_add_session_features`, lines 221-234):
  - Keep `orb_high_raw`/`orb_low_raw` (full-day groupby results) for diagnostics.
  - Right-labelled rule: ORB `[orb_start, orb_end)` is complete at the bar **labeled `orb_end`**; define:

    ```python
    dt = pd.to_datetime(out["datetime"])          # right labels (bar ENDS)
    orb_end_ts = pd.Timestamp.combine(dt.dt.date.iloc[0], _parse_hhmm(orb_end))
    orb_available = (dt >= orb_end_ts) & orb_window_complete
    out["orb_available"] = orb_available
    out["orb_high"] = np.where(orb_available, out["orb_high_raw"], np.nan)
    out["orb_low"]  = np.where(orb_available, out["orb_low_raw"], np.nan)
    out["orb_position"] = np.where(orb_available, out["orb_position"], np.nan)
    ```

  - `orb_window_complete`: expected ORB bar count per day = `(orb_end - orb_start).minutes / base_tf_minutes`; false if any expected ORB bucket is missing (feed gap) — then no ORB features that day.
  - Tests: 09:20/09:25 decisions see NaN ORB; the first bar labeled `>= 09:30` sees final ORB; 3-min/5-min resampling; missing opening candle → `orb_window_complete=False`; replay/live agreement.
  - Keep the existing `htf_backtest_live_parity` lag (`optimizer_tf.py:237-258`); add a regression test that every `htf*/htf2*` column is shifted before any gate reads it. Do **not** rebuild HTF lag.

- **1.7 Config surface updates** (same commit):
  - `models/backtest_config.py`: add new fields (see §4) with defaults; fix none of the existing values.
  - `config/schema.json`: entries for every new key; bounds matching §4; cross-parameter rules for new interactions (e.g., `early_entries_enabled=True` requires `section18_early_entry=True`).

### Phase 2 — Raw candidates + shadow reuse (no live change)

- **2.1 `strategies/candidate_extraction.py` (new).** `RawCandidateExtractor.extract(ctx)` runs **after PatternDetector, before TrendFilters**, using only raw evidence:
  - Raw base: `raw_up = (ema_fast > ema_slow) & (bullish_pattern_raw != "")`, `raw_down` mirrored — deliberately lighter than the TrendFilters chain (no slope floor, no HTF, no price position).
  - Method masks built from raw inputs: crossover (raw EMA cross on `ema_fast`/`ema_slow`), pullback proximity (raw close vs fast EMA), breakout (raw fractal/swing levels), pattern-free (raw slope strength `ema_fast_slope_deg`), trend-engine (defer — regime features are computed later; mark `NOT_EVALUATED` in Phase 2).
  - Store on ctx: `ctx.raw_methods` (dict mirroring `entry_methods` keys), `ctx.raw_long/raw_short`. Zero effect on `ctx.up/down` or any legacy mask.
  - Behind `raw_candidates_enabled` (default False in Phase 2 to keep the diff minimal; True when shadow mode is active).
- **2.2 EntryAssembler split (behavior-preserving).** Factor the regime section (`entry_assembler.py:209-393`) into `_apply_regime_restrictions(ctx)`; `apply(ctx)` calls it unchanged. Additive change: each restriction writes its reason into `ctx.veto_reasons` (dict mask→reason code, e.g., `CHOP_VETO`, `REGIME_ROUTER`, `LUNCH_BLOCK`, `SCALP_ONLY_RANGE`). No mask math changes.
- **2.3 Candidate-level shadow audit.** Extend the shadow record without touching `_norm_signal`'s 6-field signature:
  - New writer `monitoring/candidate_audit.py` (JSONL, one line per candidate): fields exactly as improvment2.md §7 lists (`candidate_id, instrument, timeframe, bar_end, entry_method, candidate_direction, raw_pattern, pattern_eligible, execution_alignment, htf_alignment, regime_alignment, chop_veto, market_state, early_entry_state, signal_stage, hard_gate_passed, signal_executable, legacy_signal, proposed_signal, signal_block_reason, feature_available_at`).
  - `candidate_id = "CAND-" + sha256(symbol|tf|bar_end|direction|method)[:16]` — deterministic, distinct prefix from `"EE-"` (`early_entry.py:115`).
  - Keep `ShadowModeComparator` as the top-line legacy-vs-proposed comparator; the audit JSONL is the "why" channel. Reuse `_shadow_candidate_events` plumbing in `section18_runtime.py:148` where applicable.

### Phase 3 — SignalDecisionEngine (shadow first)

- **3.1 `strategies/signal_decision_engine.py` (new).** Components:
  - `EntryCandidate` dataclass: `candidate_id, direction, method, stage, eligible, rejection_reasons` (improvment2.md §4 contract, plus `bar_end`).
  - `evaluate(ctx)` → per-bar stages using completed-bar evidence only:
    - `EARLY`: raw pattern/execution valid, HTF/regime not confirming, no hard conflict.
    - `CONFIRMED`: execution valid + primary HTF + regime aligned + chop veto satisfied.
    - `STRONG`: CONFIRMED + secondary HTF + stronger momentum (`exec_adx >= 25` experimental).
    - `REJECTED`: hard veto active or contradictory context. **Hard vetoes (chop, session, forming, risk, OHLC/ATR invalid, cooldown) always force `signal_executable=False` — including EARLY** (improvment2.md §1; this removes the improvment1.md B.2 contradiction).
    - `NO_SIGNAL`: no candidate.
  - Stage thresholds are config keys (`stage_early_adx_min`, `stage_confirmed_adx_min=22`, `stage_strong_adx_min=25`) — reconciled with the chop veto: `stage_early_adx_min` default 15 sits BELOW `regime_exec_adx_chop_max=20`, so an ADX-17 EARLY candidate is classified EARLY but **not executable** while the chop veto is on. Document this explicitly.
  - `arbitrate(candidates, priority)`: stable sort by `(method_priority, candidate_id)`; `method_priority` from config `candidate_method_priority` (default order mirrors legacy: `CANDLE_PATTERN > TREND_ENGINE > BREAKOUT > PULLBACK > EMA_CROSSOVER > PATTERN_FREE`). Non-selected candidates get `NOT_SELECTED`. Emit ≤1 directional entry per instrument/bar unless execution model already supports multiple.
- **3.2 Stage/state separation.** `signal_stage` is a per-bar classification; `early_entry_state` remains owned by `EarlyEntryStateMachine` (`early_entry.py`). Do NOT add `STRONG` to the state-machine enum. Possible combinations (`TRIGGERED + EARLY`, `CONFIRMED + STRONG`) are documented and tested, not treated as errors (improvment2.md §2).
- **3.3 Diagnostic columns** written only when `signal_decision_engine_enabled=True` (shadow): `candidate_direction`, `signal_stage`, `signal_executable`, `signal_block_reason`, `entry_method`, `feature_available_at`, `legacy_signal`, `proposed_signal`. Final `signal` column untouched.
- **3.4 Funnel integration.** Snap `ctx.funnel.snap("stage_early"/"stage_confirmed"/"stage_strong"/"stage_rejected", masks)` so stage transitions appear in the existing per-stage diagnostics.
- **3.5 Shadow run.** In `ema.py`, when `signal_decision_engine_enabled` and shadow output dir configured: run legacy `SignalBuilder` path and the new engine side by side; feed `ShadowModeComparator.compare(legacy, candidate)` + candidate audit. No proposed entry reaches orders.
- **3.6 `early_entry_state` serialization.** The state machine lives in `section18_runtime.py` keyed by signal_id (`self.early_machines`); per-bar diagnostics join `EarlyEntryStateMachine.history` events onto bars by event `timestamp` at audit time (not a df column in the EMA path). Write `early_entry_state` only in the candidate audit JSONL and (optionally) a post-hoc join column in exports.
- **3.7 CSV contract.** New exported columns are additive only; verify `strip_component_prefixes` (`optimizer_tf.py:285-286`) handles them; register names in `utils/columns.py` if a central column registry exists; run the five `signals_<tf>.csv` consumers (`output_reporting.py`, `today_filter.py`, `state_population.py`, `live_feed_helpers.py`, `sweep_finalize.py`) against a snapshot with the new columns present.

### Phase 4 — Eligibility quality filters (each behind its own flag, default off)

- **4.1 `strategies/pattern_eligibility.py` (new).** `PatternEligibilityEvaluator.evaluate(ctx, candidates)` applies method-specific quality rules to candidates (NOT to raw detection):
  - Big Body historical baseline: `body.shift(1).rolling(big_body_lookback, min_periods=big_body_min_history).mean()`; `big_body_ratio = body / historical_mean.where(historical_mean > 0)` (fixes `pattern_detector.py:35` verified bug; legacy path untouched).
  - Big Body close location: `close_location = (close-low)/(high-low)`, bull ≥ `bull_close_location_min` (0.75), bear ≤ `bear_close_location_max` (0.25); optional `body_atr_ratio >= 0.5`.
  - Pin Bar: `range_atr_ratio >= pin_min_range_atr` (reuse or alias existing `min_range_atr_mult` — pick ONE key, remove the duplicate per improvment2.md §6); wick-fraction quality (bull: lower ≥ 55%, upper ≤ 20%, close ≥ 70%; bear mirrored) as OPTIONAL gates, kept independent of the legacy 2x/0.75 raw conditions.
  - Engulfing: `engulf_body_ratio = current_body / prev_body` (zero-guarded), optional min `engulf_min_body_ratio=1.2`, `engulf_strict` overshoot; `engulfing_same_session_only=True` in new mode (legacy unchanged).
  - Body position vs EMA9/15 (P1-11 geometry, computed once, thresholds per method): `above_pct/below_pct` from improvment.md's verified snippet; modes `FAST_ONLY/SLOW_ONLY/BOTH_EMAS/EITHER_EMA`. **Method-specific only** — pullback/reversal candidates are exempt from the 75% above-both rule (improvment2.md §8 special caution).
  - EMA extension evidence (P1-12): `close_distance_ema_atr`, `body_low_distance_ema_atr`, `body_high_distance_ema_atr` (positive finite ATR only); replaces the binary close-based clearing in the NEW path only.
- **4.2 Same-session engulfing.** In `pattern_detector.py`, add `engulfing_same_session_only` (default True in new mode, False = legacy): compare session day of `pbear`/`pbull` shifted bars; mark `CROSS_SESSION` rejection otherwise. Legacy label output unchanged.
- **4.3 Evaluate each filter individually** (improvment2.md Phase 5): per-filter flag, measure pattern frequency, candidate→signal conversion, false-signal rate, entry latency, per-regime performance on the Phase 0 baselines.

### Phase 5 — Activation, metrics, documentation, rollback

- **5.1 Activation matrix.** Only flip a flag to default-on after: shadow parity ≥ threshold, zero regression diffs, and out-of-sample validation. EARLY execution additionally requires a separately approved early-entry policy (`early_entries_enabled` reconciled with `section18_early_entry`).
- **5.2 Metrics** (from improvment.md §8): trade count, entry latency, stage precision, win rate, profit factor, net expectancy, max drawdown, MAE/MFE, market-state breakdown, rejected-pattern counts, live/replay parity — with option-level bid-ask/slippage/fees/taxes.
- **5.3 Docs.** Update `docs/pattern_detector.md` (defaults 1.5, raw columns, reasons), `docs/SignalController.md` (stage model vs five-state market_state), `docs/ARCHITECTURE.md` (new modules + timestamp convention), `docs/improvment1.md`/`improvment2.md` status lines → implemented/rolled-back references.
- **5.4 Rollback.** Every behavior change ships with its flag; rollback = flag off + restore Phase 0 snapshot; parity check re-runs `test_live_session_equivalence.py` and the Phase 0 CSV diff.

---

## 4. Config registry (authoritative)

| Key | Type / validation | Default | Zero semantics | Schema entry |
|---|---|---|---|---|
| `pattern_position_atr_mult` | nonneg float | **1.5** | 0 disables | existing (min 0.0) — align docs |
| `big_body_multiplier` | positive float | 1.5 | — (must be >0) | existing (min 0.1) |
| `min_atr_filter` | nonneg float | 0.0 | 0 disables | existing |
| `risk_reward_ratio` | positive float | 2.0 | — | existing; raise min from 0.0 → 0.01 or keep nonneg (decide in 0.5) |
| `slope_acceleration_lookback` | nonneg int | 3 | 0 disables | existing (min 0) |
| `min_slope_degrees` | nonneg float | 30 | 0 allowed | existing |
| `nan_guard_min_warmup_mult` | positive int | 2 | — | existing |
| `trend_strength_mult` | nonneg float | 1.2 | ≤1 disables | existing |
| `absolute_min_slope` | nonneg float | 0.0 | 0 disables | existing |
| `live_chop_veto_max_chop` | nonneg float | 0.0 | 0 disables | existing |
| `chop_veto_enabled` | bool | True | — | add to schema |
| `preserve_raw_patterns` | bool | True | — | new |
| `pattern_diagnostics_enabled` | bool | True | — | new |
| `pattern_detector_v2_enabled` | bool | False | — | new |
| `signal_decision_engine_enabled` | bool | False | — | new |
| `early_entries_enabled` | bool | False | — | new (cross-rule: requires `section18_early_entry`) |
| `pattern_quality_filters_enabled` | bool | False | — | new (master switch for §4 filters) |
| `raw_candidates_enabled` | bool | False | — | new |
| `config_validation_strict` | bool | False | — | new |
| `strict_htf_conflict_veto` | bool | True | — | new |
| `engulfing_same_session_only` | bool | True (new mode) | — | new |
| `engulf_min_body_ratio` | positive float | 1.2 | — | new |
| `engulf_strict` | bool | False | — | new |
| `pin_min_range_atr` | nonneg float | 0.25 | 0 disables | new OR reuse `min_range_atr_mult` (resolve in 0.5 — no duplicate) |
| `big_body_lookback` | positive int | 10 | — | new |
| `big_body_min_history` | positive int | 10 | — | new |
| `bull_close_location_min` | float [0,1] | 0.75 | — | new |
| `bear_close_location_max` | float [0,1] | 0.25 | — | new |
| `body_position_enabled` | bool | False | — | new |
| `buy_body_above_ema_pct` | float [0,100] | 75 | — | new |
| `sell_body_below_ema_pct` | float [0,100] | 75 | — | new |
| `body_position_ema_mode` | str enum | `BOTH_EMAS` | — | new (allowed values in schema) |
| `stage_early_adx_min` | nonneg float | 15 | — | new |
| `stage_confirmed_adx_min` | nonneg float | 22 | — | new |
| `stage_strong_adx_min` | nonneg float | 25 | — | new |
| `candidate_method_priority` | list[str] | legacy order | — | new |

---

## 5. Module change summary

| File | Change | Flag |
|---|---|---|
| `utils/guards.py` | 5 typed config getters | n/a (pure utils) |
| `strategies/pattern_detector.py` | raw labels/flags/reasons, fixed counts, OHLC/ATR guards, typed config, same-session engulfing | `preserve_raw_patterns`, `pattern_diagnostics_enabled`, `pattern_detector_v2_enabled`, `config_validation_strict` |
| `indicators/regime.py` | ORB as-of masking + `orb_available`/`orb_window_complete` | `orb_asof_enabled` (default True after validation) |
| `strategies/candidate_extraction.py` (new) | raw per-method candidates pre-TrendFilters | `raw_candidates_enabled` |
| `strategies/entry_assembler.py` | factor `_apply_regime_restrictions`, record veto reasons | none (behavior-preserving) |
| `strategies/signal_decision_engine.py` (new) | stages, arbitration, diagnostics | `signal_decision_engine_enabled` |
| `strategies/pattern_eligibility.py` (new) | method-specific quality filters | `pattern_quality_filters_enabled` + per-filter flags |
| `monitoring/candidate_audit.py` (new) | candidate JSONL audit | `pattern_diagnostics_enabled` / shadow |
| `monitoring/shadow.py` | unchanged comparator; audit runs alongside | — |
| `strategies/ema.py` | wiring: extractor + decision engine + shadow feed | flags above |
| `models/backtest_config.py`, `config/schema.json` | new fields + schema + cross rules | n/a |
| `engine/section18_runtime.py` | feed candidate audit; join lifecycle state for diagnostics | existing `section18_*` flags |

---

## 6. Test matrix (files to extend/create)

| Requirement | File |
|---|---|
| Legacy parity with new flags off (byte-identical CSV) | `tests/regression/test_live_session_equivalence.py` + Phase 0 snapshot diff |
| Config zero/None/NaN/inf/type boundaries for every §4 field | new `tests/unit/test_config_validators.py`; new `tests/unit/test_pattern_detector_config.py`; schema tests |
| Raw labels survive clearing; rejection counts = removed labels; multi-reason flags | `tests/integration/test_pattern_trace.py` (extend) |
| Invalid OHLC → no pattern, `INVALID_OHLC`; NaN/zero ATR → no ATR-dependent decision | `tests/unit/test_candles.py`, `tests/unit/test_candle_components.py` (extend) |
| ORB as-of: 09:20/09:25 blind, ≥09:30 visible, resampling, missing ORB candle | new `tests/unit/test_feature_availability.py` |
| HTF/HTF2 lag locked by regression test | `tests/unit/test_htf_confirm.py` (extend) |
| Stage/state independence; allowed combos (TRIGGERED+EARLY, CONFIRMED+STRONG); no STRONG in state enum | `tests/unit/test_section18_early_entry.py` (extend) + new `tests/unit/test_signal_decision_engine.py` |
| Arbitration determinism; ≤1 entry per bar; `NOT_SELECTED` preserved | new `tests/unit/test_signal_decision_engine.py` |
| Hard veto invariants: EARLY/CONFIRMED/STRONG never executable under active chop/session/forming/risk veto | new `tests/unit/test_signal_decision_engine.py` |
| Forming-bar preview never executes | `tests/unit/test_forming_bars.py`, `tests/unit/test_early_entry_mode.py` |
| Candidate audit JSONL fields + stable `CAND-` IDs | extend `tests/unit/test_section18_monitoring.py` + new audit tests |
| Replay/live equivalence; signal suppressor | `tests/regression/test_live_session_equivalence.py`, `tests/integration/test_historical_same_flow.py` |
| New CSV columns additive; five consumers unaffected | extend `tests/integration/test_session_loop.py` or new export-contract test |

---

## 7. Rollback and parity gates

1. Every phase ends with: full `pytest` + Phase 0 CSV diff + shadow comparison review.
2. Any regression in `test_live_session_equivalence.py` blocks the phase.
3. Shadow parity < 100% is acceptable ONLY when each difference is attributable to a documented bug fix or a flagged, deliberate change (recorded in the candidate audit JSONL).
4. Live enablement checklist (per improvment2.md §11): all acceptance criteria ticked, replay + out-of-sample validation with option economics, rollback flag tested once in a real session.

---

## 8. Definition of done

- Raw pattern evidence (6 flags + raw labels) is never lost; every rejection has a reason code.
- Config validation is typed and zero-semantics-explicit; schema and dataclass defaults agree (1.5 canonical).
- ORB and HTF features are strictly available-as-of, proven by unit tests and locked regressions.
- EARLY is visible and diagnosable but **cannot execute** past any hard veto.
- `signal_stage` (per-bar quality) and `early_entry_state` (event lifecycle) are separate, mapped, and tested.
- Candidates are per-method, deterministically arbitrated, with `NOT_SELECTED` evidence retained.
- Shadow runs reuse `ShadowModeComparator` + candidate audit; every legacy-vs-proposed difference is attributable.
- With new features disabled, legacy output is reproducible (except explicitly approved fixes).
- Any live-enabled change has passed replay, regression, and chronological out-of-sample testing with realistic NIFTY option execution costs.
