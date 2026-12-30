# trandFinder — PatternDetector and Signal Decision Engine Implementation Plan

**Status:** Proposed, not implemented  
**Scope:** EMA 9/15 execution strategy, candle patterns, HTF/regime interaction, live/replay parity  
**Objective:** Detect early opportunities without losing pattern evidence or weakening hard safety gates.

> The review is based on supplied code/documentation. Verify integration points against the repository before changing behavior. All example thresholds are experimental, not validated NIFTY settings.

## 1. What is wrong with the current interaction?

The current pipeline is `IndicatorEngine → PatternDetector → TrendFilters → EntryAssembler → EntryGates → SignalBuilder`. The detector clears patterns on EMA extension or ATR floor before entry evaluation. Trend filters and market-state gates may then reject an emerging signal simply because HTF/ADX/regime confirmation lags the execution timeframe. Once a candidate has been removed upstream, a later decision engine cannot recover it.

**Illustrative 3-minute NIFTY case:** EMA 9 > EMA 15, bullish engulfing, fast slope rising, ADX 17 and rising, 15-minute HTF neutral, 1-hour HTF bullish, regime TRANSITION, chop veto false. A blanket `TRANSITION → reject all` rule discards the early candidate. The better behavior is to **record an EARLY candidate** and execute it only if a separately enabled, validated early-entry policy permits it.

Other interaction defects:
- Pattern labels are destroyed rather than retained with rejection reasons.
- HTF alignment, ADX and regime are sometimes treated as interchangeable mandatory gates even though they describe different evidence.
- HIGH_VOLATILITY overrides directional market-state labels, hiding trend direction.
- HTF/global strength, ORB broadcasting and merge timing may introduce future-data leakage if not computed as-of bar availability.
- Entry methods without candle patterns need their own evidence and eligibility policy; do not force all methods through a pattern-only gate.

## 2. Introduce three signal stages

| Stage | Definition | Execution policy |
|---|---|---|
| `EARLY` | Execution momentum/pattern valid; HTF or regime not yet confirmed; no hard conflict | Candidate only by default; opt-in early trading with independent risk limits |
| `CONFIRMED` | Execution valid, primary HTF and regime aligned, momentum confirmed | Standard entry if all hard gates pass |
| `STRONG` | Execution valid, primary and secondary HTFs aligned, regime aligned, stronger momentum | Continuation/strong-trend entry if all hard gates pass |
| `REJECTED` | Hard veto, contradictory context under configured policy, or insufficient evidence | No executable signal |
| `NONE` | No candidate | No signal |

Illustrative, **not optimized**, thresholds: `EARLY: ADX >= 15 and rising`, `CONFIRMED: ADX >= 22`, `STRONG: ADX >= 25`. Require pattern or valid alternative-method evidence, EMA alignment as appropriate, and data validity. Missing secondary HTF must be handled explicitly, not silently equated with bearish.

**Decision examples:**

| Execution | HTF1 | Regime | Chop | Proposed stage |
|---|---|---|---|---|
| Bullish | Bullish | TREND_UP | False | CONFIRMED, or STRONG with HTF2/strength |
| Bullish | Neutral | TRANSITION | False | EARLY candidate, not automatically executable |
| Bullish | Bearish | TREND_DOWN | False | REJECTED under strict conflict policy |
| Bullish | Bullish | RANGE | False | Range-scalp candidate only if a dedicated policy exists |
| Bullish | Bullish | TREND_UP | True | REJECTED if chop veto configured hard |
| Bearish | Bearish | TREND_DOWN | False | CONFIRMED/STRONG |

A stage is **not** a calibrated probability or guarantee of profitability. Record transitions between stages for later evaluation.

## 3. Separate hard gates from soft confirmations

**Hard gates (must block execution):** forming/incomplete candle, invalid OHLC, insufficient indicator warmup, missing required feature/ATR <= 0, disallowed session/opening bell, risk/exposure limits, and configured hard chop veto. Never bypass these for EARLY signals.

**Soft evidence (classify/score, do not automatically delete candidate):** primary/secondary HTF trend and strength, regime, ADX level and change, DI spread, EMA slope and acceleration, candle strength, body position and EMA extension. Explicit strong opposite HTF/regime can remain a configurable **policy veto**; neutral/missing context is not the same as opposite direction.

Keep `candidate_direction`, `signal_stage`, `signal_executable`, `signal_block_reason`, `entry_method` and final `signal` separate. Apply session/risk/cooldown constraints after classification. A `REJECTED` candidate retains its original direction and evidence while final `signal=0`.

## 4. Recommended trandFinder architecture

```text
Market data / completed-bar timestamps
    → Data quality + availability validation
    → IndicatorEngine (EMA, ATR, slopes, ADX, geometry)
    → PatternDetector (raw labels, all matching flags)
    → EntryAssembler (raw candidates by entry method)
    → ContextEvidence (HTF, regime, market state, chop)
    → PatternEligibilityEvaluator (ATR/extension, method-specific rules)
    → SignalDecisionEngine (EARLY / CONFIRMED / STRONG / REJECTED)
    → EntryGates (hard session/chop/risk/cooldown)
    → SignalBuilder (final signal, price plan, reasons)
    → Audit / CSV / replay
```

**Migration caveat:** The existing `TrendFilters` currently precedes `EntryAssembler`. Keep it in the legacy branch, but expose *raw candidate masks before restrictive trend/HTF filters* for the proposed branch. Never loosen the live legacy path merely to make early candidates visible.

**File responsibilities:**
- `strategies/indicator_engine.py`: normalized slopes, acceleration, body-to-EMA geometry.
- `strategies/pattern_detector.py`: raw six pattern flags and labels; legacy filtered columns during migration.
- `strategies/pattern_eligibility.py` (new): ATR, extension and entry-method-specific pattern eligibility.
- `strategies/trend_filters.py`: expose alignment evidence separately from strict legacy masks.
- `strategies/entry_assembler.py`: raw candidates with method and direction; preserve pattern-free methods.
- `strategies/signal_decision_engine.py` (new): classify candidates, record conflicts, return execution recommendation.
- `strategies/entry_gates.py`: hard vetoes and session/risk policy.
- `strategies/signal_builder.py`: final signal and complete reason fields.
- `strategies/ema.py`: orchestrate both branches under feature flags.
- `execution/optimizer_tf.py` and `indicators/regime.py`: as-of completed-bar joins and validity.

## 5. PatternDetector: 18 detailed improvements and corrections

### P0-01. Fix zero configuration bug

**Wrong:** `float(getattr(config, 'pattern_position_atr_mult', 2.0) or 2.0)` turns explicit `0` into `2.0`, despite documentation saying zero disables extension filtering. Configured default reportedly 1.5 and code fallback 2.0 also disagree.

**Correct:**
```python
def nonnegative_float(config, key, default):
    value = getattr(config, key, default)
    value = default if value is None else float(value)
    if not np.isfinite(value) or value < 0:
        raise ValueError(f'{key} must be finite and nonnegative')
    return value

extension_mult = nonnegative_float(config, 'pattern_position_atr_mult', 2.0)
# 0 means disabled; choose/document one canonical default.
```
**Acceptance:** 0 disables, 1.5 and 2.0 work, negative/NaN fail fast; config/docs match. Note `big_body_multiplier` also uses `or`, so validate it explicitly (require > 0, normally > 1).

### P0-02. Preserve raw patterns before clearing

**Wrong:** `df.loc[extended, 'bullish_pattern'] = ''` destroys the detection evidence. **Correct:** write `bullish_pattern_raw`, `bearish_pattern_raw`, separate `*_pattern_valid` and `*_rejection_reason`; keep existing `bullish_pattern`/`bearish_pattern` filtered for backward compatibility. Example: raw=`Bullish Engulfing`, valid=False, legacy label=`''`, reason=`EMA_EXTENSION`. Do not change existing EntryAssembler semantics until migration.

### P0-03. Fix rejection counts

**Wrong:** `(_bull_extended | _bear_extended).sum()` counts extended bars with no patterns; `(~atr_ok).sum()` counts ATR-invalid bars with no patterns. **Correct:** intersect with raw pattern presence; count sequentially (extension then ATR) for mutually exclusive funnel totals, and store independent fail flags for multi-reason analysis.
```python
bull_pos_reject = bull_raw.ne('') & bull_extended
bear_pos_reject = bear_raw.ne('') & bear_extended
position_rejected = int(bull_pos_reject.sum() + bear_pos_reject.sum())
bull_atr_reject = bull_raw.ne('') & ~bull_pos_reject & ~atr_ok
bear_atr_reject = bear_raw.ne('') & ~bear_pos_reject & ~atr_ok
```

### P0-04. Validate OHLC geometry

Require finite OHLC, `high >= max(open, close)`, `low <= min(open, close)` and `high >= low`. Otherwise negative wicks can accidentally pass tests. Do not silently rewrite bad prices. For engulfing also validate the previous candle. Record `INVALID_OHLC`.

### P1-05. Remove current bar from Big Body baseline

**Wrong:** `body.rolling(10, min_periods=1).mean()` includes the evaluated candle and has unstable initial windows. **Correct:** `body.shift(1).rolling(10, min_periods=10).mean()`; `big_body_ratio = body / historical_mean.where(historical_mean > 0)`. Keep legacy behavior behind a flag. Example: nine previous bodies of 2 and current body 10 yield legacy ratio 3.57 versus historical ratio 5.0 (for a full ten-bar baseline with previous bodies of 2).

### P1-06. Require meaningful Big Body close quality

Measure `close_location = (close-low)/(high-low)` with zero-range handling. Experimental bullish close location >= 0.75 and bearish <= 0.25; optionally require `body_atr_ratio >= 0.5`. Treat as method-specific quality filters, not universal facts.

### P1-07. Prevent insignificant tiny Pin Bars

Existing wick/body ratio can pass on a tiny candle relative to ATR. Add `range_atr_ratio = (high-low)/ATR`; test optional minimum around 0.25. Keep raw pin flag independent of the optional eligibility threshold.

### P1-08. Measure Pin Bar rejection strength

Calculate lower/upper wick fractions of full range. Experimental bull: lower wick >= 55%, upper <= 20%, close location >= 70%; bear mirrored (upper >= 55%, lower <= 20%, close <= 30%). Retain existing 2x dominant wick and 0.75x opposite wick conditions for legacy parity. Test redundancy before making all filters mandatory.

### P1-09. Strengthen Engulfing classification

Existing `<=`/`>=` accepts ties. Add `engulf_body_ratio = current_body / previous_body` (zero guarded), optional minimum 1.2, and configurable strict overshoot. Preserve raw textbook-style condition separately from strong-engulfing qualification.

### P1-10. Add context without polluting raw detection

Record engulfing proximity to EMA, after-pullback state, ORB boundary, HTF conflict and sideways regime as contextual evidence. Do not make raw detection depend on HTF/ADX; different methods interpret the same candle differently.

### P1-11. Add configurable body positioning relative to EMA 9 and EMA 15

For body bottom `b0=min(open,close)`, top `b1=max(open,close)`, size `b=b1-b0`:
```python
above_pct = 100 * (b1 - np.maximum(b0, ema)).clip(lower=0) / b.where(b > 0)
below_pct = 100 * (np.minimum(b1, ema) - b0).clip(lower=0) / b.where(b > 0)
above_pct = above_pct.clip(0, 100)
below_pct = below_pct.clip(0, 100)
```
Apply to both `ema_fast` and `ema_slow`; support `FAST_ONLY`, `SLOW_ONLY`, `BOTH_EMAS`, `EITHER_EMA` and configurable 50/75/90/100% thresholds. Doji body positioning is undefined, not automatically 100%. Calculate geometry once; apply method-specific thresholds downstream.

### P1-12. Replace binary EMA-extension clearing with evidence

Compute `close_distance_ema_atr`, `body_low_distance_ema_atr`, `body_high_distance_ema_atr` using positive finite ATR. Distinguish candle starting near EMA and closing far away from a candle whose entire body is extended. Keep existing close-based extension rule only in legacy eligibility; new policy can differ by breakout/pullback/reversal method.

### P1-13. Add ATR-normalized candle strength

`body_atr_ratio = abs(close-open)/ATR` and `range_atr_ratio = (high-low)/ATR`; guard ATR <= 0 and missing. A high ratio can be momentum **or** exhaustion; do not treat it as a monotonic quality score without validation.

### P2-14. Preserve simultaneous pattern matches

Keep `bull_pin_detected`, `bull_engulfing_detected`, `bull_big_body_detected` and bearish equivalents, plus pattern counts. Preserve the legacy primary label priority `Pin > Engulfing > Big Body` while logging all matches.

### P0-15. Handle missing/zero ATR explicitly

With the ATR floor disabled, NaN ATR currently makes extension comparisons false, potentially leaving a pattern eligible. Use `atr_valid = isfinite(atr) & (atr > 0)` and reason codes `ATR_NOT_READY`, `ATR_ZERO`, `ATR_BELOW_FLOOR`. Keep raw detection possible but block ATR-dependent execution until valid.

### P1-16. Avoid accidental cross-session engulfing

`pbear = bear.shift(1)` compares previous trading day to today's first candle. Add `engulfing_same_session_only` (recommended default for new mode) and validate exchange-session IDs/time zones. Preserve legacy behavior in compatibility mode.

### P1-17. Add per-direction rejection diagnostics

Emit `bullish_pattern_rejection_reason`, `bearish_pattern_rejection_reason`, and multi-reason flags. Use codes such as `EMA_EXTENSION`, `ATR_BELOW_FLOOR`, `INVALID_OHLC`, `INSUFFICIENT_HISTORY`, `CROSS_SESSION`. Report counts by pattern type, timeframe, entry method and regime.

### P0-18. Separate detection from eligibility and final decision

`PatternDetector` answers *what candle formed?* `PatternEligibilityEvaluator` answers *does it meet this method's conditions?* `SignalDecisionEngine` answers *what stage and context support?* `EntryGates` answers *may it execute?* Keep final `signal` distinct from candidates and evidence. Avoid duplicate suppression or allowing a pattern-free method to bypass mandatory safety gates.

## 6. Configuration proposal

```python
# Proposed experimental settings; defaults must be reconciled with production config.
pattern_detector_v2_enabled = False
signal_decision_engine_enabled = False
early_entries_enabled = False
pattern_quality_filters_enabled = False
pattern_diagnostics_enabled = True
preserve_raw_patterns = True
strict_htf_conflict_veto = True
strict_chop_veto = True
big_body_multiplier = 1.5
big_body_lookback = 10
big_body_min_history = 10
pin_wick_body_ratio = 2.0
pin_opposite_wick_max_ratio = 0.75
pin_min_range_atr = 0.25
engulf_min_body_ratio = 1.2
engulf_strict = False
engulfing_same_session_only = True
bull_close_location_min = 0.75
bear_close_location_max = 0.25
body_position_enabled = False
buy_body_above_ema_pct = 75
sell_body_below_ema_pct = 75
body_position_ema_mode = 'BOTH_EMAS'
# Set this to the verified deployed default, not blindly to 1.5 or 2.0.
pattern_position_atr_mult = 1.5
```

## 7. How to implement without breaking existing behavior

### Phase 0 — Baseline and contracts
1. Snapshot current config and code; export deterministic `signals_<tf>.csv` for representative NIFTY sessions and timeframes.
2. Record current per-bar raw/filtered patterns, entry masks, signal, stops, targets and reasons.
3. Define canonical bar timestamp convention and when each HTF/regime/ORB feature becomes available. Remove global HTF-strength future leakage and pre-completion ORB leakage before trusting backtests.

### Phase 1 — Additive instrumentation (no live decision changes)
1. Add raw labels, all six flags, geometry and rejection reason columns.
2. Keep old filtered `bullish_pattern`/`bearish_pattern` exactly as the legacy entry path expects.
3. Correct diagnostic counts; flag invalid OHLC/ATR, but isolate any behavior-changing fixes behind a controlled rollout and document them.
4. Assert legacy signals unchanged on valid historical input.

### Phase 2 — Shadow decision engine
1. Add raw entry candidates and method labels without bypassing legacy `TrendFilters`.
2. Evaluate new EARLY/CONFIRMED/STRONG/REJECTED stages in parallel.
3. Write `legacy_signal`, `candidate_direction`, `signal_stage`, `proposed_signal`, `signal_executable`, `signal_block_reason`, `entry_method`, `feature_available_at`.
4. Keep `signal_decision_engine_enabled=False` and `early_entries_enabled=False`; no proposed entries reach orders.

### Phase 3 — Controlled eligibility improvements
1. Test historical Big Body baseline, Pin Bar range/close quality, engulfing strength, session-aware engulfing, and 75%/100% body-position rules **individually**.
2. Measure pattern frequency, candidate-to-signal conversion, false signals, signal delay and performance by regime.
3. Choose thresholds on training data, validate chronologically out of sample; include realistic option bid-ask, slippage, fees and taxes.

### Phase 4 — Activation and rollback
1. Enable decision engine only after shadow parity and risk checks pass; keep early entries off initially.
2. Enable confirmed/strong logic by timeframe and entry method with a rollback flag.
3. Consider EARLY execution only if its separate out-of-sample expectancy and drawdown justify it.
4. Monitor live-vs-replay differences, feature staleness, rejection distributions and risk-limit violations; rollback immediately on parity failures.

## 8. Acceptance tests and validation

**Unit tests**
- Explicit `pattern_position_atr_mult=0` disables filtering; invalid config raises.
- No pattern from invalid OHLC; no ATR-dependent executable decision with NaN/zero ATR.
- Doji, zero range, first bar, insufficient rolling history and duplicated timestamps handled.
- Engulfing ties, strict overshoot, previous-body ratio and cross-session policy tested.
- Simultaneous engulfing/big-body flags retained; primary label priority unchanged in legacy mode.
- Position threshold boundary checks at 74.99%, 75%, 100%; both EMA modes tested.
- Rejection counts equal actual removed pattern labels; independent multi-reason flags retained.
- Raw patterns remain visible when legacy filtered labels are blank.

**Integration tests**
- `EntryAssembler` pattern-free crossover/pullback/breakout/trend methods still work under legacy mode.
- Every executable signal passes closed-bar, warmup, session, chop and risk checks.
- Neutral HTF versus opposing HTF classified differently; missing HTF handled explicitly.
- No HTF/ORB/regime future data available before its completion timestamp.
- Existing `signal`, `entry_price`, `stop_loss`, `target`, `pattern`, `signal_reason` unchanged when new features disabled, except explicitly approved bug fixes.
- Replay/live agreement on identical completed bars and configuration.

**Metrics**: trade count, entry latency after crossover, precision of candidate stages, win rate, profit factor, average net expectancy, maximum drawdown, MAE/MFE, market-state breakdown, rejected-pattern counts and live/replay parity. For options, evaluate actual option execution economics, not only NIFTY spot direction.

## 9. Priority checklist

- [ ] **P0** Confirm canonical config defaults and fix zero/NaN handling.
- [ ] **P0** Validate OHLC/ATR and preserve raw patterns.
- [ ] **P0** Correct rejection accounting and feature-availability/look-ahead logic.
- [ ] **P0** Add shadow-mode candidate and final-signal separation.
- [ ] **P1** Add historical Big Body baseline and candle quality metrics.
- [ ] **P1** Add Pin Bar and Engulfing optional quality/context checks.
- [ ] **P1** Add configurable EMA 9/15 body positioning and extension evidence.
- [ ] **P1** Add EARLY/CONFIRMED/STRONG classification with hard gates.
- [ ] **P2** Evaluate each change with chronological out-of-sample tests.
- [ ] **P2** Enable only validated policies with feature flags and rollback.

## 10. Definition of done

The refactor is complete when raw pattern evidence is never lost, all rejection reasons are auditable, hard gates cannot be bypassed, legacy behavior is reproducible with new features disabled, HTF/regime/ORB data is strictly available-as-of each bar, and any enabled new entry policy has passed realistic replay and out-of-sample testing.
