# SignalController — Market-State Gating & Signal Quality Design

Cross-check of the five-state regime design (2.1) against the current
EMA 9/15 live engine, plus the implementation plan for the gaps.

Status: **implemented behind default-off flags (shadow first)** per
`docs/improvment_implimentation.md` Phases 0–4. The five-state `market_state`
column, ORB as-of availability, typed zero-semantics config getters, raw
pattern evidence/rejection reasons, `RawCandidateExtractor`,
`SignalDecisionEngine` (stage classification + arbitration + diagnostics),
candidate JSONL audit and the Phase 4 method-specific quality filters now
exist. Legacy behaviour remains the default (`signal_decision_engine_enabled=False`,
`pattern_quality_filters_enabled=False`, `raw_candidates_enabled=False`), and
the checkable legacy CSV contract is pinned by the regression suite.

---

## 1. Verdict summary

| Proposed component | Exists in our system as | Status |
|---|---|---|
| 5-state regime classifier | `regime` column: `TREND_UP` / `TREND_DOWN` / `RANGE` (+ invalid warmup) | ✅ 3 of 5 states |
| ADX(14), <18 sideways / >25 trending | `regime_adx`: <18 chop, ≥22 trend (`regime_adx_chop_max=18`, `regime_adx_trend_min=22`) | ✅ (thresholds 18/22 ≈ yours) |
| EMA 9/21 alignment | EMA 9/15 (`ema_fast`/`ema_slow`) — periods are config | ✅ |
| EMA separation / ATR | `regime_gap_atr` (normalized EMA separation) | ✅ |
| Slope consistency (3 of 5 bars) | `min_trend_bars` — N consecutive slope bars | ✅ |
| Choppiness Index(14) | **Missing** — substitute: rolling chop ratio (`live_chop_veto`) | ❌ new |
| ATR(14) percentile | `atr.rank(pct=True)` in dynamic targets | ✅ |
| VWAP context | `session_mean` (anchored session mean = VWAP proxy) | ✅ |
| 5min primary / 15min confirmation | Live MTF anchors: `mtf_anchor_1m_primary="5min"`, `secondary="15min"` | ✅ exact match |
| Slope threshold ±6.5° | Angle in degrees (see §2) — **needs ATR normalization** | ⚠️ valid critique |
| BUY decision cascade | Funnel pipeline (see §4) | ✅ |
| Signal quality score | Stability `raw_score` exists but ranks **presets**, not **signals** | ❌ new |

---

## 2. The slope question — what ±6.50 actually means

Our slope is computed as:

```python
ema_fast_slope_deg = degrees(arctan(ema_fast.diff()))
```

- x-axis = 1 bar, y-axis = **price points** → the result is an **angle in
  degrees** of the EMA line vs. the horizontal, per bar.
- `min_slope` base is 5.0° from the answers file; the 1min multiplier (×1.3)
  makes it **6.5°**.
- `tan(6.5°) ≈ 0.114` → at NIFTY ≈ 25,000 the threshold means the fast EMA
  must move **~0.11 points per bar**. Against an ATR of 10–20 points that is
  ~1% of ATR — i.e. the angle is **price-scale-dependent** and not comparable
  across instruments or volatility regimes.

**This is a real defect of the current measure, exactly as your review says.**

### Proposed fix: ATR-normalized slope

```python
slope_atr = ema_fast.diff() / atr      # dimensionless, per-bar
```

- `|slope_atr| >= 0.10` ≈ the current 6.5° sensitivity on NIFTY (calibration
  point), but now stable across instruments and regimes.
- Keep the angle version for backward compatibility behind a config flag:
  `slope_mode = "angle" | "atr"` (default `"angle"` until backtested).
- The exit side already normalizes partially: dynamic targets use
  `slope_strength = |slope| / min_slope` — the same idea, ratio form.

---

## 3. Five-state mapping

| Proposed state | Definition | Our implementation | Gap |
|---|---|---|---|
| STRONG_UPTREND | bullish momentum | `regime == "TREND_UP"` and/or `htf_trend == 1` | — |
| STRONG_DOWNTREND | bearish momentum | `regime == "TREND_DOWN"` and/or `htf_trend == -1` | — |
| SIDEWAYS | low directional movement | `regime == "RANGE"` (ADX < 18 + gap < chop) | — |
| TRANSITION | conflicting evidence | `htf_trend == 0` (neutral) or `regime_valid == False` | label + gate it explicitly |
| HIGH_VOLATILITY | abnormal movement | ATR percentile ≥ 0.8 (rank over lookback) | new flag |

**Recommended implementation** — a `market_state` column added in
`compute_regime_features` (or EntryGates), derived from existing columns:

```python
state = HIGH_VOLATILITY  if atr_pctl >= 0.8
      | STRONG_UP/DOWN   if regime_valid and regime_dir == ±1
      | SIDEWAYS         if regime == "RANGE"
      | TRANSITION       otherwise
```

Then EntryGates applies the proposed action rules:
- SIDEWAYS / TRANSITION → suppress trend-following entries (scalps stay
  allowed only via `regime_scalp_only_in_range`)
- HIGH_VOLATILITY → apply separate risk rules (wider SL via
  `volatility_sl_adjust`, smaller size via `size_multiplier`)

### 3.1 `signal_stage` vs five-state `market_state` (shadow first)

`market_state` and `signal_stage` are **different axes** and must not be
mapped one-to-one:

- `market_state` (regime.py) is a per-bar **market regime** label:
  `HIGH_VOLATILITY`, `STRONG_UPTREND`, `STRONG_DOWNTREND`, `SIDEWAYS`,
  `TRANSITION`. It is computed once in `compute_regime_features` from ATR
  percentile, ADX/gap, and `regime_valid`/`regime_dir`.
- `signal_stage` (`SignalDecisionEngine`, `signal_decision_engine_enabled=True`)
  is a per-candidate **setup-quality classification** over completed-bar
  evidence only: `EARLY`, `CONFIRMED`, `STRONG`, `REJECTED`, `NO_SIGNAL`, plus
  `NOT_SELECTED` for eligible arbitration losers. It is written to diagnostic
  dataframe columns only when the flag is enabled; the final legacy `signal`
  column is never modified by the engine.
- Classification thresholds are config keys reconciled with the chop veto:
  `stage_early_adx_min=15`, `stage_confirmed_adx_min=22`,
  `stage_strong_adx_min=25`. An ADX-17 EARLY bar is therefore classified
  `EARLY` but **not executable** while the hard chop veto is active (default
  `chop_veto_enabled=True`, `regime_exec_adx_chop_max=20`); an active chop
  veto caps `CONFIRMED`/`STRONG` to `EARLY` while still forcing
  `signal_executable=False`.
- `CONFIRMED` requires execution alignment + primary HTF alignment + valid
  aligned regime + a non-TRANSITION/SIDEWAYS market state + no chop veto;
  `STRONG` additionally requires secondary HTF alignment and
  `exec_adx >= stage_strong_adx_min`.
- Hard vetoes — `INVALID_OHLC`, `ATR_INVALID`, `FORMING_BAR`,
  `PARTIAL_SESSION`, `WARMUP`, `CHOP_VETO`, `SESSION_WINDOW`, `OPENING_BELL`,
  `LUNCH_BLOCK`, `SCALP_ONLY_RANGE`, `REGIME_REQUIRE_VALID`,
  directional `REGIME_ROUTER`, `RISK_VETO`, candidate-specific
  `DIRECTION_DISABLED` / `BLOCKED_PATTERN` / market-state gates, and
  `COOLDOWN` — always force `signal_executable=False` and `proposed_signal=0`,
  **including EARLY**. EARLY execution additionally requires the separately
  approved `early_entries_enabled=True` (schema cross-rule: requires
  `section18_early_entry=True`).
- Arbitration is deterministic (`(method_priority, candidate_id)` from
  `candidate_method_priority`, preferring executable candidates when any
  exist); at most one directional entry is emitted per instrument/bar and
  non-selected eligible candidates retain `NOT_SELECTED` evidence in the
  candidate audit JSONL (21 exact fields, deterministic `CAND-` ids).

### 3.2 Stage vs `early_entry_state` lifecycle (independent)

`early_entry_state` is owned by the existing `EarlyEntryStateMachine`
(`strategies/early_entry.py`): `WATCH → READY → TRIGGERED → CONFIRMED`, with
terminal `REJECTED` / `EXPIRED`. **`STRONG` is deliberately not added to that
enum.** Event transitions and deterministic `EE-` identities stay event-driven;
`signal_stage` is per-bar quality and is joined post-hoc onto candidate audit
rows by timestamp (`join_early_entry_state`). Combinations such as
`TRIGGERED + EARLY` and `CONFIRMED + STRONG` are allowed and tested, not
errors. Forming-bar previews may emit provisional `TRIGGERED` evidence but can
never produce a confirmed executable entry (`completed_candle=False` never
executes).

### 3.3 Phase 4 eligibility quality filters (default off)

`pattern_quality_filters_enabled=False` by default; each filter has its own
default-off flag and only applies to its relevant method/label:

- `big_body_historical_baseline_enabled` — `body / shift(1).rolling(big_body_lookback, min_periods=big_body_min_history).mean()` against `big_body_multiplier`.
- `big_body_close_location_enabled` — close location `[bull_close_location_min, bear_close_location_max]` and optional `big_body_body_atr_min`.
- `pin_bar_quality_enabled` / `pin_bar_wick_quality_enabled` — range/ATR floor (`min_range_atr_mult`, 0 disables) and optional wick fractions.
- `engulfing_quality_enabled` — `engulf_min_body_ratio`, optional `engulf_strict`, and v2 `engulfing_same_session_only`.
- `body_position_enabled` — `buy_body_above_ema_pct` / `sell_body_below_ema_pct` with `body_position_ema_mode` in `FAST_ONLY|SLOW_ONLY|BOTH_EMAS|EITHER_EMA`; pullback and trend-engine candidates are exempt.
- `ema_extension_evidence_enabled` — ATR-normalized close/body-low/body-high extension evidence (new path only; pullback/trend-engine exempt).

---

## 4. BUY decision cascade — mapped to our pipeline

Your example maps 1:1 onto the funnel stages:

| Your check | Ours | Order |
|---|---|---|
| 15min trend = BULLISH | `htf2_trend == 1` (secondary anchor) | gate 1 |
| 5min regime = TRENDING | `regime_dir == 1` (primary anchor) | gate 2 |
| 5min EMA alignment | `up` mask (slope + `require_ema_alignment`) | gate 3 |
| 1min pattern = BULLISH ENGULFING | `bullish_pattern` | gate 4 |
| 1min volume = VALID | volume filter (index-relaxed) | gate 5 |
| R/R = ACCEPTABLE | `validation_rules` ratio clamp | exit side |

Your rejection example (HTF conflict + sideways) is exactly what
`require_htf_alignment` + the regime router + chop veto already do — those
three are now **ON by default in live** (`LIVE_HTF_ALIGNMENT=1`,
regime router, chop veto 5.0).

---

## 5. Signal quality score (new)

For signals that pass the hard gates, compute a weighted per-signal score
from columns that already exist — log it and store it as a `signal_score`
column (informational first; gate later if desired).

| Component | Weight | Source column | Score rule |
|---|---|---|---|
| HTF alignment | 25 | `htf_trend`, `htf2_trend` | 25 if both agree, 12 if one, 0 if conflict |
| Trend strength | 20 | `exec_adx` (or `regime_adx`) | 20 × min(adx/30, 1) |
| EMA momentum | 15 | `slope_atr` (new) or `slope/min_slope` | 15 × min(strength, 1) |
| Volume confirmation | 15 | `volume / (sma × mult)` | 15 × min(ratio/2, 1) |
| Pattern quality | 10 | `pattern` | 10 engulfing / 7 big body / 5 pin bar / 4 alt |
| Market structure | 10 | price vs `ema_fast` + `session_mean` | 10 if with trend + above mean |
| Volatility suitability | 5 | ATR percentile | 5 if pctl in 0.3–0.8, else 2 |

Total 0–100. **Initial use:** log + CSV column only; threshold gating (e.g.
`signal_score >= 60`) only after backtesting the distribution.

Implementation point: SignalBuilder (after labeling, before suppression) —
it has every column and mask needed.

---

## 6. Implementation roadmap

1. **Slope normalization** (`slope_mode = angle|atr`) — remaining gap:
   angle slope is unchanged; `slope_acceleration_lookback` zero-semantics and
   typed config reads were migrated in Phase 1. Backtest both modes before
   defaulting to ATR.
2. **Five-state `market_state` column** — implemented in
   `indicators/regime.py::compute_regime_features`; EntryGates action rules
   remain config-gated (`market_state_gate.enabled`, default off).
3. **Choppiness Index(14)** — remaining gap; rolling chop veto exists and is
   wired as a hard veto in `EntryAssembler`/`EntryGates` and mirrored by
   `SignalDecisionEngine` (`CHOP_VETO`).
4. **Signal quality score** — replaced for now by `signal_stage`
   (`SignalDecisionEngine`) + candidate audit JSONL; a calibrated numeric
   score threshold remains future work after shadow review.
5. **Calibration harness** — shadow comparison (`ShadowModeComparator`) and
   candidate audit JSONL are wired alongside the legacy path; Phase 0 fixture
   regression and Phase 5 activation matrix govern any default-on flip.

All changes are additive and flag/env-gated, preserving the byte-for-byte
legacy backtest contract until each piece is validated. Rollback = flag off
(`signal_decision_engine_enabled`, `raw_candidates_enabled`,
`pattern_quality_filters_enabled`, per-filter flags) + restore the Phase 0
snapshot; re-run `tests/regression/test_live_session_equivalence.py`.
