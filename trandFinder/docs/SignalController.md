# SignalController — Market-State Gating & Signal Quality Design

Cross-check of the five-state regime design (2.1) against the current
EMA 9/15 live engine, plus the implementation plan for the gaps.

Status: **~80% of the proposal already exists under different names.**
Three pieces are genuinely new: Choppiness Index, ATR-normalized slope,
and the per-signal quality score.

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

1. **Slope normalization** (`slope_mode = angle|atr`) — ema.py/TrendFilters
   + config field + funnel stage diag. Backtest both modes before defaulting
   to ATR.
2. **Five-state `market_state` column** — regime.py + EntryGates action
   rules (TRANSITION = WAIT; HIGH_VOLATILITY risk rules).
3. **Choppiness Index(14)** — add to `compute_regime_features` (standard CI
   formula), use ≥61.8 as an extra SIDEWAYS confirmation alongside ADX.
4. **Signal quality score** — SignalBuilder column + DEBUG log, then a
   gating threshold after backtest validation.
5. **Calibration harness** — reuse the regression fixture to compare
   signal sets with each change ON/OFF (the existing `KNOWN_SIGNAL_DRIFT`
   mechanism pins behavior; extend it per experiment).

All changes are additive and env-gated (`LIVE_*` knobs), preserving the
byte-for-byte backtest contract until each piece is validated.
