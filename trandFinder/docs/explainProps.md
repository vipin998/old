# explainProps.md — Signal DataFrame Column Reference

In-depth reference for every feature column written into the `trandFinder` signal
DataFrame (`signals_<tf>.csv` exports). Each entry covers the definition, the
exact formula as implemented in the code, the possible values, where the column
is computed, and how it is consumed by the signal pipeline.

---

## Pipeline context (where these columns live)

For each timeframe, the EMA strategy runs this chain
(`src/trading_engine/strategies/ema.py`):

1. **IndicatorEngine** — `ema_fast`, `ema_slow`, slopes, `atr` on the base TF.
2. **PatternDetector** — `bullish_pattern` / `bearish_pattern`.
3. **TrendFilters** — trend masks (slope floor, EMA alignment, HTF alignment…).
4. **EntryAssembler** — entry methods (`xlong`, `plong`, `blong`, `slong`, trend engine).
5. **EntryGates** — market-state gate, session window, `chop_veto`.
6. **SignalBuilder** — final `signal` column + price/trigger/stop/target/reason.

Higher-timeframe anchors (`htf_*`, `htf2_*`) are merged in by
`src/trading_engine/execution/optimizer_tf.py` **before** the strategy runs.
Session/execution/regime features are computed by
`src/trading_engine/indicators/regime.py` (`compute_regime_features`).

---

## Quick lookup table

| Column | Type | Range / values | Computed by |
|---|---|---|---|
| `htf_trend` | int | -1, 0, +1 | `execution/optimizer.py` |
| `htf_slope` | float | degrees (or ATR units) | `execution/optimizer.py` |
| `htf_strength` | float | 0.0 – 1.0 | `execution/optimizer.py` |
| `htf2_trend` | int | -1, 0, +1 | `execution/optimizer.py` (renamed) |
| `htf2_slope` | float | degrees (or ATR units) | `execution/optimizer.py` (renamed) |
| `htf2_strength` | float | 0.0 – 1.0 | `execution/optimizer.py` (renamed) |
| `is_forming` | bool | True/False | `utils/guards.py` |
| `is_partial_session` | bool | True/False | `utils/timezone.py` |
| `ema_fast` | float | price | `strategies/indicator_engine.py` |
| `ema_slow` | float | price | `strategies/indicator_engine.py` |
| `ema_fast_slope_deg` | float | -90° – +90° | `strategies/indicator_engine.py` |
| `ema_slow_slope_deg` | float | -90° – +90° | `strategies/indicator_engine.py` |
| `is_warmup` | bool | True/False | `strategies/ema.py` |
| `bullish_pattern` | string | `""` or pattern name | `strategies/pattern_detector.py` |
| `session_mean` | float | price | `indicators/regime.py` |
| `orb_high` | float | price | `indicators/regime.py` |
| `orb_low` | float | price | `indicators/regime.py` |
| `orb_position` | float | 0.0 – 1.0 | `indicators/regime.py` |
| `exec_adx` | float | 0 – 100 | `indicators/regime.py` |
| `exec_di_plus` | float | 0 – 100 | `indicators/regime.py` |
| `exec_di_minus` | float | 0 – 100 | `indicators/regime.py` |
| `exec_di_spread` | float | -1.0 – +1.0 | `indicators/regime.py` |
| `exec_gap_atr` | float | any (ATR units) | `indicators/regime.py` |
| `session_mean_dist_atr` | float | any (ATR units) | `indicators/regime.py` |
| `regime_ema_fast` | float | price | `indicators/regime.py` |
| `regime_ema_slow` | float | price | `indicators/regime.py` |
| `regime_atr` | float | price | `indicators/regime.py` |
| `regime_adx` | float | 0 – 100 | `indicators/regime.py` |
| `regime_di_plus` | float | 0 – 100 | `indicators/regime.py` |
| `regime_di_minus` | float | 0 – 100 | `indicators/regime.py` |
| `regime_gap_atr` | float | any (ATR units) | `indicators/regime.py` |
| `regime_slope_atr` | float | any (ATR units/bar) | `indicators/regime.py` |
| `regime_di_spread` | float | -1.0 – +1.0 | `indicators/regime.py` |
| `regime_atr_ratio` | float | > 0 (1 = normal) | `indicators/regime.py` |
| `regime` | string | `TREND_UP`, `TREND_DOWN`, `RANGE`, `TRANSITION` | `indicators/regime.py` |
| `regime_dir` | int | -1, 0, +1 | `indicators/regime.py` |
| `regime_valid` | bool | True/False | `indicators/regime.py` |
| `market_state` | string | `STRONG_UPTREND`, `STRONG_DOWNTREND`, `SIDEWAYS`, `HIGH_VOLATILITY`, `TRANSITION` | `indicators/regime.py` |
| `atr_percentile` | float | 0.0 – 1.0 | `indicators/regime.py` |
| `chop_veto` | bool | True/False | `strategies/entry_gates.py` |
| `signal` | int | -1, 0, +1 | `strategies/signal_builder.py` |

---

# 1. Higher-Timeframe (HTF) anchor columns

These are computed on a **higher timeframe than the execution TF** and merged
onto every base-TF bar via `pd.merge_asof` (default direction `backward`), so
each bar carries the *last completed* HTF verdict — not a forward-looking one.
With `htf_backtest_live_parity=True` (default), all HTF columns are shifted by
`htf_lag_bars` (default 1) so the backtest sees exactly what a live feed sees.

## 1.1 `htf_trend`

- **Type / values:** `int` — `+1` (bullish), `-1` (bearish), `0` (neutral/flat).
- **Computed in:** `src/trading_engine/execution/optimizer.py` → `_compute_trend()`.

**How it is derived** — on the anchor timeframe:

1. `EMA(12)` and `EMA(26)` of close are computed on the anchor bars.
2. The **slope** of the fast EMA is measured (see `htf_slope`).
3. In `degrees` mode (default, `mtf_slope_mode="degrees"`):
   - slope ≥ `+25°` (`ms`, the `mtf_slope_min_deg`-style threshold) → `+1`
   - slope ≤ `-25°` → `-1`
   - otherwise → `0`
4. In `atr` mode (`mtf_slope_mode="atr"`): slope is `ema_fast.diff() / ATR(14)`,
   and the trend threshold is `mtf_slope_atr_min` (default `0.10`). This mode is
   scale-independent — a 1-point move at a 25,000 index level is meaningless in
   degrees, so ATR units are used instead.

**Anchor mapping** (which HTF feeds which execution TF):

| Execution TF | Primary anchor (`htf_*`) | Secondary anchor (`htf2_*`) |
|---|---|---|
| 1min – 10min | 15min (newer presets may use 5min) | 1h |
| 15min / 30min | 1h | 1d |
| 1h | today's intraday bias from 1h bars | — |
| 4h / 1d | 1d trend (last 5 days) | — |

For the 1h target, `htf_trend` is a **"today bias"**: bull/bear candles of
today's 1h bars are counted (last, possibly incomplete bar excluded) and the
majority direction becomes the bias for the whole day; `htf_strength` is the
proportion of that majority.

**Role in the pipeline:**

- `strategies/trend_filters.py` — with `require_htf_alignment=True`: longs only
  allowed when `htf_trend == 1`, shorts only when `htf_trend == -1`.
- `strategies/exit_planner.py` — alignment source for trend exits when the
  regime engine is unavailable.
- SignalController scoring (`docs/SignalController.md`): 25 points when
  `htf_trend` and `htf2_trend` agree, 12 if only one is aligned, 0 on conflict.

## 1.2 `htf_slope`

- **Type / values:** `float` — degrees of arc per bar in `degrees` mode
  (range roughly ±90°), or ATR units in `atr` mode.
- **Computed in:** same `_compute_trend()` as above.

**Formula:**

```python
# degrees mode
htf_slope = np.degrees(np.arctan(ema_fast.diff()))
# atr mode
htf_slope = ema_fast.diff() / atr(14)
```

This is the **magnitude of the anchor EMA's movement per bar**. Its sign drives
`htf_trend`; its absolute value tells you *how steep* the higher-timeframe trend
is, which is useful for diagnostics ("aligned but barely" vs "aligned hard").

## 1.3 `htf_strength`

- **Type / values:** `float` in `[0.0, 1.0]`. `1.0` = unanimous directional
  vote on the anchor; `0.0` = no trend at all.
- **Computed in:** same `_compute_trend()`.

**Formula** — two modes via `mtf_strength_mode`:

- `global` (default): one scalar for the entire anchor range —
  `max(n_up, n_down) / n_total` where `n_up`/`n_down` are counts of anchor bars
  classified `+1`/`-1`. A constant value across all merged bars.
- `rolling`: recency-weighted per bar —
  `max(rolling_mean(htf_trend == +1), rolling_mean(htf_trend == -1))` over
  `mtf_strength_lookback_bars` (default 12) anchor bars. Captures *how
  consistently* the anchor has trended recently.

It measures **consensus**, not distance: a market that grinds up slowly with no
down bars scores 1.0, one that alternates direction scores ~0.5.

## 1.4 `htf2_trend`, `htf2_slope`, `htf2_strength`

- **Type / values:** identical semantics to the `htf_*` trio.
- **Computed in:** `src/trading_engine/execution/optimizer_tf.py` — the
  secondary anchor's `htf_trend`/`htf_slope`/`htf_strength` columns are renamed
  to `htf2_*` and merged asof onto the execution TF as a **cascade**
  (one more level up: 1h for 1min-class, 1d for 15min/30min).

These give a **two-level MTF alignment**: e.g. a 3min entry can be checked
against the 15min trend *and* the 1h trend. Agreement across levels is the
strongest directional signal; disagreement is a classic no-trade condition.

---

# 2. Bar lifecycle & data-quality flags

## 2.1 `is_forming`

- **Type / values:** `bool`. `True` = this bar is still forming; its OHLC will
  change before the bar closes.
- **Computed in:** `src/trading_engine/utils/guards.py` → `identify_forming_bars()`.

**Semantics:**

- Only relevant in **live mode**. When `live_mode=False` (backtest) or
  `live_only_closed_bars=False`, the column is all `False`.
- A bar is "forming" when `bar_start <= now_IST < bar_end` **and** the bar
  belongs to today:
  - 1-minute bars are labelled by start time → interval is `[label, label+1min)`.
  - Higher TFs from the live feed are resampled with `closed="right",
    label="right"`, so a 10min bar labelled 09:40 covers 09:31–09:40 and stays
    "forming" until its last 1-minute component closes.
- End-of-day special case: within `live_eod_early_resolve_seconds` (default 5s)
  of the 15:30 close, nothing is marked forming (the day is over anyway).

**Role:** signals must never fire on a partial bar whose OHLC will change.
`ema.py` drops forming bars before detection when `live_only_closed_bars=True`.

## 2.2 `is_partial_session`

- **Type / values:** `bool`. `True` = this bar belongs to a trading day whose
  data coverage is incomplete in the loaded range.
- **Computed in:** `src/trading_engine/utils/timezone.py` → `mark_partial_sessions()`.

**Semantics:**

- The **first day** of the range is "partial" if its first bar starts later
  than `session_open_time + partial_session_margin_minutes` (defaults
  `09:15 + 5min` → limit 09:20) — i.e. the backtest/live feed begins
  mid-session.
- The **last day** is "partial" if its last bar ends earlier than
  `session_close_time - margin` (default `15:30 - 5min` → limit 15:25) — the
  range ends mid-session.
- All bars of a partial day get `True`.

**Why it matters:** session-context indicators (ORB, `session_mean`, VWAP-style
levels) and seeded rolling calculations (ATR) are computed on incomplete data
on such days. Config `partial_session_handling` = `trim` (drop those days) /
`warn_only` (keep, warn) / `include` (keep; in this mode `ema.py` **extends
`is_warmup` through the end of the partial first day** so no signal fires until
a full session of data exists).

---

# 3. EMA core columns

## 3.1 `ema_fast` / `ema_slow`

- **Type / values:** `float` — price-level EMAs of close.
- **Computed in:** `src/trading_engine/strategies/indicator_engine.py`.

**Formula:**

```python
ema_fast = close.ewm(span=config.ema_fast_period, adjust=False).mean()  # default span 9
ema_slow = close.ewm(span=config.ema_slow_period, adjust=False).mean()  # default span 15
```

- `adjust=False` unless `ema_adjust_true=True`.
- `ema_seed_first_valid=True` (default): leading NaN closes are back-filled with
  the first valid close so the EMA series never starts from NaN and
  NaN-corruption of the whole series is impossible.

**Role:** the backbone of the trend logic — EMA alignment
(`require_ema_alignment`: fast above slow for longs), crossover entry method
(`xlong`/`xshort`), pattern position filter (see `bullish_pattern`), and the
basis of both slope columns and `exec_gap_atr`.

## 3.2 `ema_fast_slope_deg` / `ema_slow_slope_deg`

- **Type / values:** `float`, angle in **degrees**, in `(-90, +90)` per bar.
- **Computed in:** `src/trading_engine/strategies/indicator_engine.py`.

**Formula:**

```python
ema_fast_slope_deg = np.degrees(np.arctan(ema_fast.diff()))
ema_slow_slope_deg = np.degrees(np.arctan(ema_slow.diff()))
```

This is the **per-bar rate of change** of each EMA expressed as an angle.
`arctan` naturally saturates near ±90°, so extreme bars do not explode the value.

**Role:**

- Primary trend gate in `trend_filters.py`: both slopes must exceed
  `min_slope_degrees` (default 30°) — `up = slope_f >= thresh & slope_s >= thresh`.
- Per-timeframe noise multipliers: 1min×1.3, 2min×1.2, 3min×1.15, 5min×1.1 —
  sub-5min TFs require steeper slopes because their bar-to-bar EMA movement is
  noisier.
- When `slope_mode="atr"`, these degree columns are **replaced in the filter
  chain** by ATR-normalized slopes (`ema_*.diff() / atr`) compared against
  `min_slope_atr` (default 0.10) — comparable across instruments and volatility
  regimes.
- `exit_planner.py` uses `|ema_fast_slope_deg| / min_slope` (clipped at 3.0) as
  a slope-strength factor for sizing exit distances.

## 3.3 `is_warmup`

- **Type / values:** `bool`. `True` for the first `warmup_bars` bars.
- **Computed in:** `src/trading_engine/strategies/ema.py`.

**Semantics:** early bars where the indicators are still seeding (EMA/ATR have
not converged to meaningful values). `warmup_bars` is derived from
`max(ema_fast_period, ema_slow_period, atr_period)` × `nan_guard_min_warmup_mult`
(default 2). Signals are never generated during warmup. In `include` partial
-session mode the warmup window is extended through the first (partial) day.

## 3.4 `bullish_pattern`

- **Type / values:** `string` — `""` when no pattern, otherwise one of:
  `"Bullish Pin Bar"`, `"Bullish Engulfing"`, `"Bullish Big Body"`
  (priority order: pin > engulfing > big body).
- **Computed in:** `src/trading_engine/strategies/pattern_detector.py`.

**Detection formulas** (bull side; bear side is the mirror image into
`bearish_pattern`):

| Pattern | Condition |
|---|---|
| Bullish Pin Bar | bullish candle, lower wick ≥ 2× body, upper wick ≤ 0.75× body |
| Bullish Engulfing | bullish candle whose open ≤ previous close and close ≥ previous open, after a bearish candle |
| Bullish Big Body | body ≥ rolling-10 mean body × `big_body_multiplier` (default 1.5) |

**Post-detection clearing** (pattern removed, i.e. set back to `""`):

- **Position filter:** price too far from `ema_fast` —
  `close - ema_fast > pattern_position_atr_mult × atr` (default 2.0 ATR). Such
  bars are exhaustion candidates, not entries.
- **ATR floor:** `atr < min_atr_filter` clears all patterns (dead volatility).

**Role:** `entry_assembler.py` requires a non-empty `bullish_pattern` for a
long entry (`long_entry = up & (df["bullish_pattern"] != "") & allow_long`), and
the final `pattern` column on a signal row is copied from it (overridden by
"EMA Crossover"/"Pullback"/"Breakout"/"Strong Trend" labels when the entry came
from an alternative method and no candle pattern exists).

---

# 4. Session & ORB context columns

Computed in `src/trading_engine/indicators/regime.py` → `_add_session_features()`.

## 4.1 `session_mean`

- **Type / values:** `float` — price.
- **Formula:** per calendar day, the **expanding (running) mean of the typical
  price**:

```python
typical = (high + low + close) / 3
session_mean = typical.groupby(day).transform(lambda s: s.expanding().mean())
```

- Resets every trading day and grows through the session: early bars track
  price closely, by the close it approximates the day's typical-price average.

**Role:** the session's running "fair value" reference. Combined with ATR in
`session_mean_dist_atr` to measure how far price has run from the day's mean.

## 4.2 `orb_high` / `orb_low`

- **Type / values:** `float` — price. `NaN` if the ORB window produced no bars.
- **Formula:** per day, the max `high` / min `low` of bars in the opening range
  window `[orb_start_time, orb_end_time)` — defaults **09:15 → 09:30** (IST).
  The values are broadcast to every bar of that trading day.

These are the classic **Opening Range Breakout** reference levels.

**Role:** `entry_assembler.py` breakout logic — e.g. a breakout long requires
`previous close <= orb_high` **and** `close > orb_high` (price crossing above
the opening range high on the current bar).

## 4.3 `orb_position`

- **Type / values:** `float` in `[0.0, 1.0]`. `NaN` when the ORB range is zero
  or undefined.
- **Formula:**

```python
orb_range = orb_high - orb_low
orb_position = clip((close - orb_low) / orb_range, 0.0, 1.0)
```

- `1.0` = price at the top of the opening range, `0.0` = at the bottom,
  `0.5` = mid-range. Values saturate (clip) outside the range.

**Role:** a normalized "where is price inside the opening range" locator used
for diagnostics and for condition logic that needs position-in-range instead of
raw price.

---

# 5. Execution-timeframe ADX / DI columns

Computed in `src/trading_engine/indicators/regime.py` →
`_add_execution_features()`, on the **base (execution) timeframe**, with a
Wilder-style ADX implementation.

## 5.1 `exec_adx`

- **Type / values:** `float` in `[0, 100]`.
- **Formula:** standard ADX with period `regime_exec_adx_period` (default 14):

```python
tr  = max(high-low, |high-prev_close|, |low-prev_close|)
atr = tr.ewm(alpha=1/14, adjust=False).mean()
+DM = max(high-prev_high, 0) if up_move > down_move else 0   # and up_move > 0
-DM = max(prev_low-low, 0) if down_move > up_move else 0     # and down_move > 0
+DI = 100 * ewm(+DM) / atr
-DI = 100 * ewm(-DM) / atr
DX  = 100 * |+DI - -DI| / (+DI + -DI)
exec_adx = ewm(DX)
```

ADX measures **trend strength regardless of direction**: high ADX = directional
market; low ADX = ranging/chop.

## 5.2 `exec_di_plus` / `exec_di_minus`

- **Type / values:** `float` in `[0, 100]`.
- **Formula:** the smoothed +DI and −DI series from the ADX calculation above.
  `exec_di_plus` dominates in uptrends, `exec_di_minus` in downtrends.

## 5.3 `exec_di_spread`

- **Type / values:** `float` in `[-1.0, +1.0]`.
- **Formula:**

```python
exec_di_spread = (+DI - -DI) / (+DI + -DI)
```

- `+1.0` = pure up pressure, `-1.0` = pure down pressure, `0.0` = perfectly
  balanced directional pressure. This is the signed, normalized version of the
  DI relationship (the sign the ADX hides).

## 5.4 `exec_gap_atr`

- **Type / values:** `float` — measured in ATR units (can be negative).
- **Formula:**

```python
exec_gap_atr = (ema_fast - ema_slow) / atr(14)
```

- Positive = fast EMA above slow EMA, normalized by volatility. `+1.0` means
  the EMA pair is separated by a full ATR — a strong, volatility-adjusted
  directional gap.

## 5.5 `session_mean_dist_atr`

- **Type / values:** `float` — ATR units (can be negative).
- **Formula:**

```python
session_mean_dist_atr = (close - session_mean) / atr
```

- How far price is above/below the day's running typical-price mean, expressed
  in ATRs. `+2.0` = price is 2 ATRs above the session mean — "extended" from the
  day's fair value; useful for mean-reversion risk and take-profit logic.

---

# 6. Regime engine columns

Computed in `src/trading_engine/indicators/regime.py` → `_classify_regime()`,
on the **regime timeframe** (`regime_tf`, default `5min`). When the execution
TF is ≥ the regime TF, the base bars are used directly; otherwise bars are
resampled to the regime TF and the features merged back with
`pd.merge_asof(direction=mtf_merge_asof_direction)` — plus an optional
`regime_lag_bars` shift for live parity.

## 6.1 `regime_ema_fast` / `regime_ema_slow`

- **Type / values:** `float` — price.
- **Formula:** `ewm(span=regime_ema_fast)` (default **5**) and
  `ewm(span=regime_ema_slow)` (default **13**) of close on the regime TF.

A shorter, faster EMA pair than the execution TF — tuned to capture the market
*regime*, not the entry.

## 6.2 `regime_atr`

- **Type / values:** `float` — price.
- **Formula:** ATR(14) (same Wilder smoothing as §5.1) on the regime TF.
  The volatility normalizer for the whole regime engine.

## 6.3 `regime_adx`

- **Type / values:** `float` in `[0, 100]`.
- **Formula:** ADX(14) on the regime TF. Thresholded at
  `regime_adx_trend_min` (default **22**) to confirm a trend and
  `regime_adx_chop_max` (default **18**) to confirm a range.

## 6.4 `regime_di_plus` / `regime_di_minus`

- **Type / values:** `float` in `[0, 100]`.
- **Formula:** +DI / −DI on the regime TF. Feed the spread below.

## 6.5 `regime_gap_atr`

- **Type / values:** `float` — ATR units (signed).
- **Formula:**

```python
regime_gap_atr = (regime_ema_fast - regime_ema_slow) / regime_atr
```

- The regime-level EMA separation in ATR units. Thresholds:
  `regime_gap_atr_trend` (default **0.20**) to confirm a trend and
  `regime_gap_atr_chop` (default **0.15**) — a gap below this means the EMAs
  are too close to call a direction.

## 6.6 `regime_slope_atr`

- **Type / values:** `float` — ATR units per bar (signed).
- **Formula:**

```python
regime_slope_atr = regime_ema_fast.diff() / regime_atr
```

- The **scale-independent slope** of the fast regime EMA: how much the EMA moved
  this bar relative to current volatility. Comparable across instruments and
  price levels (unlike degree slopes).

## 6.7 `regime_di_spread`

- **Type / values:** `float` in `[-1.0, +1.0]`.
- **Formula:**

```python
regime_di_spread = (regime_di_plus - regime_di_minus) / (regime_di_plus + regime_di_minus)
```

- Thresholded at `regime_di_spread_min` (default **0.05**): the directional
  pressure must be at least slightly lopsided to count as a trend.

## 6.8 `regime_atr_ratio`

- **Type / values:** `float` > 0. `1.0` = ATR at its recent average.
- **Formula:**

```python
regime_atr_ratio = atr / rolling_mean(atr, 20, min_periods=5)
```

- **Volatility expansion/contraction meter:** `> 1` = volatility expanding
  (breakout regime), `< 1` = volatility contracting (compression). A leading
  indicator of regime change when it diverges sharply from 1.

## 6.9 `regime`

- **Type / values:** categorical string — `TREND_UP`, `TREND_DOWN`, `RANGE`,
  `TRANSITION`.
- **Classification rules** (first match wins via `np.select`):

| Regime | Conditions |
|---|---|
| `TREND_UP` | `adx >= 22` **and** `gap_atr >= 0.20` **and** `di_spread >= 0.05` |
| `TREND_DOWN` | `adx >= 22` **and** `gap_atr <= -0.20` **and** `di_spread <= -0.05` |
| `RANGE` | `adx < 18` **and** `|gap_atr| < 0.15` |
| `TRANSITION` | everything else (conflicting or weak evidence) |

The thresholds come from `regime_adx_trend_min`, `regime_adx_chop_max`,
`regime_gap_atr_trend`, `regime_gap_atr_chop`, `regime_di_spread_min`.

## 6.10 `regime_dir`

- **Type / values:** `int` — `+1`, `-1`, `0`.
- **Formula:**

```python
regime_dir = +1 if TREND_UP else -1 if TREND_DOWN
             else +1 if gap_atr >= 0.20 else -1 if gap_atr <= -0.20 else 0
```

- The **numeric direction** of the regime. Even in `TRANSITION`/`RANGE` the
  EMA gap's sign can provide a lean (`+1`/`-1`), otherwise `0`. Convenient for
  vectorized arithmetic (e.g. multiplying position signs) vs the string
  `regime`.

## 6.11 `regime_valid`

- **Type / values:** `bool`.
- **Formula:** `True` when `adx`, `gap_atr`, `di_spread`, and `atr` are all
  non-NaN **and** the bar index ≥ `adx_period` (14) — i.e. the regime metrics
  have enough history to be trusted.

- `False` in the early warm-up and whenever regime data is missing. Consumers
  treat invalid regime data as "no evidence" (falls back to `TRANSITION`).

## 6.12 `market_state`

- **Type / values:** categorical string, five states:
  `HIGH_VOLATILITY`, `STRONG_UPTREND`, `STRONG_DOWNTREND`, `SIDEWAYS`,
  `TRANSITION`.
- **Rules** (precedence order):

| State | Condition |
|---|---|
| `HIGH_VOLATILITY` | `atr_percentile >= 0.8` (volatility spike overrides everything) |
| `STRONG_UPTREND` | `regime_valid` **and** `regime == "TREND_UP"` |
| `STRONG_DOWNTREND` | `regime_valid` **and** `regime == "TREND_DOWN"` |
| `SIDEWAYS` | `regime == "RANGE"` |
| `TRANSITION` | everything else → WAIT (conflicting evidence) |

**Gate semantics** (`entry_gates.py`, when `market_state_gate.enabled=True`):

- `TRANSITION` → suppress **all** new entries (wait for clarity).
- `SIDEWAYS` → suppress **trend-following** entries (strong-trend method and
  trend engine) only; candle-pattern scalps remain allowed.
- `HIGH_VOLATILITY` → logged only; risk handled downstream via
  `volatility_sl_adjust` / position-size multipliers.
- `STRONG_UPTREND` / `STRONG_DOWNTREND` → trend-following allowed.

## 6.13 `atr_percentile`

- **Type / values:** `float` in `[0.0, 1.0]`.
- **Formula:**

```python
atr_percentile = atr.rolling(120, min_periods=30).rank(pct=True).fillna(0.5)
```

- Where the current ATR ranks within its last 120-bar window (30 bars minimum).
  `0.9` = today is in the top decile of recent volatility; leading NaNs are
  filled with `0.5` (neutral).

**Role:** (a) the `HIGH_VOLATILITY` trigger for `market_state`; (b) in
`exit_planner.py` it interpolates the ATR stop/target multiplier between
`min_mult` and `max_mult` — wider stops in volatile conditions, tighter in calm
ones.

---

# 7. Risk / execution gates

## 7.1 `chop_veto`

- **Type / values:** `bool`. `True` = this bar is vetoed for **new entries**
  because the market is chopping/whipsawing.
- **Computed in:** `src/trading_engine/strategies/entry_gates.py`
  (rolling-chop veto section). Only populated when
  `live_chop_veto_max_chop > 0` (default `0.0` = disabled; the aggressive
  presets use `5.0`).

**Formula:**

```python
roll_sum  = rolling_sum(|close.diff()|, window)          # path length
roll_rng  = rolling_max(high, window) - rolling_min(low, window)  # net range
chop_ratio = roll_sum / roll_rng
chop_veto = chop_ratio > live_chop_veto_max_chop         # window default 60
```

- A trending market moves ~1 unit of path per unit of range (ratio ≈ 1). A
  whipsaw market retraces constantly, so path length is a multiple of the net
  range (ratio 5–10+). Exceeding `live_chop_veto_max_chop` marks the bar
  vetoed.
- **Scope:** suppresses **new entries only** — open positions keep running and
  exits still fire. This is the live early-warning for "stop opening new option
  legs when the market whipsaws". Works identically in live and replay, and the
  column exists so every vetoed bar is auditable.

---

# 8. Output column

## 8.1 `signal`

- **Type / values:** `int` — `+1` (long entry), `-1` (short entry), `0`
  (no trade).
- **Computed in:** `src/trading_engine/strategies/signal_builder.py`.

**Semantics:** the final, post-suppression trade decision for the bar. It is
initialized to `0` for every bar, set to `+1`/`-1` where the entry masks
survive all gates, and reset to `0` whenever a suppression stage fires.

**What happens on a signal row** (columns written alongside):

- `entry_price` = close; `entry_trigger` = high for longs / low for shorts.
- `pattern` = the candle pattern name, or the alternative-method label
  (`EMA Crossover`, `Pullback`, `Breakout`, `Strong Trend`).
- `entry_engine` = `scalp` or `trend` (trend-engine entries get trend trailing
  and regime exits in the backtester).
- `signal_reason` = composite `DIRECTION:ENGINE:TRIGGER`, e.g.
  `BUY:scalp:Bullish Engulfing` — fully auditable.
- `stop_loss`, `target`, and optional `target_level_N` tiers.

**Suppression stages that can reset `signal` to `0` after it was set:**

1. **Pattern blocklist** (`blocked_patterns`) — kills named patterns regardless
   of entry method.
2. **Opening-bell window** — no entries before `opening_bell_end`
   (default 09:30 IST; env-overridable `LIVE_OPENING_BELL_END`).
3. **Cooldown** — with `cooldown_enabled`, signals in the same direction
   firing within `cooldown_bars` (default 2, per-TF override available) of the
   previous one are blanked.
4. (Upstream) `EntryGates` — market-state gate, session entry window, and the
   `chop_veto` — these prevent the entry mask from ever reaching the builder.

---

# Appendix: group summary

| Group | Columns | Question answered |
|---|---|---|
| HTF anchor | `htf_trend`, `htf_slope`, `htf_strength`, `htf2_*` | Is the bigger picture bullish/bearish, how steep, how unanimous? |
| Data quality | `is_forming`, `is_partial_session` | Is this bar/day trustworthy for a decision? |
| Trend core | `ema_fast`, `ema_slow`, `ema_*_slope_deg`, `is_warmup`, `bullish_pattern` | Is there a fresh, patterned, aligned trend move right now? |
| Session context | `session_mean`, `orb_high`, `orb_low`, `orb_position`, `session_mean_dist_atr` | Where is price relative to today's fair value and opening range? |
| Execution ADX | `exec_adx`, `exec_di_plus`, `exec_di_minus`, `exec_di_spread`, `exec_gap_atr` | How strong and which way is the directional pressure at execution scale? |
| Regime engine | `regime_*` (15 cols), `regime`, `regime_dir`, `regime_valid`, `market_state`, `atr_percentile` | What macro regime are we in — trend, range, transition, or volatility spike? |
| Execution gate | `chop_veto` | Is it too choppy to open new positions? |
| Output | `signal` | Final trade decision: long / short / stand aside. |
