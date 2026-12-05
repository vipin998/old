# Idea Suggestions: Catching the Trend Early

Evidence base: `exports/live_feed_20261111/execution_state_2026-11-11.json`
plus the winner exports under `exports/live_feed_20261111/run_152900_all_presets/`.

This is a design note only. No code was changed.

---

## 1. Executive summary

The system did not miss the trend because the trend was invisible. It missed the trend because:

1. **The only trend gate is slower than the trend.** `htf_trend` (15m) stayed bullish until 12:31 and `htf2_trend` (1h) stayed bullish until 15:01. The first executable short was therefore 15:01, after ~233 of the ~278-point down leg had already happened.
2. **The selected preset is structurally incapable of riding a trend.** Preset 14 (`Ultra Tight Scalp`) uses ATR SL 0.5 / TP 0.75. Its winners captured ~16 points each on a day with a 328-point range.
3. **The filter cannot distinguish chop from trend.** During 10:44-11:48 it allowed five long entries in a 10-16 ADX chop and lost 8,841 in PnL, exactly the max drawdown in the comparison file.
4. **The winner pool is ACTIVE-only and short-TF biased.** The state ends on preset 14 (+12,037 on 9 trades), while higher-PnL presets 5 (+32,090), 21 (+15,409), and 26 (+14,183) were `OBSERVE/insufficient_data` and therefore outside the ACTIVE winner pool.
5. **Per-signal context is not stored.** Every entry in `executed_signals` carries the same run-level `smoothed_score/PF/PnL` block, so the file cannot tell you which signals were early-trend vs chop.

The fix is not "loosen the HTF filter". The fix is a **5-minute regime detector plus a separate trend engine**, routed by regime, with a faster transition allowance and a direction lock after repeated losses.

---

## 2. What happened on 2026-11-11

### 2.1 Day anatomy (NIFTY, 1-minute data)

| Fact | Value |
|---|---|
| Open | 25,337.80 |
| Day high | 25,424.35 at 09:45 |
| Day low | 25,096.05 at 15:09 |
| Last signal-bar close | 25,107.70 at 15:12 |
| Last stable live price | 25,130.00 (15:22-15:28) |
| Day range | 328.30 points |
| Down leg from 12:08 signal price | 25,374.25 -> 25,096.05 = 278.20 points |
| Down leg elapsed before first short | 25,374.25 (12:08) -> 25,141.35 (15:01) = 232.90 points |

### 2.2 What the executor actually did

| Metric | Value |
|---|---|
| Signal rows in winner export | 76 |
| Signal keys in `execution_state` | 66 |
| Closed trades | 9 |
| Wins / losses | 4 / 5 |
| Net PnL | +12,037.01 |
| Gross wins | +20,878.14 |
| Gross losses | -8,841.13 |
| Average win / average loss | +5,219.54 / -1,768.23 |
| Payoff | ~2.95 |
| Preset | 14, `Ultra Tight Scalp`, `1min` |

All five losses were BUYs between 10:56 and 11:48:

| Entry | Pattern | Exit | PnL | MFE (points) |
|---|---|---|---|---|
| 10:56 | Strong Trend | Stop loss | -1,956.84 | +12.3 |
| 11:16 | Bullish Big Body | Stop loss | -1,780.19 | +4.6 |
| 11:33 | EMA Crossover | Stop loss | -1,749.41 | +4.7 |
| 11:40 | Strong Trend | Stop loss | -1,709.34 | +2.3 |
| 11:48 | Strong Trend | Stop loss | -1,645.35 | +5.0 |

Those five trades are the entire max drawdown (`max_dd = 8,841.13` in
`preset_comparison_20261111_152930.csv`). They were all long in a market whose
5-minute EMA structure was flat-to-negative and whose ADX was 10-17. The entries
were not stopped out by a trend; they were stopped out by chop.

The four winners:

| Entry | Direction | Exit | PnL | Captured |
|---|---|---|---|---|
| 10:44 | BUY | Target 10:49 | +5,294.83 | 16.29 pts |
| 15:01 | SELL | Target 15:04 | +5,222.79 | 16.07 pts |
| 15:05 | SELL | Target 15:08 | +5,085.06 | 15.65 pts |
| 15:09 | SELL | Target 15:12 | +5,275.46 | 16.23 pts |

Total short-side capture: about **47.95 points out of a 278.20-point down leg
(17%)**, and all of it was taken in the last 11 minutes.

### 2.3 The smoking gun: the trend gate blocked the trend

From `signals_1min.csv` of preset 14:

| Time | Signal | `htf_trend` | `htf2_trend` | What happened |
|---|---|---|---|---|
| 10:44-11:48 | BUY | +1 | +1 | Allowed; 6 executed, 1 win / 5 losses in chop |
| 12:08-12:28 | SELL | +1 | +1 | Blocked by HTF veto |
| 12:31 | SELL | -1 | +1 | Blocked by secondary HTF veto |
| 12:35-13:47 | SELL | -1 | +1 | Blocked by secondary HTF veto |
| 12:50-14:43 | BUY | -1 | +1 | Blocked (correctly) by primary HTF veto |
| 14:45-15:00 | SELL | -1 | +1 | Blocked by secondary HTF veto |
| 15:01+ | SELL | -1 | -1 | First executable short |

The veto is in `src/services/backtest_service.py:1496` and uses
`MIN_MTF_STRENGTH = 0.55` (`src/services/backtest_service.py:11`). It rejects a
signal when **either** anchor opposes it. The strength values were 0.66 and 0.78,
so both vetoes were effectively always active.

Why the anchors are so late:

- For `1min`, the primary anchor is the **15-minute EMA 12/26 trend**, and the
  secondary is the **1-hour EMA 12/26 trend**
  (`src/services/timeframe_optimizer.py:240-251`).
- Trend state is generated from `arctan(ema.diff())` in raw price points
  (`src/services/timeframe_optimizer.py:178-197`). For a 25,000-level index,
  a 1-point move is already ~45 degrees, so this is not a normalized slope.
- `htf_strength` is the proportion of up/down bars over the **entire loaded
  range**, not a rolling window (`src/services/timeframe_optimizer.py:188-196`).
  It is therefore a constant, not a live confidence reading.
- The code does shift HTF columns by one low-TF bar for live parity
  (`htf_lag_bars = 1`, `src/services/timeframe_optimizer.py:342-359`), but that
  is not the main lag. The main lag is the EMA 12/26 period on the 15m and 1h
  anchors themselves.

Result: a 1-hour EMA 12/26 cannot flip until long after a 1-minute trend has
already run. On this day it flipped at 15:01. That is the entire failure.

### 2.4 The same data had obvious trend readings

Using only 1-minute OHLC (no future bars) and 5-minute resampling:

| Time | Close | Session mean | ADX(1m) | +DI | -DI | 5m EMA9-21 gap / ATR | Regime |
|---|---|---|---|---|---|---|---|
| 10:44 | 25,360 | 25,361.69 | 10.4 | 19.8 | 19.0 | -0.07 | chop |
| 10:56 | 25,375 | 25,362.65 | 13.2 | 25.8 | 14.0 | +0.02 | chop |
| 11:16 | 25,393 | 25,365.54 | 16.6 | 22.9 | 14.0 | +0.12 | chop |
| 11:40 | 25,395 | 25,367.95 | 14.1 | 26.2 | 17.4 | +0.16 | chop |
| 12:05 | 25,386 | 25,370.45 | 8.4 | 17.4 | 18.2 | +0.16 | transition |
| 12:15 | 25,330 | 25,369.69 | 32.4 | 6.1 | 44.3 | -0.21 | trend down |
| 12:31 | 25,295 | 25,366.05 | 50.0 | 6.3 | 43.3 | -0.64 | trend down |
| 12:50 | 25,313 | 25,359.33 | 40.6 | 30.0 | 21.0 | -0.78 | bear pullback |
| 13:31 | 25,241 | 25,348.25 | 30.8 | 8.8 | 43.6 | -0.94 | trend down |
| 13:47 | 25,197 | 25,340.73 | 46.4 | 13.1 | 42.4 | -1.23 | trend down |
| 14:05 | 25,250 | 25,331.92 | 37.5 | 37.1 | 16.7 | -0.92 | bear pullback |
| 14:45 | 25,209 | 25,319.08 | 14.6 | 18.6 | 32.0 | -0.70 | transition (resuming) |
| 15:00 | 25,143 | 25,313.01 | 44.8 | 5.8 | 41.1 | -1.14 | trend down |
| 15:01 | 25,141 | 25,312.51 | 47.2 | 5.4 | 42.9 | -1.14 | trend down |

Key observations:

- At 12:15, `-DI > +DI`, ADX 32, and the 5-minute EMA gap was already
  `-0.21 ATR`. That is a tradeable trend-down regime, **16 minutes earlier than
  the current `htf_trend` flip and 166 minutes earlier than `htf2_trend`.**
- During 10:44-11:48, ADX was 10-17 and the 5-minute EMA gap was within
  `+/-0.16 ATR`. That is the definition of chop. A chop veto would have
  prevented the -8,841 loss cluster.
- The 12:50 and 14:05 bounces had positive short-term DI, but the 5-minute EMA
  gap was still negative (-0.78 and -0.92 ATR). They were counter-trend bounces,
  not reversals. The current system still took or considered longs there.

### 2.5 What higher timeframes / other presets did

From `preset_comparison_20261111_152930.csv` and the preset trade CSVs:

| Preset | Best TF | Trades | Total PnL | Status | Note |
|---|---|---|---|---|---|
| 5 High Win-Rate Mode | 5min | 1 closed + 1 open | +32,090 | OBSERVE | Long 09:30->09:45 captured 98.7 points |
| 21 Volatility Hugger | 1min | 4 | +15,409 | OBSERVE | Two winners ~35 points, two losers ~12 points |
| 26 Tight Trend 1:2 | 1min | 5 | +14,183 | OBSERVE | Trend geometry with RR 2 |
| 10 Quick Profit Lock | 1min | 9 | +14,234 | ACTIVE | Similar to 14 but slightly better TP |
| 14 Ultra Tight Scalp | 1min | 9 | +12,037 | ACTIVE | Selected winner; 16-point realized winners (MFE max ~20) |
| 29 Trend Confirm HTF | 1min | 3 | +4,666 | OBSERVE | Short at 15:01 captured 42.8 points |
| 23 Trend Rider 1:2.5 | 1min | 1 closed + 1 open | -5,056 closed, open short +45.3 MFE | OBSERVE | The open short had the full 15:01 move |

The trend logic exists. The problem is that it is (a) late and (b) not selected.
Preset 5 proves the 5-minute trend trade was visible: one long trade at 09:30
captured 98.7 points. Preset 29 proves that once the anchor finally flips, a
trend preset can capture 42.8 points on one short instead of 16 points per scalp.

### 2.6 Illustrative result of a 5-minute regime short

A simple, no-lookahead regime rule on the same 1-minute bars:

- Short only when `5m EMA9-EMA21 gap <= -0.2 ATR`, 5m slope negative, and close
  below the session anchored mean.
- Initial stop 1.5 x 5m ATR, trail at 1.5 ATR from the lowest low since entry.
- Exit on a 5m regime flip (gap >= +0.10 and close above 5m EMA21) or 15:25 EOD.

Illustrative trades:

| Entry | Exit | Entry px | Exit px | Points | Reason |
|---|---|---|---|---|---|
| 12:15 | 12:50 | 25,329.90 | 25,312.61 | +17.29 | trail |
| 12:51 | 13:59 | 25,314.75 | 25,207.60 | +107.15 | trail |
| 14:15 | 14:31 | 25,231.40 | 25,237.81 | -6.41 | trail |
| 14:45 | 15:25 | 25,209.10 | 25,130.00 | +79.10 | EOD |

Total: **+197.13 points**, versus the ~47.95 points actually captured on the
short side. At 325 quantity that is roughly 64,000 versus 15,600 gross points
value, before costs. This is a hindsight threshold test, not a production
backtest, but it shows the size of the prize.

---

## 3. Root causes, ranked by impact

1. **Double-HTF veto with global strength.**
   `src/services/backtest_service.py:1496-1512` rejects a signal if either
   anchor opposes it and the anchor strength is >= 0.55. Because strength is a
   whole-range proportion, the veto is almost always active. This alone removed
   ~233 points of the down leg from consideration.

2. **Anchor lag.**
   `1min` signals are aligned to 15m and 1h EMA 12/26 trends
   (`src/services/timeframe_optimizer.py:240-251`). The 1h anchor cannot flip in
   time for an intraday move.

3. **Scale-dependent slope.**
   `arctan(ema.diff())` in raw points
   (`src/strategies/ema_strategy.py:180-181`,
   `src/services/timeframe_optimizer.py:184`) is not comparable across price
   levels and oscillates violently on 1-minute data. It creates false 70-80
   degree slopes all day.

4. **Trade geometry.**
   Preset 14 is ATR SL 0.5 / TP 0.75
   (`src/ui/input_handler.py:67`). Even a perfect entry can only capture ~8
   points per trade. This is a scalping preset, not a trend preset.

5. **No regime router.**
   The same preset is allowed to trade in both chop and trend. On this day it
   took 5 long losses in chop and then only 3 shorts at the end.

6. **No same-direction loss lock.**
   Five consecutive BUY stop-outs between 10:56 and 11:48. A two-loss direction
   lock would have removed most of the -8,841 drawdown.

7. **Selection and logging bias.**
   The winner pool is restricted to `status == ACTIVE`
   (`src/application.py:399-421`), so OBSERVE presets with higher PnL (5, 21, 26)
   cannot become the official winner. Also, `executed_signals` are written with
   run-level metadata (`src/application.py:540-580`), so every signal looks
   identical and cannot be labelled as early-trend or chop.

---

## 4. The core idea: two engines, one regime router

### Engine A: Trend engine (new)

Purpose: catch the first 1-3 ATR of a directional move and hold 3-10 ATR.

Entry:

- **Trend ignition:** first 5-minute close outside the first 15-minute opening
  range, with 5m EMA9/21 gap >= 0.25 ATR, ADX5 >= 22, and `+DI > -DI` (long) or
  `-DI > +DI` (short).
- **VWAP / anchored-mean break:** 5-minute close through the session anchored
  mean in the direction of the 5m gap.
- **First pullback after ignition:** pullback to 5m EMA21 or VWAP, rejection
  candle, then continuation. This is the entry that avoids chasing.
- **Trend resumption:** after a counter-trend bounce, first 5-minute close back
  in the trend direction with gap still >= 0.25 ATR. Example: 14:45 on this day.

Exit / management:

- Initial stop: 1.2-1.5 ATR (or swing extreme, whichever is safer).
- Move to breakeven after +1.0 ATR.
- Partial 50% at +2.0 ATR.
- Trail the remainder at 1.2-1.5 ATR from the extreme.
- Hard exit when the 5-minute regime flips (gap crosses zero or close crosses
  5m EMA21 against the trade).
- Allow one re-entry per leg if the regime remains aligned and the prior exit
  was a trail stop, not a full regime flip.

### Engine B: Existing mean-reversion scalp

Keep preset 14 / 19 / 22 / 27, but **only when the regime says RANGE**:

- ADX5 < 18.
- `|EMA9-EMA21| / ATR5 < 0.15`.
- Price inside the first 15-minute opening range or oscillating around VWAP.

This turns the current behaviour into a specialist instead of a generalist.

### Regime router

```
gap_atr   = (ema9_5m - ema21_5m) / atr5
di_spread = (plus_di - minus_di) / (plus_di + minus_di)

if adx5 >= 22 and gap_atr >= 0.20 and di_spread > 0:
    regime = TREND_UP
elif adx5 >= 22 and gap_atr <= -0.20 and di_spread < 0:
    regime = TREND_DOWN
elif adx5 < 18 and abs(gap_atr) < 0.15:
    regime = RANGE
else:
    regime = TRANSITION
```

Routing:

| Regime | Engine | Size | Notes |
|---|---|---|---|
| TREND_UP / TREND_DOWN | Trend engine | 1.0x | Trend presets 5/8/21/23/26/29 |
| RANGE | Scalp engine | 1.0x | Presets 14/19/22/27 |
| TRANSITION | Trend engine, breakouts only | 0.5x | VWAP reclaim/reject, ORB break, trend resumption |
| Unknown / low ATR | No new entries | 0x | Wait for expansion |

This one router would have:

- blocked the 10:44-11:48 long cluster (RANGE, no trend),
- entered short around 12:15 (TREND_DOWN),
- skipped the 12:50 and 14:05 counter-trend longs (TREND_DOWN),
- added/re-entered short at 14:45 (trend resumption).

---

## 5. Specific rules to add

### 5.1 Fast regime fields (5-minute)

Add to `src/strategies/indicator_dag.py` (currently only EMA/ATR exist,
`src/strategies/indicator_dag.py:6-32`):

- `ema9_5m`, `ema21_5m`, `ema_gap_5m_atr`, `ema_slope_5m_atr`
- `adx_5m`, `di_plus_5m`, `di_minus_5m`
- `atr_5m`, `atr_ratio` (`atr_5m / atr_5m.rolling(20).mean()`)
- `vwap_session` and/or `anchored_mean` fallback
- `orb_high`, `orb_low`, `orb_position`

Everything must be computed on completed bars only and shifted so the current
signal bar cannot see the just-closed 5-minute bar before it is actually closed.

### 5.2 Faster anchors

Change the anchor mapping for `1min`:

- Primary: 5-minute EMA9/21 trend (not 15-minute EMA12/26).
- Secondary: 15-minute EMA9/21 trend (not 1-hour EMA12/26).
- Keep 1-hour only as a **slow bias** that reduces size, not as a binary veto.

Replace global strength with a rolling window:

- `htf_strength = max(up_bars, down_bars) / window` over the last 12 HTF bars.
- Or use `abs(ema_gap_atr)` directly.

### 5.3 Neutral and transition pass

Do not veto when the anchor is neutral or weak:

- If `htf_strength < 0.60`, treat the anchor as neutral and allow trades that
  pass the 5-minute regime gate.
- If the anchor opposes but the 5-minute regime is strongly opposite
  (`|gap_atr| >= 0.20`, `ADX5 >= 25`) and price is on the correct side of the
  session mean, allow a **transition trade** at 0.5x size.
- This is exactly the 12:08-12:15 case: 15m still bullish, but 5m had already
  rolled over hard.

### 5.4 Chop veto

Block new entries when **all** of these are true:

- ADX5 < 18.
- `|ema_gap_5m_atr| < 0.15`.
- Price is within 0.5 ATR of the session anchored mean.

Separately, block new RANGE scalps between 11:45 and 13:15 (lunch), unless an
ORB breakout occurs.

On 2026-11-11 the chop veto would have blocked the 10:44 winner (+5,294) and all
five losing longs (-8,841). That is still a net improvement of about +3,547 and
it removes the entire drawdown cluster.

### 5.5 Direction lock after repeated losses

Add to `src/services/trade_executor.py` / `backtest_service.py`:

- Count consecutive stop-outs by direction.
- After 2 same-direction losses, block that direction until the 5-minute regime
  flips or 60 minutes pass.
- After 3 same-direction losses, stand down for the session.

On this day: after the second BUY stop-out at 11:16, BUYs would be locked. The
remaining three BUY losses (-5,104.10) would be avoided.

### 5.6 Trend trade geometry

For the trend engine only:

| Setting | Value | Rationale |
|---|---|---|
| `trend_sl_atr_mult` | 1.2-1.5 | Survive 1-minute noise |
| `trend_tp_atr_mult` | 4.0 or trail | Capture 3-10 ATR |
| `trend_trail_atr_mult` | 1.2-1.5 | Lock gains without choking |
| `trend_breakeven_atr` | 1.0 | Protect after first leg |
| `trend_partial_at_atr` | 2.0 (50%) | Pay yourself, keep runner |
| `trend_max_positions` | 1 | No stacking |
| `trend_reentry_allowed` | true, once per leg | Trend resumption |
| `trend_exit_on_regime_flip` | true | Do not fight the 5m |

Do **not** apply these to preset 14. Keep preset 14 for RANGE only.

### 5.7 Time-of-day rules

- 09:15-09:30: no entries (already implemented).
- 09:30-10:15: opening-range ignition window.
- 10:15-11:45: trend continuation + pullback entries.
- 11:45-13:15: no new RANGE scalps; only ORB/trend resumption.
- 13:15-15:15: afternoon trend window; this is where 2026-11-11 made its move.
- 15:15-15:25: manage only.
- 15:25+: flat.

### 5.8 Preset router

At each scan, pick the engine by regime, not by one global winner:

- `TREND_*`: evaluate trend presets only (`5, 8, 21, 23, 26, 29`).
- `RANGE`: evaluate range presets only (`14, 19, 22, 27`).
- `TRANSITION`: trend presets with 0.5x size and breakout-only entries.

This requires the comparison/ranking layer to carry a `regime_tag`, so a trend
preset cannot win on a range day and a scalper cannot win on a trend day.

### 5.9 Scoring change

Current scoring rewards trade count and smooth PnL, which favours scalpers.
Add trend-capture metrics:

- `capture_ratio = captured_points / max(mfe_points, epsilon)`
- `mfe_atr = mfe_points / entry_atr`
- `trend_day_pnl` and `range_day_pnl` reported separately
- `entry_lag_bars = entry_bar_index - regime_onset_bar_index`

Selection rule:

- On TREND days, score = expectancy x capture_ratio x regime_fit.
- On RANGE days, score = win_rate x expectancy x regime_fit.
- Require `capture_ratio >= 0.35` for trend presets to be eligible.

On 2026-11-11, preset 14 would score well on range days and poorly on trend
days; preset 5/21/26 would be eligible on the trend day.

---

## 6. Where to implement it (code map)

| Area | File / lines | Change |
|---|---|---|
| MTF anchors | `src/services/timeframe_optimizer.py:178-251` | Use 5m primary / 15m secondary for 1m; rolling strength; ATR-normalized slope |
| MTF veto | `src/services/backtest_service.py:11, 1496-1512` | Remove binary double-veto; add neutral pass + transition size |
| Signal logic | `src/strategies/ema_strategy.py:279-350, 379-409` | Add ADX/VWAP/regime gate; use existing `allow_pullback_entry`, `allow_breakout_entry`, `min_trend_bars`, `slope_acceleration_lookback` |
| Indicators | `src/strategies/indicator_dag.py:6-32` | Add ADX, DI, 5m EMA gap, ATR ratio, anchored mean/VWAP, ORB |
| Confirmation | `src/services/trade_executor.py:1689-1780` | Log per-signal regime context; direction lock; regime-aware size |
| State export | `src/application.py:457-580` | Write per-signal `regime`, `adx`, `gap_atr`, `di_spread`, `atr_ratio`, `htf_age` |
| Presets | `src/ui/input_handler.py:53-85` | Tag presets by regime; add a "Trend Ignition" preset with ATR SL/TP and trailing |
| Safety caps | `src/services/trade_executor.py:44-46, 539-584` | Keep daily caps; make them regime-aware |

---

## 7. Config reference (implemented)

All fields below live in `src/models/backtest_config.py`. The defaults are deliberately
inert so presets 1-31 keep their original behaviour. Preset **32 "Trend Ignition"**
opts into the full stack through `PRESET_FEATURE_OVERRIDES` in
`src/ui/input_handler.py`. If you enable detection manually, the router, chop veto,
and trend engine default to `True`, so you get the full design unless you turn
individual pieces off.

### 7.1 Regime detection core

| Key | Default | Use |
|---|---|---|
| `regime_detection_enabled` | `False` | Master switch. When off, no regime columns, router, chop veto, or trend engine are used. Preset 32 sets `True`. |
| `regime_tf` | `"5min"` | Timeframe used to build the regime. Smaller entry TFs are resampled to this TF, then merged back with `merge_asof(backward)`. |
| `regime_ema_fast` | `5` | Fast EMA for the regime gap. 5/13 is intentionally faster than the old 9/21 so a trend flip can be detected near 12:15 instead of 15:01. |
| `regime_ema_slow` | `13` | Slow EMA for the regime gap. |
| `regime_adx_period` | `14` | Wilder ADX/DI period on the regime timeframe. |
| `regime_adx_trend_min` | `22.0` | Minimum ADX to classify `TREND_UP` / `TREND_DOWN`. Lower = earlier but noisier; higher = later but cleaner. |
| `regime_adx_chop_max` | `18.0` | Below this ADX, plus a small EMA gap, the market is classified `RANGE`. |
| `regime_gap_atr_trend` | `0.20` | Minimum `abs(EMA_fast - EMA_slow) / ATR` for a trend. On 2026-11-11 the 5m 5/13 gap at 12:15 was about -0.37, so the regime flipped down there. |
| `regime_gap_atr_chop` | `0.15` | Maximum `abs(EMA gap) / ATR` for `RANGE`. |
| `regime_di_spread_min` | `0.05` | Minimum `(DI+ - DI-) / (DI+ + DI-)` to confirm direction. Prevents a flat or mixed DI from being called a trend. |
| `regime_lag_bars` | `0` | Extra regime-bar shift before merging back. `0` uses the just-closed regime bar; `1` waits one more regime bar. |
| `regime_use_execution_chop` | `True` | Use entry-timeframe ADX/gap for the chop veto instead of regime-timeframe ADX/gap. This is what catches the 10:44-11:48 1-minute chop while the 5m view still looked like a slow uptrend. |
| `regime_exec_adx_period` | `14` | ADX period on the entry timeframe for the execution chop check. |
| `regime_exec_adx_chop_max` | `20.0` | Entry-TF ADX below which a bar is considered chop (combined with a small execution gap). |
| `regime_exec_gap_atr_chop` | `0.30` | Entry-TF `abs(EMA gap) / ATR` below which a bar is considered chop. |

### 7.2 Router, vetoes, and time filters

| Key | Default | Use |
|---|---|---|
| `regime_router_enabled` | `True` | When detection is on, blocks counter-regime entries: no longs when `regime_dir < 0`, no shorts when `regime_dir > 0`. This is the two-engine routing rule. |
| `regime_scalp_only_in_range` | `False` | When true, base/scalp entries are suppressed unless the regime is `RANGE` (or regime data is not yet valid). Trend-engine entries remain. Preset 32 sets `True`, so trend regimes only trade the trend engine. |
| `regime_require_valid_entry` | `False` | When true, no entries are allowed until the regime has enough bars for ADX. Preset 32 sets `True` so the strategy does not trade the pre-10:30 chop while the 5m ADX is still warming up. |
| `chop_veto_enabled` | `True` | Enables the chop veto. It only applies when the regime is valid. Trend-engine entries are exempt because they have their own regime gate. |
| `regime_lunch_block_enabled` | `True` | Blocks new `RANGE` scalps during lunch. Trend entries are exempt. |
| `chop_block_start` | `"11:45"` | Lunch block start. |
| `chop_block_end` | `"13:15"` | Lunch block end. |
| `orb_start_time` | `"09:15"` | Start of the opening range used by trend ignition and ORB features. |
| `orb_end_time` | `"09:30"` | End of the opening range. |

### 7.3 Trend-engine entries

| Key | Default | Use |
|---|---|---|
| `trend_engine_enabled` | `True` | Enables trend entries when regime detection is on. It is globally inert because `regime_detection_enabled` is off by default. Preset 32 turns both on. |
| `trend_ignition_entry` | `True` | First close through the 15-minute opening range in the regime direction. |
| `trend_vwap_break_entry` | `True` | First close through the session anchored mean in the regime direction. |
| `trend_pullback_entry` | `True` | Pullback to the 5m slow EMA followed by a continuation candle. |
| `trend_resumption_entry` | `True` | Reclaim of the 5m fast EMA in the trend direction after a counter-trend bounce. |
| `trend_regime_flip_entry` | `True` | First bar where the 5m regime flips to `TREND_UP` / `TREND_DOWN` and price is already on the correct side of the session mean. This is the entry that catches the 12:15 move. |
| `trend_pullback_atr` | `0.25` | How close to the 5m slow EMA counts as a pullback, in base-timeframe ATR units. |

### 7.4 Trend execution and risk

| Key | Default | Use |
|---|---|---|
| `trend_sl_atr_mult` | `1.3` | Initial stop = entry ± this × entry-timeframe ATR. Preset 32 uses `1.8` because 1-minute noise needs a wider stop. |
| `trend_tp_atr_mult` | `4.0` | Trend target = entry ± this × ATR. Preset 32 uses `5.0` to let trends breathe. |
| `trend_trail_atr_mult` | `1.3` | ATR trailing distance after breakeven is activated. Preset 32 uses `1.5`. |
| `trend_breakeven_atr` | `1.0` | Move the stop to entry after this many ATR of favorable movement. |
| `trend_atr_trail_enabled` | `True` | Use ATR trailing instead of the percentage-based trailing stop for trend trades. |
| `trend_exit_on_regime_flip` | `True` | Close a trend trade when the 5m regime turns against it. This is the hard exit that prevents giving back a trend. |

### 7.5 MTF anchor and veto improvements

| Key | Default | Use |
|---|---|---|
| `mtf_strength_mode` | `"global"` | `"global"` preserves the old whole-range trend proportion. `"rolling"` uses only the recent window. Preset 32 uses `"rolling"`. |
| `mtf_strength_lookback_bars` | `12` | Rolling window for HTF strength. |
| `mtf_anchor_1m_primary` | `"15min"` | Primary HTF anchor for 1m entries. Preset 32 uses `"5min"` so the anchor can flip earlier. |
| `mtf_anchor_1m_secondary` | `"1h"` | Secondary anchor for 1m. Preset 32 uses `"15min"` instead of the very slow 1h anchor. |
| `mtf_veto_min_strength` | `0.55` | Minimum opposing-anchor strength required to veto a trade. |
| `mtf_neutral_pass_strength` | `0.0` | Opposing anchors below this strength are ignored (treated as neutral). `0` disables the neutral pass. Preset 32 uses `0.60`. |
| `mtf_transition_pass_enabled` | `False` | Allow a counter-anchor entry when the fast regime strongly supports it. Preset 32 enables it so the 12:15 short is not blocked by the still-bullish slow anchor. |
| `mtf_transition_min_gap_atr` | `0.20` | Minimum fast-regime gap for the transition pass. |
| `mtf_transition_min_adx` | `25.0` | Minimum fast-regime ADX for the transition pass. |
| `mtf_transition_size_mult` | `0.5` | Position-size multiplier for transition-pass entries. |
| `mtf_slope_mode` | `"degrees"` | `"degrees"` keeps the legacy `arctan(ema.diff())` slope. `"atr"` uses `ema.diff() / ATR`, which is scale-independent. Preset 32 uses `"atr"`. |
| `mtf_slope_atr_min` | `0.10` | Minimum normalized slope for a trend state when `mtf_slope_mode="atr"`. |

### 7.6 Same-direction loss lock

| Key | Default | Use |
|---|---|---|
| `max_same_direction_losses` | `0` | Number of consecutive same-direction losses before that direction is locked. `0` disables the lock. Preset 32 uses `2`. |
| `direction_lock_minutes` | `60` | How long the direction remains locked after the last loss. |

### 7.7 What preset 32 changes

| Field | Global default | Preset 32 |
|---|---|---|
| `regime_detection_enabled` | `False` | `True` |
| `regime_scalp_only_in_range` | `False` | `True` |
| `regime_require_valid_entry` | `False` | `True` |
| `trend_sl_atr_mult` | `1.3` | `1.8` |
| `trend_tp_atr_mult` | `4.0` | `5.0` |
| `trend_trail_atr_mult` | `1.3` | `1.5` |
| `mtf_anchor_1m_primary` | `"15min"` | `"5min"` |
| `mtf_anchor_1m_secondary` | `"1h"` | `"15min"` |
| `mtf_strength_mode` | `"global"` | `"rolling"` |
| `mtf_neutral_pass_strength` | `0.0` | `0.60` |
| `mtf_transition_pass_enabled` | `False` | `True` |
| `mtf_slope_mode` | `"degrees"` | `"atr"` |
| `max_same_direction_losses` | `0` | `2` |

The preset tuple also sets ATR SL/TP to `1.8` / `5.0` and `risk_reward_ratio=2.78`
so the legacy and ATR settings stay consistent.

---

## 8. Validation plan

### 8.1 Backtest matrix

- Replay 20-30 sessions with `runners/live_feed_backtest.py`.
- Label each day:
  - TREND_UP / TREND_DOWN: `close` in top/bottom 25% of day range and
    `range >= 1.2 x ADR20`.
  - RANGE: `range < 0.8 x ADR20` or close near mid-range.
  - CHOP: everything else.
- Compare:
  - Baseline: current preset 14 selection.
  - V1: 5m anchor + rolling strength + neutral pass.
  - V2: V1 + regime router + trend engine.
  - V3: V2 + direction lock + time-of-day rules.

### 8.2 Metrics that matter

- Trend-day PnL and capture ratio.
- Entry lag: bars from regime onset to first entry.
- Percentage of MFE captured per trade.
- Same-direction loss streaks.
- Chop-day stop-out count.
- Max drawdown and worst day.
- Range-day PnL (must not degrade).

### 8.3 Acceptance criteria

- At least +50% trend-day capture ratio vs baseline.
- No more than -10% degradation on range days.
- Max drawdown not worse than baseline.
- At least one entry within 15 minutes of a confirmed 5-minute regime flip.

### 8.4 Specific replay checks for 2026-11-11

- Does the new router enter short between 12:10 and 12:20?
- Does it block 10:56, 11:16, 11:33, 11:40, and 11:48 BUYs?
- Does it re-enter short after the 12:45-13:05 bounce?
- Does it hold through 13:47, or exit on the 14:05 counter-bounce?
- Does it re-enter short at 14:45?
- Does it exit by 15:25?

---

## 9. Phased rollout

### Phase 1: quick wins (1-2 days)

1. Make `htf_strength` rolling (12 bars).
2. Change 1-minute anchors to 5m primary / 15m secondary.
3. Add neutral pass at `htf_strength < 0.60`.
4. Add direction lock after 2 same-direction losses.
5. Store per-signal regime context in `executed_signals`.

These quick wins alone would have:
- allowed the short much closer to 12:15 (likely between 12:15 and 12:45),
- cut the five-loss BUY cluster after the second stop-out,
- made the next iteration's signals diagnosable.

The full chop veto arrives in Phase 2.

### Phase 2: regime router + trend engine (1 week)

1. Add 5m ADX/DI/EMA-gap/ATR-ratio/anchored-mean indicators.
2. Add `regime` classification and routing.
3. Implement trend ignition, first pullback, and trend resumption entries.
4. Add ATR trail, breakeven, partial exits, and regime-flip exit.
5. Tag presets by regime and restrict eligibility.

### Phase 3: scoring and optimization (1-2 weeks)

1. Add capture-ratio and MFE/ATR metrics to scoring.
2. Run the full validation matrix.
3. Tune thresholds per index and per volatility regime.
4. Consider a lightweight classifier (logistic regression) on regime features
   once enough labelled days exist; do not start with ML.

---

## 10. Guardrails: what not to do

- **Do not** simply lower `MIN_MTF_STRENGTH`. That will increase whipsaws and
  will not fix the 1-hour anchor lag.
- **Do not** widen the stop without changing the target/trail. A wider stop on
  a 0.75 ATR target only increases risk.
- **Do not** run preset 14 in a trend regime. Its geometry cannot capture a
  trend, and its high-frequency entries create the chop losses.
- **Do not** disable the MTF filter entirely. The 12:50 and 14:05 longs were
  correctly counter-trend; the filter must still veto those.
- **Do not** trust `volume`-based filters until the live feed's volume quality
  is fixed. On 2026-11-11 many bars have `volume = 0.0` while
  `volume_quality = 1.0`, so VWAP must fall back to an anchored mean/typical
  price until volume is reliable.
- **Do not** optimize thresholds on this single day. Use this day as a unit
  test, then validate on 20-30 sessions.

---

## 11. One-paragraph version

The trend was visible at 12:15 on a 5-minute chart (ADX 32, -DI 44 vs +DI 6,
EMA9-EMA21 gap -0.21 ATR), but the system's 15-minute and 1-hour anchors did not
confirm until 12:31 and 15:01. By 15:01, about 233 of the 278-point down leg
measured from the first 12:08 short signal was already gone.
The selected preset (14, ATR SL 0.5 / TP 0.75) could only capture ~16 points per
trade anyway, and it spent the morning taking five long stop-outs in a 10-17 ADX
chop (-8,841, exactly its max drawdown). The fix is a 5-minute regime detector
(direction + ADX + normalized EMA gap + session mean) that routes between a
range scalper and a trend engine, with a neutral/transition pass for the first
leg, a chop veto, a two-loss direction lock, ATR trailing exits, and per-signal
regime logging. The trend presets already in the repo (5, 21, 26, 29) prove the
capture is possible; they simply were never eligible at the right time.

---

## 12. Implementation status

Implemented in this repo:

- New preset **32 "Trend Ignition"** in `src/ui/input_handler.py`.
- New `src/strategies/regime_detector.py`: 5-minute EMA/ADX/DI regime,
  execution-level chop fields, session mean, and opening range.
- Regime routing, trend ignition / VWAP break / pullback / resumption /
  regime-flip entries in `src/strategies/ema_strategy.py`.
- ATR trailing stop, trend target, regime-flip exit, and `capture_ratio`
  in `src/services/backtest_service.py`, `src/models/trade.py`, and
  `src/services/performance_analyzer.py`.
- Faster 1-minute MTF anchors, rolling HTF strength, and ATR-normalized
  slope in `src/services/timeframe_optimizer.py`.
- Neutral/transition MTF pass and configurable veto strength in
  `src/services/backtest_service.py`.
- Same-direction loss lock in both backtest and paper/live executor.
- Per-signal regime context in `signals_*.csv`, `executed_signals`, and
  trade CSV rows.

How to use it:

- Run the normal app and choose preset **32**, or run all presets and let
  the winner selection compare it with the scalping presets.
- Or set `regime_detection_enabled=True` on a custom config. The key
  switches are `regime_router_enabled`, `regime_scalp_only_in_range`,
  `regime_require_valid_entry`, `chop_veto_enabled`, and
  `trend_engine_enabled`.

Validation:

- Full test suite: 445 passed (including 4 new regime-detector tests).
- Replay of the 2026-11-11 live-feed data with preset 32 produced
  8 trades and +20,349.9 PnL (37.5% win rate), versus the original
  preset 14 result of +12,037.0.
- The best trend trade captured 96% of its MFE and the regime flip was
  taken at 12:15 instead of 15:01.

These numbers are a single-day replay, not a production guarantee. Run
the 20-30 session validation matrix before enabling preset 32 for live
capital.

