# relaxGate.md — Gate-Relaxation Playbook (signal starvation, profitability, stability)

Reference for diagnosing **why a preset is not trading / losing / stuck in
OBSERVE** and which gates to relax, in what order, with what trade-off.
All facts below were verified against the 2026-12-28 replay and the
2026-12-29 live feed (preset 11/13/7/16/32/33/34).

## Implemented 2026-12-29 (live envelope, `risk/presets.py`)

- Volume confirmation **removed** by default — `LIVE_VOLUME_FILTER=1` re-enables.
- Slope-acceleration gate **removed** by default — `LIVE_SLOPE_ACCEL_LOOKBACK=2+` re-enables.
- **Sideways EMA-gap filter relaxed (off) by default** — `LIVE_SIDEWAYS_FILTER=1` re-enables (it killed the 10:14 cross bar and only ~4 candidates/day).
- **Scalp / high-WR presets scoped to 1–5min** (3, 7, 10, 14, 16, 19, 22, 27) — a starved 15min can no longer win `best_tf` for them (§1 fix 1).
- Regime router (`LIVE_REGIME_ROUTER`, default on) and market-state gate (`LIVE_MARKET_STATE_GATE`, default on) remain env-togglable.
- Reversal-early gate available: `LIVE_EARLY_ENTRIES=1` (one entry per fresh EMA-crossover event, hard gates intact).
- **EMA-order alignment** togglable: `LIVE_EMA_ALIGNMENT=0` removes the `align` stage (default on).
- **Best-TF ranking floor** togglable: `LIVE_MIN_TRADES_FOR_RANKING` (default = answers value 5; `1` lets thin timeframes rank).
- **Regime classification thresholds** togglable: `LIVE_REGIME_ADX_TREND_MIN` (default 22.0), `LIVE_REGIME_DI_SPREAD_MIN` (default 0.05).
- **Stability trade-count constants env-tunable** (read at import, restart required): `STABILITY_MIN_TRADES_OBSERVE` (1), `STABILITY_MIN_TRADES_ACTIVATE` (1), `STABILITY_MIN_TRADES_FOR_METRICS` (1), `STABILITY_IDEAL_TRADES` (15), `STABILITY_ROLLING_SHORT` (3), `STABILITY_ROLLING_MEDIUM` (10), `STABILITY_ROLLING_LONG` (15), `STABILITY_MAX_ALLOWED_LOSS_STREAK` (5).
- **TF-suitability gate fixed**: `optimizer_tf.py` hard-coded `TP/SL >= 1.5`
  for sub-10min timeframes. After the live stop floor, presets 7/16 have
  TP/SL = 1.43/1.25 → **every TF up to 10min was skipped**
  (`skipped: low TF with tight TP` in `timeframe_optimization.csv`) and
  15min+ cannot run (25-bar NAN-GUARD) → zero trades, winner ping-ponging
  7↔16 all day. Now configurable via `tf_suitability_min_tp_sl_ratio`
  (default 1.5; **scalp/high-WR presets get 1.2 in live**; env
  `LIVE_TF_MIN_TP_SL` overrides). Verified: preset 7 tp/sl 1.43 ≥ 1.2 ✓,
  preset 16 tp/sl 1.25 ≥ 1.2 ✓ — both now run on 1–5min.
- **Verification (Dec 28 recorded bars, preset 7):** 15min = **0 signals** (structural: a single session has 25 fifteen-minute bars < the 30-bar NAN-GUARD minimum, so 15min cannot even run); with the TF scoping + relaxed gates the same preset produces **32 signals on 1min / 27 on 2min** (4 signals / 3 trades on Dec 28 1min alone). Knob checks: `LIVE_EMA_ALIGNMENT=0` → `require_ema_alignment=False`; `LIVE_MIN_TRADES_FOR_RANKING=1` → 1; `LIVE_REGIME_ADX_TREND_MIN=12` → 12.0; stability constants read from env at import.

---

## Preset-by-preset review (2026-12-28 replay evidence)

| Group | Presets | Finding | Action taken |
|---|---|---|---|
| Scalp / high-WR | 3, 7, 10, 14, 16, 19, 22, 27 | signal-starved on slow TFs (7/16 stuck on 15min, ~0 trades) | **TF-scoped to 1–5min** in live + volume/accel/sideways relaxed by default |
| Standard | 11, 13, 12, 15, 17, 18, 20–26, 28 | trade but lose on that day (e.g. 13: shakeout short −39.39) | volume re-enable (`LIVE_VOLUME_FILTER=1`) catches the shakeout class; otherwise an edge problem, not a gate problem |
| Trend | 32, 33, 34 | heavy losses in chop (−705 / −479 / −370) | tighten trend stops / stricter chop veto — NOT a gate-removal problem |
| Others | 1, 2, 4, 8, 9, 29, 30, 31 | never promoted that replay (untested) | covered by the same live-envelope relaxations; validate on next replay |

Verification (unit + live-envelope sanity, 2026-12-29): 60 tests pass, ruff
clean. `apply_preset_feature_overrides("7", live=True)` →
`selected_timeframes == [1min, 2min, 3min, 5min]`; preset 11 (non-scalp)
keeps the optimizer default; `avoid_sideways_market` is `False` by default
and `True` with `LIVE_SIDEWAYS_FILTER=1`.

---

## 0. Where to look first (read these in this order)

1. `exports/<day>/execution_state_<date>.json` — what the **bridge** actually
   executed (`closed_positions`, `open_positions`). This is the source of
   truth; the comparison CSV can lie (see §1).
2. `exports/<day>/<run_dir>/live_<date>_preset<N>_<Label>/trades_<tf>.csv` —
   per-timeframe trades the backtest generated (run dirs are transient —
   copy them quickly; only the last ~3 survive).
3. `preset_comparison_<date>_<hhmmss>.csv` — status/reason per preset per
   minute. `total_trades` is **best_tf-scoped** and `best_tf` flip-flops
   minute to minute, so a preset can show `total_trades=0` while it has
   real trades on another timeframe (verified: preset 13 showed 0 all
   morning while its −39.39 trade existed).

**Decision rule:** 0 trades in (1) AND 0 trades in (2) → signals problem
(§1). Trades exist but lose → profitability problem (§2, §3). Trades exist,
are profitable, but bridge never takes them → stability problem (§4).

---

## 1. Case: preset generates ~0 trades (e.g. 7 "Tight Scalp High-WR",
###      16 "Balanced High-WR" on 15min)

**Observed (2026-12-28 replay):** presets 7 and 16 had `best_tf=15min` all
day with essentially zero trades (one brief open-position flicker ~13:22).
Their `insufficient_data` is **real** — nothing fires.

**Why:** high-WR scalps + 15-minute bars is a structural mismatch. Verified:
a single session has only **25 fifteen-minute bars**, which is below the
engine's 30-bar NAN-GUARD minimum — the 15min timeframe literally cannot
run for a scalp preset. On 15min the session has ~25 bars; EMA 9/15 slope
patterns and the alternative triggers (crossover/pullback/breakout/
pattern-free) fire very rarely, and every extra live gate (regime router,
HTF alignment, market state, chop) reduces that further. The optimizer
keeps choosing 15min as `best_tf` because no timeframe reaches
`min_trades_for_ranking` (5), so the ranking falls back and 15min wins by
default.

**Verified fix effect (Dec 28 recorded bars, preset 7):** 15min = 0 signals;
scoped to 1–5min with the relaxed gates → **32 signals on 1min, 27 on
2min**.

**Fixes, in order of preference:**

1. **Constrain `selected_timeframes` to 1–5min for scalp/high-WR presets**
   (the same mechanism preset 33 already uses). **DONE 2026-12-29**: the
   live envelope scopes presets 3, 7, 10, 14, 16, 19, 22, 27 to
   `[M1, M2, M3, M5]`, so the 15min option is removed for them.
2. **Relax entry gates** (see the ladder in §5) — volume, accel and the
   sideways gap are already relaxed by default
   (`LIVE_VOLUME_FILTER=0`, `LIVE_SLOPE_ACCEL_LOOKBACK=0`,
   `LIVE_SIDEWAYS_FILTER=0`); next candidates:
   `LIVE_MARKET_STATE_GATE=0`, `LIVE_REGIME_ROUTER=0`.
3. **Lower `min_trades_for_ranking`** (answers file, currently 5) so
   thin timeframes can actually rank.

---

## 2. Case: preset trades but loses (e.g. 13 "Swing Catcher" −39.39)

**Observed:** Dec 28, 09:38, 2min SELL @ 25188.65 on a Bearish Big Body,
stopped at 25228.04 (09:46, −39.39). It was a **shakeout bar inside an
8-minute +51-point rally**: the red candle was real (−33 pts) but below
average volume (1,087,313 vs the old threshold 2,038,506) — genuine
selling never followed.

**Why the gates let it through:** regime was TREND_DOWN (seeded from the
pre-open drift, so the router did NOT block the short), market state
HIGH_VOLATILITY (not gated), chop veto clean, slopes sharply down. The
**volume filter would have rejected it**; the accel gate would NOT have
(the sharp down-slope passes the acceleration test).

**Fixes:**

1. **Re-enable volume confirmation** — `LIVE_VOLUME_FILTER=1` in `.env`.
   Kills exactly this trade class (big candle, low participation).
2. **Context guard (deeper fix):** skip single-candle-pattern entries
   against a same-day move ≥ 1.5×ATR in the opposite direction unless
   volume confirms. This is the actual lesson of the trade, not the candle.
3. Nothing wrong with the preset itself — the 2×ATR stop worked as
   designed; the entry context was the problem.

---

## 3. Case: presets trade a lot but go OFF `negative_total_pnl`
###       (11 "Balanced Plus", 32 "Trend Ignition", 33 "Trend Runner",
###       34 "Ride The Trend")

**Observed (Dec 28 replay):** 32 → 14 trades, −705.41; 33 → 28 trades,
−479.35; 34 → 6 trades, −370.05; 11 → 2–4 trades, −33 to −69. The
stability engine turns any preset with **realized pnl ≤ 0 and ≥1 closed
trade** straight to `OFF negative_total_pnl` (`stability/engine.py`).

**Why they lose:** the wide trend presets (32/33/34) bleed in chop — they
enter regime flips/ORB breaks and give back the whole move with wide stops.
Preset 11 (standard live envelope) simply lost its few trades that day
(e.g. the shakeout short class from §2, plus early longs into the reversal).

**Fixes:**

1. **Chop veto strength** — `LIVE_CHOP_VETO_MAX` (default 5.0; lower =
   stricter, e.g. 4.0) suppresses new entries in whipsaw periods.
2. **For trend presets:** tighten their stops (`trend_sl_atr_mult`,
   `trend_trail_atr_mult` in `risk/presets.py` for 32/33/34) so chop losses
   are smaller instead of −700.
3. **Acceptance check:** OFF here is the engine working correctly — it
   stopped allocating to losers. Fix the preset's edge, not the OFF rule.
4. Note the realized-only rule: profitable OPEN positions do not rescue a
   preset whose closed pnl is negative — it still goes OFF.

---

## 4. Case: bridge barely trades (1 closed + 1 open all day)

**Observed (Dec 28 replay):** the bridge executed exactly two things all
day: preset 13 (1 closed trade, −39.39) and preset 7 (open SELL from
10:00). Everything else stayed in the backtest layer.

**Mechanics** (`stability/engine.py`; the trade-count constants are now
env-overridable at import — restart required):

| Constant | Default | Env | Meaning |
|---|---|---|---|
| `STABILITY_MIN_TRADES_FOR_METRICS` | 1 | `STABILITY_MIN_TRADES_FOR_METRICS` | closed trades needed before metrics are computed; below this → `_insufficient_data` |
| `STABILITY_MIN_TRADES_OBSERVE` | 1 | `STABILITY_MIN_TRADES_OBSERVE` | ≥1 closed trade with pnl ≤ 0 → `OFF negative_total_pnl` |
| `STABILITY_MIN_TRADES_ACTIVATE` | 1 | `STABILITY_MIN_TRADES_ACTIVATE` | closed trades needed to be judged |
| `ROLLING_SHORT` | 3 | `STABILITY_ROLLING_SHORT` | closed trades before pf_20/wr_20 are real (below → `window_not_full`) |
| `PF_ACTIVATE` / `PF_STRONG` | 1.10 / 1.40 | — | profit-factor floors |
| `EXPECTANCY_ACTIVATE` | 0.0 | — | non-negative expectancy required |
| `MAX_ALLOWED_LOSS_STREAK` | 5 | `STABILITY_MAX_ALLOWED_LOSS_STREAK` | consecutive losses → OFF |
| `SCORE_SMOOTH_ALPHA` | 0.50 | — | score smoothing (higher = faster switching) |

**Sizing:** ACTIVE = 1.0× (pf20 ≥ 1.40 and confidence ≥ 0.50) else 0.50×;
WARNING = 0.25×; OBSERVE / OFF = 0.00×.

**Escape hatches built in:** an open position **in profit** promotes a
data-starved preset to WARNING (0.25×), and with a qualifying historical
edge to ACTIVE (0.5×). Presets that never open anything can never escape
OBSERVE — that is §1's problem feeding into this one.

**Fixes:**

1. Fix the signal starvation (§1) and the losses (§2/§3) first — the
   engine's OBSERVE/OFF behavior is mostly *consequence*, not cause.
2. If activation speed itself is the goal, lower the constants:
   `STABILITY_MIN_TRADES_FOR_METRICS` 3→1, `STABILITY_MIN_TRADES_ACTIVATE`
   3→1, `ROLLING_SHORT` 5→3. (Ask to have these made env-tunable.)

---

## 5. Gate-relaxation ladder (safe → aggressive)

Kill counts from the real Dec 29 funnel (2min, preset 11) per stage:

| Order | Filter | Knob | Kills (L/S) | Notes |
|---|---|---|---|---|
| 0 | volume confirmation | `LIVE_VOLUME_FILTER` | 23/16 | **removed by default**; re-enable to stop shakeout entries (§2) |
| 0 | slope acceleration | `LIVE_SLOPE_ACCEL_LOOKBACK` | 32/16 | **removed by default**; re-enable with 2+ for momentum quality |
| 0 | sideways EMA gap | `LIVE_SIDEWAYS_FILTER` | 1/3 | **relaxed (off) by default**; killed the 10:14 cross bar; re-enable with =1 |
| 1 | market-state TRANSITION | `LIVE_MARKET_STATE_GATE` | 3/8 | unblocks 10:26–10:58-type windows |
| 2 | HTF alignment | `LIVE_HTF_ALIGNMENT` | 0/0 | zero impact on that day; protective on divergent days |
| 3 | price vs EMAs | `LIVE_PRICE_POSITION` | 0/0 | zero impact that day |
| 4 | daily bias | `LIVE_DAILY_BIAS_GATE` | 0/0 | zero impact that day |
| 5 | regime router | `LIVE_REGIME_ROUTER` | — | removes counter-regime protection; last resort |
| — | EMA-order alignment | `require_ema_alignment` (config) | 7/11 | redundant with slope+HTF+regime; keep |
| — | chop veto / session window / ATR validity / cooldown / loss locks / MTF veto | — | — | **never remove** — hard safety |

**Rule of thumb:** relax one knob at a time, replay the recorded day, and
compare `execution_state` + `trades_<tf>.csv` before/after (see §6).

---

## 6. Verification procedure per change

1. Re-run the replay: `python scripts/run_replay.py --date <date> --start 09:15 --preset <n>`
   (all presets: drop `--preset`). ~36 min for the full day.
2. Diff `execution_state_<date>.json` (closed/open positions, realized pnl)
   and the preset's `trades_<tf>.csv` against the previous run.
3. Check the funnel trace for the stage kills:
   `TRADING_ENGINE_TRACE_PATTERNS=1` + DEBUG logging — every blocked bar
   names the failing stage (`blocked (entry-filter:volume)`, etc.).
4. Confirm the stability status moved: `preset_comparison_<date>_*.csv`
   `status` / `status_reason` / `size_multiplier` columns.

---

## 7. Knob quick reference

**Env knobs (`.env` or real environment; restart required):**

```
LIVE_VOLUME_FILTER=0|1           (default 0 = removed)
LIVE_SLOPE_ACCEL_LOOKBACK=0|N    (default 0 = removed)
LIVE_SIDEWAYS_FILTER=0|1         (default 0 = relaxed/off)
LIVE_REGIME_ROUTER=0|1           (default 1)
LIVE_MARKET_STATE_GATE=0|1       (default 1)
LIVE_EARLY_ENTRIES=0|1           (default 0; reversal gate)
LIVE_HTF_ALIGNMENT=0|1           (default 1)
LIVE_PRICE_POSITION=0|1          (default 1)
LIVE_DAILY_BIAS_GATE=0|1         (default 1)
LIVE_CHOP_VETO_MAX=<n>           (default 5.0)
LIVE_SESSION_ENTRY_START/END     (default 09:30 / 15:15)
LIVE_EMA_ALIGNMENT=0|1           (default 1; align stage)
LIVE_MIN_TRADES_FOR_RANKING=<n>  (default 5 from answers)
LIVE_REGIME_ADX_TREND_MIN=<n>    (default 22.0)
LIVE_REGIME_DI_SPREAD_MIN=<n>    (default 0.05)
LIVE_TF_MIN_TP_SL=<n>            (default 1.5; scalp/high-WR presets get 1.2)
```

**Config-only (answers file / template / `BacktestConfig`):**

```
avoid_sideways_market            (default True; live envelope now sets it
                                  from LIVE_SIDEWAYS_FILTER, default off)
require_ema_alignment            (default True)   — EMA-order alignment
min_range_atr_mult               (0 = off)
absolute_min_slope               (0 = off)
trend_strength_mult              (1.0 = no-op)
regime_adx_trend_min             (22.0)           — regime trend strength
regime_di_spread_min             (0.05)           — regime direction confirm
min_trades_for_ranking           (5, answers)     — best_tf ranking floor
selected_timeframes              (per-preset)     — scope TFs (see §1)
```

**Stability constants (`stability/engine.py`, env-overridable at import —
restart required):**

```
STABILITY_MIN_TRADES_FOR_METRICS   (default 1)
STABILITY_MIN_TRADES_OBSERVE       (default 1)
STABILITY_MIN_TRADES_ACTIVATE      (default 1)
STABILITY_IDEAL_TRADES             (default 15)
STABILITY_ROLLING_SHORT/MEDIUM/LONG (default 3 / 10 / 15)
STABILITY_MAX_ALLOWED_LOSS_STREAK  (default 5)
PF_ACTIVATE / PF_STRONG            = 1.10 / 1.40   (fixed)
EXPECTANCY_ACTIVATE                = 0.0           (fixed)
```

---

## 8. Summary of the four cases

| Case | Symptom | Root cause | Fix |
|---|---|---|---|
| 1. Presets 7/16 | 0 trades, `insufficient_data` | scalp presets on 15min + strict gates + TP/SL suitability skip | **DONE**: TF scope 1–5min, TP/SL floor 1.2 for scalp presets, volume/accel/sideways relaxed; further: market-state/router knobs |
| 2. Preset 13 | trades, stops out | shakeout entries without volume context | `LIVE_VOLUME_FILTER=1`; context guard |
| 3. Presets 11/32/33/34 | many trades, `OFF negative_total_pnl` | losing edge (chop / counter-move) | fix edge; stricter chop veto; tighter trend stops |
| 4. Bridge idle | 1 closed + 1 open all day | stability engine OBSERVE/OFF | fix 1–3 first; optionally lower stability thresholds |
