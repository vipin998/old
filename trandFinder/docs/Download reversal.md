# reversal.md — trandFinder Early Reversal and Late-Entry Prevention Plan

**Status:** Implemented (opt-in) on 2026-12-29 behind `reversal_early_enabled`
(live env knob `LIVE_EARLY_ENTRIES`; **default OFF**).  Implemented scope:
`strategies/reversal_early.py` (`ReversalEarlyGate` in the legacy signal
path), config keys in `BacktestConfig` + `config/schema.json`, the live
envelope knob in `risk/presets.py`, and unit tests in
`tests/unit/test_reversal_early.py`.  The operational facts below were
re-verified against the repository and the `live_feed_20261229` exports on
2026-12-29.  Out-of-sample validation (§10/§11) is still pending.  
**Strategy:** NIFTY EMA 9/15, 2-minute execution example; applies to live and historical replay.  
**Goal:** Recognize a developing reversal earlier without automatically trading every countertrend EMA crossover, weakening hard safety gates, or duplicating orders.

## 1. Problem and evidence

The supplied December 29 trace for preset **11 (Balanced Plus)**, selected `best_tf=2min`, reports a bearish EMA crossover around **10:14** and an exported SELL at **11:02**, entry **25316.15**. The elapsed interval is **48 minutes**. The reported 10:16 close was **25340.40**, a **24.25-point** difference from the exported entry; this is not a proven achievable entry-price improvement or options P&L.

| Time (2-minute labels) | Reported event | Reported blocking reason |
|---|---|---|
| 10:14 | EMA 9 below EMA 15, bearish big body | `REGIME_ROUTER` |
| 10:16 | Another bearish candle, close 25340.40 | `REGIME_ROUTER` |
| 10:20–10:24 | Bearish engulfing/breakout candidates | `EARLY_ENTRY_DISABLED` |
| 10:26–10:58 | Repeated short candidates, transition regime | `MARKET_STATE_TRANSITION` |
| 11:00 | Regime TREND_DOWN, STRONG_DOWNTREND, stronger ADX/HTF | STRONG candidate allowed |
| 11:02 | Bearish engulfing, SELL 25316.15 | Exported trade |

**Verification notes (2026-12-29, against `signals_2min.csv` / `trades_*.csv` of the same run):** The 2-minute cross at 10:14 is confirmed (`ema_fast` 25385.42 below `ema_slow` 25385.86). The decision-engine (shadow) reasons were `REGIME_ROUTER` through 10:18, `EARLY_ENTRY_DISABLED` 10:20–10:24, `MARKET_STATE_TRANSITION` 10:26–10:58, STRONG at 11:00, entry at the 11:02 close. Re-running the exact legacy pipeline on the recorded bars (per-bar pattern trace) shows the **legacy** trade path was killed by different stages: 10:02 `align`, 10:14 **`sideways` trend filter** (EMA gap 0.45 < min 0.60 - inherent at the cross bar), 10:24 **volume filter** (642,752 < threshold 1,360,313), 10:42/10:52 **`marketstate`** (TRANSITION), and 11:02 passed everything - hence the late entry. With the reversal-early gate enabled, the same pipeline signals **SELL at 10:14 @ 25365.60** and the full backtester holds that position through 11:06 (the 11:02 duplicate cannot open - one position per timeframe). The 1-minute leg is **verified**: `trades_1min.csv` shows a Breakout SELL at 10:16 @ 25340.40, still open at the 11:27 snapshot (+49.27). The feed gap is confirmed: no `preset_comparison_*.csv` between 10:08:11 and 10:30:11, and the session that published these trades was created at **10:27:04** (`session_id 7ed5743e44b7`). Note the live feed deletes older `run_*` directories (only the last ~3 remain), so earlier per-run exports disappear from disk even while the session continues. Still verify the raw tick stream, persisted state and restart reconstruction before attributing the full 48-minute delay to strategy gates alone.

## 2. Root cause: overlapping confirmation policies

- **Regime router:** A short candidate can be blocked while `regime_dir=+1` (prior uptrend). Verified mechanics (`entry_assembler.py`): the router is **direction-based**, not name-based — it blocks `regime_valid & regime_dir == ±1`, so it also applies inside `TRANSITION` when the EMA-gap direction is ±1 — and it is computed **per entry timeframe** (`signals_2min.csv` vs `signals_1min.csv` diverged on 10:16).
- **Early-entry policy:** EARLY-stage candidates are recorded but not executable when early entry is disabled (`early_entries_enabled=False`; gated on `section18_early_entry=True`).
- **Market-state gate:** When enabled, `TRANSITION` can suppress new entries until established trend confirmation (`entry_gates.py`: TRANSITION -> WAIT, suppresses all entries).
- **Selection/publishing:** Even if another timeframe enters earlier, the selected `best_tf` and execution-state publication determine what the bridge sees.

**Control knobs added/verified 2026-12-29:** the live envelope in
`src/trading_engine/risk/presets.py` now reads `LIVE_REGIME_ROUTER` (default
on; `0/false/no/off` disables the router for all non-trend presets; presets
32/33/34 still force it on by design). `LIVE_MARKET_STATE_GATE` gates the
five-state market-state gate. Volume confirmation and the slope-acceleration
gate are **removed from the live path by default** (user-requested):
`LIVE_VOLUME_FILTER=1` re-enables the volume filter and
`LIVE_SLOPE_ACCEL_LOOKBACK=2+` re-enables the acceleration gate (the
trend-filters resolver was fixed so a `0` lookback actually disables it).
All knobs are read from the environment or the project `.env` at
preset-build time and require a restart of the live run.

**Design correction:** Centralize the entry-type permission policy. Preserve independent evidence from each component, but do not allow multiple components to silently delete the same candidate without an auditable reason. The above knobs make single gates controllable, but do **not** simply disable `LIVE_MARKET_STATE_GATE`, `LIVE_REGIME_ROUTER` and chop protection globally and call it an early-reversal feature — that removes safety without adding any reversal-specific evidence.

## 3. Three entry types

| Entry type | Meaning | Default policy |
|---|---|---|
| `REVERSAL_EARLY` | New countertrend EMA crossover with strong candle/momentum evidence | Shadow only, non-executable |
| `TREND_CONFIRMED` | Execution trend and primary HTF/regime aligned | Existing hard gates and risk rules |
| `TREND_CONTINUATION` | Fresh pullback/breakout in established aligned trend | Existing method-specific gates |

The **entry type** is separate from per-candidate `signal_stage` (`EARLY`, `CONFIRMED`, `STRONG`, `REJECTED`, `NO_SIGNAL`) and from the existing event-driven `EarlyEntryState` lifecycle (`WATCH`, `READY`, `TRIGGERED`, `CONFIRMED`, `REJECTED`, `EXPIRED`). Do not equate these enums or introduce a second independent state machine.

## 4. Early bearish reversal evidence (experimental)

Calculate only from information available at the completed decision bar. Use positive finite ATR and closed candles for executable decisions.

```python
bearish_cross = (
    (ema_fast < ema_slow)
    & (ema_fast.shift(1) >= ema_slow.shift(1))
)

bearish_slope = (
    (ema_fast.diff() / atr < -0.05)
    & (ema_slow.diff() / atr < 0)
)

body = (close - open_).abs()
bar_range = (high - low).where((high - low) > 0)
body_atr_ratio = body / atr.where(atr > 0)
close_location = (close - low) / bar_range

bearish_candle = (
    (close < open_)
    & (body_atr_ratio >= 0.50)
    & (close_location <= 0.25)
)

bearish_pressure = (
    (exec_di_spread < -0.05)
    & (exec_adx.diff() > 0)
)

not_extended = ((ema_fast - close) / atr <= 1.5)

bearish_reversal_evidence = (
    bearish_slope & bearish_candle & bearish_pressure & not_extended
)
```

These values are **starting hypotheses**, not optimized NIFTY thresholds. The crossover and evidence need not occur on the same bar: use the existing early-entry lifecycle to retain a crossover event for a configurable confirmation window. Mirror the conditions for bullish reversals. Avoid classifying a single red candle as a reliable trend reversal.

### Implemented evidence (differs from the hypothesis above)

`ReversalEarlyGate` uses, per completed bar:

* fresh bearish/bullish EMA crossover opened the event (`reversal_max_cross_age_bars`, default 5 bars),
* strong candle: detector label `Bearish/Bullish Engulfing` or `Big Body`, or a raw body/ATR >= `reversal_body_atr_min` (0.5) with close location <= 0.25,
* fast EMA slope already turning (`reversal_min_slope_atr`, default 0.05 ATR/bar) with slow EMA not opposing,
* not over-extended: |close - ema_fast| <= `reversal_max_extension_atr` (default 2.5 ATR - looser than the 1.5 hypothesis so the 10:16-type bar also qualifies).

DI-pressure was deliberately dropped from the implemented evidence (the 10:14 bar failed it while ADX was still falling); add it back behind a flag if backtests justify it.

### Proposed initial parameters

```python
reversal_early_enabled = False          # shadow-only initially
reversal_confirmation_bars = 3          # 3 x 2min = 6min
reversal_fast_slope_atr_min = 0.05
reversal_body_atr_min = 0.50
reversal_di_spread_min = 0.05
reversal_max_extension_atr = 1.50
reversal_max_cross_age_bars = 5         # 10min on 2min TF
reversal_one_entry_per_event = True
reversal_require_closed_bar = True
reversal_respect_chop_veto = True
reversal_require_risk_approval = True
```

Do not add duplicate configuration keys before reconciling with the verified existing ones: `early_entries_enabled` (default `False`), `section18_early_entry` (default `True`), `section18_early_entry_allow_provisional` (default `True`) and `section18_early_entry_expiry_bars` (default `3`) in `BacktestConfig` (lines ~1195 and 1243–1245) and `config/schema.json` (lines 166, 215–217, plus the cross-check `early_entries_requires_section18_early_entry` at 366–370). The `EarlyEntryState` lifecycle (`WATCH -> READY -> TRIGGERED -> CONFIRMED` with terminal `REJECTED`/`EXPIRED`) already exists in `strategies/early_entry.py` — reuse it for the crossover confirmation window instead of adding a parallel state machine. Keep all new behavior disabled in live until validated.

## 5. Crossover confirmation window and event identity

Example for a 2-minute timeframe:

1. **10:14:** Closed-bar bearish crossover creates a unique reversal event.
2. **10:16–10:20:** Check completed candles for bearish body, ATR slope, DI pressure and acceptable extension.
3. **After 3 completed confirmation bars:** Expire the original crossover opportunity if it has not met the rules.
4. **Later confirmed trend:** Do not reactivate the expired crossover. A new independent pullback/breakout may qualify.

Proposed deterministic event key:

```text
instrument | timeframe | crossover_bar_end_IST | direction | strategy_config_version
```

Persist the event ID and its state across restarts. Limit initial reversal entry to **one per event**; do not create repeated orders when market state moves from TRANSITION to TREND_DOWN. Define whether the crossover bar itself counts toward the 3-bar window and test exact expiry boundaries.

## 6. Stage-aware context policy, without unsafe bypasses

| Context for SELL | Raw reversal evidence | Proposed action |
|---|---|---|
| `TREND_UP`, weak reversal evidence | Weak | Reject |
| `TREND_UP`, strong reversal evidence | Strong | Record countertrend candidate, shadow only |
| `TRANSITION`, bearish evidence | Strong | EARLY candidate, conditional future policy |
| `TREND_DOWN`, bearish evidence | Strong | Eligible for confirmed path subject to gates |
| `RANGE` / repeated EMA whipsaws | Any | Reject or separately tested range strategy |
| Active hard chop veto | Any | Record but **do not execute** |

**Hard execution gates must remain effective:** forming/incomplete candle, invalid OHLC/ATR, warmup, session/opening restrictions, hard chop veto, cooldown, duplicate-event protection, position/risk limits and ledger consistency. A stage-aware router may treat neutral/transitional evidence differently from an opposing established trend, but it must never silently override these gates.

Separate fields:

```text
candidate_direction
entry_type
entry_method
signal_stage
early_entry_state
candidate_eligible
signal_executable
signal_block_reason
legacy_signal
proposed_signal
signal
```

Only the final, parent-validated `signal` may influence execution. Shadow proposals cannot reach Dhan orders or the option bridge.

## 7. Late-entry protection

A confirmed regime flip must not revive an old crossover entry. Track:

- `crossover_event_id`
- `bars_since_cross`
- `price_move_since_cross_atr`
- `entry_distance_ema_atr`
- `first_candidate_at`, `first_eligible_at`, `first_executable_at`

**Implemented (V1):** `reversal_one_entry_per_event=True` (only the first
qualifying bar of an event may enter) and `reversal_max_cross_age_bars`
(expired events can never re-fire).  The backtester's
single-open-position-per-timeframe rule additionally prevents a later
confirmed signal (e.g. the 11:02 engulfing) from duplicating a live reversal
position.  **Not yet implemented:** price-based staleness
(`price_move_since_cross_atr > 1.5`) and the `first_*_at` audit fields.

Illustrative rule **only for crossover-derived entries**:

```python
late_crossover = (
    (bars_since_cross > 5)
    | (price_move_since_cross_atr > 1.5)
)
```

For a bearish crossover, define `price_move_since_cross_atr` as the favorable fall from the crossover reference price divided by an explicitly chosen positive ATR (e.g. ATR at crossover); do not use a future ATR or a sign-ambiguous absolute move. Treat stale crossover entries as expired; do **not** globally block independent pullback or continuation entries.

## 8. Restart and feed-gap recovery

Before changing entry permissions, test the reported 10:08–10:27 feed gap:

1. Restore and reconcile last completed bars and any corrected OHLC values.
2. Restore EMA crossover event IDs, confirmation window, `EarlyEntryState`, cooldown and last-entry records.
3. Restore execution ledger and broker positions; prevent duplicate orders.
4. Reconstruct missing bars only from verified tick/REST data; mark unknown intervals invalid.
5. Compare recovered live signals with replay from the same tick stream.
6. Never treat a historical crossover as a fresh event after restart.

Required diagnostics:

```text
feed_gap_detected
state_restored
reversal_event_restored
reversal_event_expired
recovery_bar_count
snapshot_revision
feature_available_at
```

## 9. Implementation map

| File | Change |
|---|---|
| `src/trading_engine/strategies/reversal_early.py` | **DONE 2026-12-29** - `ReversalEarlyGate`: crossover events, evidence, hard-gate check, one-entry-per-event, expiry; re-instates entries into the legacy path |
| `src/trading_engine/strategies/ema.py` | **DONE 2026-12-29** - gate invoked after `EntryGates` when `reversal_early_enabled=True` |
| `src/trading_engine/risk/presets.py` | **DONE 2026-12-29** - live envelope knob `LIVE_EARLY_ENTRIES` (default off) |
| `src/trading_engine/models/backtest_config.py`, `config/schema.json` | **DONE 2026-12-29** - `reversal_*` keys with bounds |
| `tests/unit/test_reversal_early.py` | **DONE 2026-12-29** - unit tests (evidence, one-per-event, expiry, chop, warmup, session, direction, blocklist, extension, flag-off no-op, bullish mirror) |
| `src/trading_engine/strategies/candidate_extraction.py` | Raw crossover/reversal candidates before restrictive filters (shadow audit; pending) |
| `src/trading_engine/strategies/early_entry.py` | Reuse lifecycle, expiry and deterministic event IDs (pending) |
| `src/trading_engine/strategies/signal_decision_engine.py` | Classify entry type, stage, conflict and eligibility (pending) |
| `src/trading_engine/strategies/entry_assembler.py` | Expose regime-router veto evidence without deleting raw candidate |
| `src/trading_engine/strategies/entry_gates.py` | Centralize policy interaction; retain hard vetoes |
| `src/trading_engine/strategies/pattern_eligibility.py` | Evaluate method-specific candle/extension quality |
| `src/trading_engine/strategies/signal_builder.py` | Preserve original entry method, reasons and final executable signal |
| `src/trading_engine/engine/section18_runtime.py` | Persist/recover lifecycle; shadow audit |
| `src/trading_engine/engine/live_feed_runner.py` | Feed-gap and restart recovery diagnostics |
| `src/trading_engine/models/backtest_config.py`, `config/schema.json` | Validate new keys, bounds and cross-parameter dependencies |
| `src/trading_engine/risk/presets.py` | Live-envelope env knobs (`LIVE_REGIME_ROUTER`, `LIVE_MARKET_STATE_GATE`, ...); wire any new policy knob here **or** in schema, never in both places |

Check actual signatures and code paths before editing; preserve the existing legacy path behind flags.

## 10. Test plan and acceptance criteria

### A. Deterministic scenario tests

- 10:14 crossover creates exactly one event; 10:16 strong candle can confirm within the window.
- No qualifying candle by expiry produces `EXPIRED`, not a delayed entry at 11:02.
- `TREND_UP` conflict and `TRANSITION` record candidates without automatically executing.
- `CHOP_VETO`, forming bar, invalid ATR, session/risk veto and cooldown always block execution.
- Multiple bearish candidates during the same crossover do not create duplicate entries.
- A new pullback after crossover expiry remains independently eligible.
- Bullish mirror, threshold boundaries, zero ATR and missing HTF cases are covered.
- 1-minute versus 2-minute candidate and selected `best_tf` publication behavior is explicit.

### B. Replay/live parity tests

- Replay December 29 from recorded ticks, including the feed gap and restart.
- Compare `signals_1min.csv`, `signals_2min.csv`, candidate audit, `open_positions_all_presets.csv`, ledger and execution-state history.
- Verify bar labels, completion time, HTF availability, event restoration and final published state.
- With reversal flags disabled, preserve legacy signals, trades, SL/TP, P&L and output schemas (except separately approved correctness fixes).

### C. Shadow comparison

Compare three variants:

| Variant | Behavior |
|---|---|
| V0 | Current strategy |
| V1 | Early reversal detection, shadow only |
| V2 | Conditional early execution under separately approved risk policy |

Metrics: crossover-to-candidate latency, candidate-to-executable latency, entry price, false reversal frequency, stop-loss rate, MAE/MFE, drawdown, net expectancy after option spread/slippage/fees/taxes, performance in TRANSITION/RANGE, and restart parity.

**Do not approve V2 simply because it enters earlier.** Require chronological out-of-sample improvement in net expectancy and risk, no new safety violations and paper-trading validation.

## 11. Rollout order

**Implemented 2026-12-29:** P1 items 3 and 5 (reversal-early gate, one-entry-per-event + expiry) in the legacy path, opt-in and default OFF.  Remaining order:

1. **P0:** Investigate feed gap/restart and validate raw 1m/2m timestamps.
2. **P0:** Add crossover-event age, veto reasons and candidate audit; no live signal change.
3. **P1:** ~~Implement `REVERSAL_EARLY` in existing candidate/early-entry infrastructure, shadow only.~~ **DONE in legacy path (opt-in).**
4. **P1:** Implement centralized entry-type policy and hard-gate invariants.
5. **P1:** ~~Add expiry/late-crossover rule and one-entry-per-event guard.~~ **DONE (expiry + one-per-event; price-staleness rule pending).**
6. **P1:** Run deterministic simulator and recorded-tick replay, including 10:14–11:02 timeline.  (2026-12-29 repro on recorded bars: flag ON => SELL 10:14 @ 25365.60, position held through 11:06; flag OFF => unchanged 11:02 entry.)
7. **P2:** Evaluate separately on out-of-sample NIFTY sessions with realistic option costs.
8. **P2:** Enable conditional early execution only after explicit approval, paper validation and rollback readiness (`LIVE_EARLY_ENTRIES=1`).

## Definition of done

The system can explain every blocked reversal candidate and its timing; an expired crossover cannot reappear as a late crossover entry; independent continuation setups remain possible; all hard safety gates remain intact; restarts do not duplicate or erase events; and new execution policies are disabled until replay, shadow, out-of-sample and paper-trading acceptance tests pass.
