# reversalEarly.md — `ReversalEarlyGate` Deep Dive

Implementation reference for `src/trading_engine/strategies/reversal_early.py`
(late-entry fix, implemented 2026-12-29). Design rationale and rollout status
live in `docs/Download reversal.md`; this document explains exactly how the
code works, line by line.

---

## 1. The problem it solves

On 2026-12-29, preset 11 (Balanced Plus) on the **2-minute** timeframe
exported a SELL at **11:02 @ 25316.15**, although the bearish EMA 9/15
crossover and strong red candles printed at **10:14–10:24**. Re-running the
legacy pipeline on the recorded bars with the per-bar pattern trace showed
exactly which stages held the entry out:

| Bar (2min) | Candle | Legacy-path killer |
|---|---|---|
| 10:14 | Bearish Big Body (the cross bar) | `sideways` trend filter — EMA gap 0.45 < min 0.60 (inherent at any cross: the gap is ~0 there) |
| 10:24 | Bearish Engulfing | volume filter — 642,752 < threshold 1,360,313 |
| 10:42 / 10:52 | Bearish Engulfing | market-state gate — `TRANSITION` = WAIT |
| 11:00–11:02 | — | regime flips `TREND_DOWN`; everything passes → the late entry |

So the "late entry" is not one gate — it is the **stack** of quality filters
(trend alignment, volume, market state, regime router) each waiting for
confirmation, while the hard safety gates (chop veto, session window,
warmup, ATR validity) were never the problem.

`ReversalEarlyGate` fixes this by adding **one early entry per fresh EMA
crossover event** when the completed-bar evidence is strong and every hard
safety gate passes — bypassing only the *quality* filters for that single
bar.

---

## 2. Where it sits in the pipeline

`ema.py → EMAStrategy.generate_signals()` runs this chain per timeframe
sweep:

```
PatternDetector.detect            → candle labels (bullish/bearish_pattern)
RawCandidateExtractor.extract     → raw per-method candidates (shadow)
TrendFilters.apply                → directional filter chain (slope/align/
                                    sideways/strength/accel/htf/price/...)
EntryAssembler.apply              → alternative entries + regime engine
                                    (regime router veto happens HERE)
EntryGates.apply                  → volume / range / direction / ATR /
                                    daily-bias / market-state / session /
                                    rolling-chop veto
ReversalEarlyGate.apply  ◄──────  the new gate (only when enabled)
SignalBuilder.apply               → entry masks → df["signal"] rows
ExitPlanner.apply                 → SL/TP levels
(backtester)                      → MTF veto, loss lock, fills, position mgmt
```

Placement matters:

* **After `EntryGates`** — the gate sees the final `chop_veto` column and the
  `ctx.win_start`/`ctx.win_end` session-window locals, so the hard gates it
  re-checks are the *same* ones the normal path just applied.
* **Before `SignalBuilder`** — re-instated bars flow through the exact same
  signal assembly, SL/TP planning and cooldown as normal entries. Nothing
  downstream needs to know the entry was "early".
* **After the regime router** — the router already deleted counter-regime
  candidates from `long_entry`/`short_entry`; the gate deliberately ignores
  that deletion (see §7 for the safety trade-off).

---

## 3. Method-by-method walkthrough

### 3.1 `_crossover_mask(fast, slow, bearish)`

```python
cross = ((fast < slow) & (fast.shift(1) >= slow.shift(1))) if bearish else \
        ((fast > slow) & (fast.shift(1) <= slow.shift(1)))
```

* Detects the **exact bar** where the fast EMA crosses the slow EMA.
* Uses `shift(1)` only — strictly backward-looking, compliant with the
  engine's negative-shift (lookahead) ban.
* The first bar is NaN-shifted → `fillna(False)`.
* Bearish = fast crosses **below** slow; bullish = fast crosses **above**.

### 3.2 `_event_state(df, direction)` → `(event_id, event_age)`

```python
idx   = pd.Series(df.index, index=df.index, dtype="int64")
start = idx.where(cross).ffill()          # index of the last cross bar
age   = idx - start                       # completed bars since that cross
event_id = start.map(lambda i: f"{direction}:{i}" if pd.notna(i) else "")
```

* `cross` is True only on cross bars. `idx.where(cross).ffill()` forward-fills
  the cross-bar index over every following bar, so each bar knows which
  crossover event it belongs to.
* `age` counts completed bars since the cross. On the cross bar itself
  `age == 0`.
* `event_id` is deterministic (`SHORT:37`, `LONG:112`, …). In the Dec 29
  2-minute frame the bearish cross bar was index 37 (10:14), so the event id
  was `SHORT:37`.
* Bars before any cross get `NaN` start → `event_id == ""` → never eligible.

### 3.3 `_evidence(df, direction, config)` — three ANDed conditions

For the **SHORT** side (bullish is the exact mirror):

**(a) Candle evidence** — `label_candle | raw_candle`

```python
label = df["bearish_pattern"].str.strip().str.lower()
label_candle = label.isin(("bearish engulfing", "bearish big body"))

body      = (open - close).clip(lower=0.0)          # red body size
close_loc = (close - low) / (high - low)            # 0 = closed at low
raw_candle = (close < open)
           & (body / atr >= reversal_body_atr_min)  # default 0.5
           & (close_loc <= 0.25)                    # closed in bottom quarter
```

* Primary path: the engine's own `PatternDetector` label (Engulfing / Big
  Body). This reuses validated detector logic instead of re-deriving candles.
* Fallback path: a raw big red candle with the close in the bottom 25% of
  the bar range. `close_loc.fillna(1.0)` makes a doji-like zero-range bar
  **fail** the location check (safe default).

**(b) Slope already turning** — `slope_ok`

```python
(ema_fast.diff() / atr < -reversal_min_slope_atr)   # default 0.05 ATR/bar
& (ema_slow.diff() <= 0)                            # slow EMA not opposing
```

* The fast EMA must already be falling at ≥ 0.05 ATR per bar (ATR-normalised,
  so it is comparable across volatility regimes).
* The slow EMA must not be rising (`<= 0`). This is the "confirmation lite"
  condition that replaces the full trend-filter chain.

**(c) Not over-extended** — `not_extended`

```python
(ema_fast - close) / atr <= reversal_max_extension_atr   # default 2.5
```

* Prevents chasing a move that has already travelled too far below the fast
  EMA (a classic late-chase killer). Default 2.5 ATR (looser than the 1.5
  hypothesis in `Download reversal.md` — verified that the 10:16 bar sat
  2.09 ATR away, which the stricter value would have wrongly rejected).

The AND result:

```python
(label_candle | raw_candle) & slope_ok & not_extended
```

with deliberate NaN defaults: `raw_candle.fillna(False)` (fail), `slope_ok.
fillna(False)` (fail), `not_extended.fillna(True)` (**pass** — missing ATR
should not silently veto; the separate ATR-validity hard gate catches truly
bad ATR).

**Dec 29 numbers at 10:14 (2min):** label = Bearish Big Body ✓ · fast slope
−0.30 ATR/bar ✓ · slow slope −0.17 ✓ · extension 1.20 ATR ✓ → evidence True.
At 10:16: label ✓ · slope ✓ · extension 2.09 ≤ 2.5 ✓ → also True. At 10:20:
no candle label and body 0.18 ATR < 0.5 → False.

### 3.4 `_hard_gate_ok(df, ctx, direction)` — what the gate re-checks

```python
ok = True
ok &= ~chop_veto          # only if reversal_respect_chop_veto (default True)
ok &= ~is_warmup
ok &= ~is_forming
ok &= ~is_partial_session
ok &= ohlc_valid
ok &= atr.notna() & (atr > 0)
ok &= inside [session_entry_start, session_entry_end)   # ctx.win_start/end
ok &= allow_short / allow_long                          # direction enablement
ok &= ~pattern in blocked_patterns
```

* **Deliberately absent** (the "bypass" set): trend slope/alignment,
  `sideways` gap, volume confirmation, `market_state` (TRANSITION), regime
  router. These are the quality filters that produced the 48-minute delay.
* **Still enforced downstream** (not re-checked here, but applied later in
  the same sweep): signal cooldown (SignalBuilder), warmup/forming signal
  suppression (ema.py), SL/TP validation (ExitPlanner), the backtester's
  MTF veto, same-direction loss locks, position/risk limits, one-position-
  per-timeframe.
* Session window reads `ctx.win_start`/`ctx.win_end` (set by `EntryGates`
  when it ran) and falls back to `config.session_entry_start/end` — same
  contract as `EntryGates`.

### 3.5 `apply(ctx)` — composition and re-instatement

```python
if not get_boolean(config, "reversal_early_enabled", False):
    return ctx                                   # zero-cost no-op when off

for direction in ("LONG", "SHORT"):
    event_id, age = _event_state(df, direction)
    alive    = (age >= 0) & (age <= max_age) & (event_id != "")
    evidence = _evidence(df, direction, config)
    gates    = _hard_gate_ok(df, ctx, direction)
    candidate = alive & evidence & gates
    if one_entry_per_event:
        candidate &= (candidate.groupby(event_id).cumsum() == 1)
    added |= candidate

ctx.long_entry  |= added_long
ctx.short_entry |= added_short
df["reversal_early_entry"] = added_long | added_short      # audit column
ctx.funnel.snap("reversal_early", ctx.long_entry, ctx.short_entry)
```

* `alive`: event age 0..`reversal_max_cross_age_bars` (default 5 bars =
  10 minutes on 2min). **This is the expiry / late-entry protection**: once
  an event is older than the window it can never fire — a later confirmed
  regime flip cannot revive it.
* `candidate.groupby(event_id).cumsum() == 1` keeps **only the first**
  qualifying bar per event — a pure pandas vectorised "one entry per event"
  with no Python loop and no state carried between sweeps (important: each
  sweep is a full re-run over history, so the gate must be deterministic and
  idempotent).
* Re-instatement is a plain boolean OR into the existing entry masks —
  additive, never destructive. When the flag is off, `apply` returns before
  touching anything, so **existing backtests are byte-identical**.

---

## 4. What happens downstream of a re-instated bar

A re-instated bar is indistinguishable from a normal signal by design:

1. **SignalBuilder** writes `signal=-1`, `entry_price=close`,
   `pattern=bearish_pattern`, `signal_reason=SELL:scalp:...`, and applies the
   **cooldown** suppressor (live default 2 bars) and the pattern blocklist.
2. **ExitPlanner** computes SL/TP from ATR (preset 11: SL 1.2×ATR, TP 2×ATR).
3. **Backtester** (`backtest_entries.py`) applies, for every signal:
   * MTF veto (5min/15min anchors) — a reversal entry still has to pass this;
   * same-direction loss lock (live: 2 losses → 60-minute lock);
   * SL/TP sanity checks;
   * **one open position per timeframe** — this is what stops the later
     11:02 engulfing from duplicating a live reversal position.

Verified end-to-end on the recorded bars: flag ON → backtester opens
**SELL 10:14 @ 25365.60** and holds it through 11:06; the 11:02 signal is
ignored because the position is already open.

---

## 5. Bar-by-bar replay (2min, 2026-12-29, flag ON)

| Bar | Event age | Candle | Evidence | Hard gates | Outcome |
|---|---|---|---|---|---|
| 10:14 | 0 | Bearish Big Body | slope ✓, ext 1.20 ✓ | clean (chop False) | **SELL 25365.60** |
| 10:16 | 1 | Big Body | ✓ (ext 2.09 ≤ 2.5) | clean | blocked — one entry per event |
| 10:20–10:22 | 3–4 | none | body < 0.5 ATR | — | no evidence |
| 10:24 | 5 | Engulfing | ✓ | clean | blocked — event already consumed |
| 10:26–10:58 | >5 | several | — | — | **event expired** — no revival |
| 11:02 | 14 | Engulfing | — | — | normal path signals, but position already open → no duplicate |

---

## 6. Configuration surface

`BacktestConfig` (defaults):

```python
reversal_early_enabled: bool = False        # master switch (live: LIVE_EARLY_ENTRIES)
reversal_max_cross_age_bars: int = 5        # event expiry window (bars)
reversal_body_atr_min: float = 0.5          # raw-candle fallback body size
reversal_min_slope_atr: float = 0.05        # fast-EMA slope turning, ATR/bar
reversal_max_extension_atr: float = 2.5     # max |close − fast EMA| in ATR
reversal_one_entry_per_event: bool = True
reversal_respect_chop_veto: bool = True
```

`config/schema.json` declares all seven keys with bounds (bools, ints,
non-negative floats). The live envelope in `risk/presets.py` maps:

```python
reversal_early_enabled = LIVE_EARLY_ENTRIES   # "0"/absent → off, else on
```

Activation: add `LIVE_EARLY_ENTRIES=1` to the project `.env` (or set the OS
environment variable) and restart the live run. A real environment variable
wins over `.env`.

Related live-envelope knobs (same file, all default-safe):

| Knob | Default | Effect |
|---|---|---|
| `LIVE_REGIME_ROUTER` | `1` | `0` disables the counter-regime entry veto |
| `LIVE_MARKET_STATE_GATE` | `1` | `0` disables the TRANSITION/SIDEWAYS gate |
| `LIVE_VOLUME_FILTER` | `0` | volume confirmation **removed** by default; `1` re-enables |
| `LIVE_SLOPE_ACCEL_LOOKBACK` | `0` | slope-acceleration **removed** by default; `2+` re-enables with that lookback |
| `LIVE_EARLY_ENTRIES` | `0` | `1` enables this reversal-early gate |

---

## 7. Safety guarantees and trade-offs

**Guarantees**

* Default OFF — existing backtests, replays and live runs are unchanged.
* No lookahead: only `shift(1)`, `diff()`, `ffill()` on already-completed
  bars; passes the engine's negative-shift ban.
* Deterministic and idempotent: full-history re-sweeps (the live run
  re-backtests every minute) reproduce the same early entry — event ids are
  derived from bar indices, not wall-clock state.
* Hard safety gates intact (chop veto, session, warmup, forming, ATR/OHLC,
  direction, blocklist at the gate; cooldown, loss locks, MTF veto, risk
  rules downstream).
* Late-entry protection: expiry (`max_cross_age_bars`) + one-entry-per-event
  + the backtester's single-position-per-timeframe rule.

**Deliberate trade-offs**

* The gate bypasses the *quality* filters (trend alignment, volume, market
  state, regime router) for one bar per event. That is exactly the "V2
  counter-regime early execution" tier in `Download reversal.md` — it must
  be validated on replay/out-of-sample data before live use.
* Evidence is label/slope/extension based; DI-pressure was deliberately
  dropped (the 10:14 bar failed it while ADX was still falling). Add it back
  behind a flag if backtests justify it.
* The event state is recomputed per sweep rather than persisted across
  restarts — sufficient for the re-backtest flow, but the P1 candidate-audit
  work (`crossover_event_id`, `first_candidate_at`, …) remains open.

---

## 8. Tests

`tests/unit/test_reversal_early.py` (12 tests): short re-instatement on a
fresh cross; one-entry-per-event; expired events never revive; chop veto
blocks but the next bar can fire; warmup blocked; no cross → no entry;
bullish mirror; flag-off no-op; direction disable; blocklist; extension
limit; session window.
