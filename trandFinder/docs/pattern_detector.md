# PatternDetector — In-Depth Walkthrough

A line-by-line deep dive into
`src/trading_engine/strategies/pattern_detector.py` — the component that
detects the six core candle patterns (Pin Bar / Engulfing / Big Body, bull and
bear) and then applies two "clearing" filters (extension-from-EMA and ATR
floor) that blank out patterns likely to be noise or exhaustion rather than
entries.

> **Implementation status (Phases 1–4 of `docs/improvment_implimentation.md`):**
> config reads are typed with zero-safe defaults (`pattern_position_atr_mult`
> canonical default **1.5**); raw labels, six `*_detected` flags, rejection
> reasons and clearing diagnostics are additive (`preserve_raw_patterns=True`,
> `pattern_diagnostics_enabled=True`); OHLC/ATR validity guards are enforced
> (approved P0-04/P0-15 fixes); v2 cross-session engulfing is behind
> `pattern_detector_v2_enabled`. With those behaviour flags off, legacy labels
> are unchanged for valid OHLC/ATR bars.

---

## 1. Purpose and position in the pipeline

`PatternDetector` is the **first stage of the entry pipeline** inside the EMA
strategy sweep (`strategies/ema.py`):

```
IndicatorEngine.compute       → ema_fast, ema_slow, slopes, atr
PatternDetector.detect        → bullish_pattern / bearish_pattern (+ raw/diag columns)  ← this file
RawCandidateExtractor.extract → ctx.raw_methods / raw_pattern_long/short (flag/shadow gated)
TrendFilters.apply            → up / down trend masks
EntryAssembler.apply          → base entry (trend + pattern) + alt. methods
EntryGates.apply              → market-state / session / chop veto
SignalDecisionEngine.evaluate → shadow stages / arbitration / diagnostics (flag-gated)
SignalBuilder.apply           → final `signal`, pattern labels, reasons
```

It answers one question per bar: **"is there a high-quality, fresh candle
pattern here?"** — "fresh" meaning not stretched too far from the fast EMA and
not in a dead-volatility regime.

---

## 2. Interface

```python
class PatternDetector:
    @staticmethod
    def detect(df, config) -> pd.DataFrame
```

- **Mutates `df` in place** (adds the legacy label columns plus the additive
  evidence/diagnostic columns listed below) and also returns it — so callers
  can chain. The `(df, config)` signature is the legacy entry point; new
  pipeline components (`RawCandidateExtractor`, `SignalDecisionEngine`,
  `PatternEligibilityEvaluator`) use ctx-based APIs (`apply(ctx)` /
  `evaluate(ctx)`).
- **Required input columns:** `open`, `high`, `low`, `close`, `atr`,
  `ema_fast`. The last two are produced by `IndicatorEngine.compute` in
  `strategies/ema.py` immediately before the detector call. Calling the
  detector standalone without them raises `KeyError`. `datetime` is optional
  but required for v2 same-session engulfing.
- **Legacy output columns** (always written; byte-compatible for valid
  OHLC/ATR bars):
  - `bullish_pattern` ∈ `""`, `"Bullish Pin Bar"`, `"Bullish Engulfing"`,
    `"Bullish Big Body"`
  - `bearish_pattern` ∈ `""`, `"Bearish Pin Bar"`, `"Bearish Engulfing"`,
    `"Bearish Big Body"`
- **Raw evidence columns** (`preserve_raw_patterns=True`, default):
  - `bullish_pattern_raw` / `bearish_pattern_raw`: full geometric labels
    **before** clearing (still empty on invalid-OHLC bars).
  - `bull_pin_detected`, `bull_engulfing_detected`, `bull_big_body_detected`,
    `bear_pin_detected`, `bear_engulfing_detected`, `bear_big_body_detected`:
    raw per-pattern detection gated by OHLC validity.
- **Diagnostic columns** (`pattern_diagnostics_enabled=True`, default):
  - `bullish_pattern_rejection_reason` / `bearish_pattern_rejection_reason`:
    `|`-joined reason codes (see §4.8).
  - `bull_position_cleared`, `bear_position_cleared`, `bull_atr_cleared`,
    `bear_atr_cleared`: independent sequential clearing flags.
  - `ohlc_valid`: finite and internally consistent OHLC geometry.
  - `bullish_pattern_valid` / `bearish_pattern_valid`: legacy label present.
- With both additive flags `False`, the output columns are exactly the two
  legacy columns (legacy parity).

Volume is **not** used by the legacy detector — detection is pure OHLC
geometry. Method-specific quality filters (historical Big Body baseline, wick
percentages, EMA body position, ATR extension evidence) live in the separate
`PatternEligibilityEvaluator` (Phase 4, default off).

---

## 3. Configuration knobs

Read once at the top of `detect()` through typed getters
(`utils/guards.py`): missing `None`/empty values use the default, explicit `0`
is preserved where meaningful, and invalid (negative/NaN/inf/wrong-type)
values raise `ValueError` naming the key.

| Knob | Config default | Code fallback | Meaning |
|---|---|---|---|
| `min_atr_filter` | `0.0` (disabled) | `0.0` | Absolute ATR floor (nonneg float). Bars with `atr` below this get every pattern cleared; `0` disables the floor but invalid ATR is still rejected by the validity guard. |
| `big_body_multiplier` | `1.5` | `1.5` | Positive float. A candle is a "Big Body" when its body ≥ this × the rolling-10 average body. |
| `pattern_position_atr_mult` | `1.5` | `1.5` | Nonneg float. Extension filter: clear patterns farther than this × ATR from `ema_fast`. `0` disables the filter. |
| `preserve_raw_patterns` | `True` | `True` | Add raw labels + six `*_detected` flags. `False` restores legacy column set. |
| `pattern_diagnostics_enabled` | `True` | `True` | Add rejection reasons, cleared flags, `ohlc_valid`, `*_pattern_valid`. |
| `pattern_detector_v2_enabled` | `False` | `False` | New-mode same-session engulfing restriction (legacy output unchanged when off). |
| `engulfing_same_session_only` | `True` | `True` | With v2 on, reject engulfing whose previous bar is on a different session day. |

(`blocked_patterns` is **not** handled here — it is applied much later in
`SignalBuilder` as a post-labelling blocklist, see §6, and is also read as a
candidate-specific hard gate by the shadow `SignalDecisionEngine`.)

---

## 4. Algorithm, step by step

### 4.0 OHLC and ATR validity guards (pre-computed)

```python
_min_atr = get_nonnegative_float(config, "min_atr_filter", 0.0)

# OHLC geometry guard (prices are never rewritten)
finite_ohlc = (np.isfinite(o) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c))
ohlc_valid = (finite_ohlc & (h >= np.maximum(o, c))
              & (l <= np.minimum(o, c)) & (h >= l))

# ATR validity: positive finite ATR is required for any ATR-dependent
# decision; invalid ATR (NaN/inf/<=0) blocks patterns even when the floor is 0.
atr_pos = np.isfinite(atr_series) & (atr_series > 0)
atr_below_floor = atr_pos & (atr_series < _min_atr) if _min_atr > 0 else False
atr_ok = atr_pos & ~atr_below_floor
```

- **Invalid OHLC** (`INVALID_OHLC`): non-finite or inconsistent OHLC bars
  (`high < max(open, close)`, `low > min(open, close)`, `high < low`, or any
  NaN/inf) never emit a raw or legacy pattern label and all six detected flags
  are `False` for that bar. This is the approved P0-04 fix; prices are never
  rewritten.
- **ATR validity** (approved P0-15 fix): `ATR_NOT_READY` covers non-finite or
  negative ATR, `ATR_ZERO` covers exact zero, `ATR_BELOW_FLOOR` covers positive
  ATR below an enabled `min_atr_filter`. ATR-dependent extension comparisons
  only run where ATR is positive finite (`atr_pos`). Unlike the old behaviour,
  NaN/zero ATR no longer lets a pattern survive when `min_atr_filter == 0`.
- When `min_atr_filter == 0`, the floor check is disabled, but invalid ATR is
  still blocked as part of the validity guard.

### 4.1 Candle anatomy (vectorized over all bars)

```python
body  = (close - open).abs()                      # |C - O|
upper = high - max(open, close)                   # upper wick
lower = min(open, close) - low                    # lower wick
avg   = body.rolling(10, min_periods=1).mean()    # 10-bar mean body
```

- `body` — distance between open and close, direction-agnostic.
- `upper` / `lower` — the wick lengths measured from the body's top/bottom to
  the bar extremes. A pin bar's lower wick is `lower`, its upper wick `upper`.
- `avg` — a rolling 10-bar mean of `body` with `min_periods=1`, so it exists
  from bar 0 (early bars average fewer values). **Legacy quirk preserved:**
  the window includes the *current* bar, so a bar's own body contributes to
  the baseline it is compared against in 4.3 (self-referential by one bar).
  The historical-baseline Big Body quality filter lives in the new
  `PatternEligibilityEvaluator` (`body.shift(1).rolling(...)`, default off).

### 4.2 Direction context (current + previous bar)

```python
bull  = close > open
bear  = close < open
pbull = bull.shift(1).fillna(False)
pbear = bear.shift(1).fillna(False)
```

- `bull` / `bear` classify the *current* bar by direction. They are mutually
  exclusive — a bar can never be both — so a bar can never carry both a
  bullish and a bearish pattern.
- `pbull` / `pbear` are the previous bar's flags, needed for engulfing. On bar
  0 the shift produces `NaN`, which is filled `False`: **no engulfing pattern
  can exist on the first bar** of the series.

### 4.3 The six pattern conditions

Each condition is a boolean Series over all bars. All comparisons are
inequality-only — there is **no division by `body`**, so zero-body bars
cannot produce NaNs.

#### Pin Bar (bull: `bull_pin`, bear: `bear_pin`)

```python
bull_pin = bull & (lower >= body * 2) & (upper <= body * 0.75)
bear_pin = bear & (upper >= body * 2) & (lower <= body * 0.75)
```

- **Bullish:** the lower wick is at least **2× the body** (long rejection tail
  below) and the upper wick is at most **0.75× the body** (clean top, no
  rejection overhead).
- **Bearish:** the mirror image — long upper wick, small lower wick.
- **Interpretation:** a pin bar shows a strong push in one direction that was
  almost fully rejected and closed back near the extreme. The small opposite
  wick is what makes it *clean* — a big wick on both sides is indecision, not
  a pin.
- **Zero-body corner case:** a doji (`open == close`) is neither `bull` nor
  `bear`, so `body = 0` can never be labelled a pin regardless of wicks.

#### Engulfing (bull: `bull_eng`, bear: `bear_eng`)

```python
bull_eng = bull & pbear & (open <= prev_close) & (close >= prev_open)
bear_eng = bear & pbull & (open >= prev_close) & (close <= prev_open)
```

- **Bullish:** current bar is bullish, previous bar was strictly bearish, and
  the current body **covers** the previous body (`open ≤ prev close` and
  `close ≥ prev open`).
- **Bearish:** the mirror image.
- **Quirk — ties count:** the comparisons are `<=` / `>=` (non-strict). A
  bullish bar that opens *exactly* at the previous close and closes *exactly*
  at the previous open still qualifies as engulfing. Strict textbook
  definitions would require a true overshoot.
- **Bar-0 corner case:** impossible on the first bar (see 4.2).
- **v2 same-session rule:** when `pattern_detector_v2_enabled=True` and
  `engulfing_same_session_only=True`, bars whose `datetime` date differs from
  the previous bar's date are rejected (`bull_eng = bull_eng_raw & same_session`,
  mirrored for bear). In legacy mode (v2 off) engulfing can span sessions; the
  raw geometric label (`bullish_pattern_raw`) still preserves the cross-session
  evidence for audit and the reason code `CROSS_SESSION` records the v2
  rejection.

#### Big Body (bull: `bull_big`, bear: `bear_big`)

```python
bull_big = bull & (body >= avg * _mult)
bear_big = bear & (body >= avg * _mult)
```

- A directional candle whose body is at least `big_body_multiplier` (default
  1.5) × the rolling-10 average body — i.e. **unusually strong momentum**
  relative to recent candles.
- **Bar-0 corner case:** with `min_periods=1`, `avg` on bar 0 equals the bar's
  own body, and `body >= body * 1.5` is never true (for `_mult > 1`). So a Big
  Body can never fire on the very first bar under any default multiplier.

### 4.4 Label assignment with priority (`np.select`)

```python
df["bullish_pattern"] = np.select(
    [bull_pin, bull_eng, bull_big],
    ["Bullish Pin Bar", "Bullish Engulfing", "Bullish Big Body"],
    default="")
```

`np.select` evaluates the condition list **in order and picks the first
`True`**, so the priority is:

```
Pin Bar  >  Engulfing  >  Big Body
```

- A bar satisfying several conditions gets **exactly one label** per direction
  (the highest-priority one). Example: a huge engulfing candle whose body is
  also > 1.5× average will be labelled `"Bullish Engulfing"`, not
  `"Bullish Big Body"`.
- Bars matching nothing get `""` (the default), which is the "no pattern"
  sentinel consumed everywhere downstream.
- The two directions are computed independently with mirrored priority lists.
- Legacy pre-clearing labels use the (possibly v2 same-session filtered)
  engulfing mask and are gated by `ohlc_valid`. Raw geometric labels
  (`*_pattern_raw`) always use `bull_eng_raw`/`bear_eng_raw` and are gated by
  `ohlc_valid`, so raw evidence is preserved even when v2 or clearing removes
  the legacy label.

### 4.5 Extension / position filter ("pattern clearing" #1)

```python
_pat_pos_atr = get_nonnegative_float(config, "pattern_position_atr_mult", 1.5)
if _pat_pos_atr > 0:
    _max_dist = atr_series * _pat_pos_atr
    bull_extended = ((close - ema_fast) > _max_dist) & atr_pos & ema_ready
    bear_extended = ((ema_fast - close) > _max_dist) & atr_pos & ema_ready
    df.loc[bull_extended, "bullish_pattern"] = ""
    df.loc[bear_extended, "bearish_pattern"] = ""
```

- A bullish pattern is cleared when close is **more than `mult` × ATR above**
  `ema_fast`; a bearish pattern is cleared when close is more than `mult` × ATR
  **below** `ema_fast`.
- **Why:** a bullish pattern already stretched far above the fast EMA is
  *chasing* — likely the exhausted end of a move, not a fresh entry. With the
  canonical default **1.5**, the cutoff is 1.5 ATRs.
- **The asymmetry is deliberate:** the filter only clears patterns on the
  *over-extended* side. A bullish pin bar **below** the EMA (a mean-reversion /
  reversal setup) is preserved — `close - ema_fast` is negative there and can
  never exceed a positive threshold. Only the "already ran away" side is
  penalised.
- `0` **disables** the extension filter entirely (typed getter preserves 0;
  no `or` fallback).
- ATR-dependent comparisons only run where `atr_pos` is true and `ema_fast` is
  finite (`ema_ready`). A non-finite `ema_fast` with the extension filter
  enabled adds the diagnostic reason `INSUFFICIENT_HISTORY` but does not clear
  the legacy label by itself.

### 4.6 ATR floor and validity filter ("pattern clearing" #2)

```python
atr_block = ~atr_ok   # non-finite/<=0 ATR or positive ATR below enabled floor
if atr_block.any():
    df.loc[atr_block, "bullish_pattern"] = ""
    df.loc[atr_block, "bearish_pattern"] = ""
```

When `min_atr_filter > 0`, bars whose ATR is below the floor have **every**
pattern cleared in both directions — dead volatility produces unreliable
patterns. Default `0.0` disables the *floor*, but the ATR validity guard still
clears patterns when `atr` is NaN, infinite, negative, or zero (approved
P0-15 fix). All of this only clears **legacy** labels; `*_pattern_raw` and the
raw detected flags survive.

### 4.7 Sequential rejection counting and diagnostics

- **Raw counts:** `_n_bull` / `_n_bear` count bars with a raw label present
  (`bullish_pattern_raw != ""`), not bars cleared.
- **Sequential clearing:** `bull_position_cleared` is
  `raw_present & extended`; `bull_atr_cleared` is
  `raw_present & ~position_cleared & atr_block` (and mirrored for bear). A bar
  rejected by extension is therefore **not** double-counted in the ATR-cleared
  flag even if its ATR is also invalid or below floor.
- **Multi-reason cells:** rejection reasons are `|`-ordered
  `INVALID_OHLC`, `CROSS_SESSION`, `EMA_EXTENSION`, `INSUFFICIENT_HISTORY`
  (only when the extension filter is enabled and `ema_fast` is non-finite),
  `ATR_NOT_READY`, `ATR_ZERO`, `ATR_BELOW_FLOOR`. Example:
  `EMA_EXTENSION|ATR_BELOW_FLOOR`.
- `INVALID_OHLC` is reported when the bar has matching geometric pattern
  conditions but invalid OHLC geometry; raw labels themselves are forced empty
  on invalid-OHLC bars.
- `*_pattern_valid` simply mirrors `legacy_label != ""`; `ohlc_valid` exposes
  the geometry guard result.

### 4.8 Debug accounting

```python
_log.debug("[patterns] detected bull=%d bear=%d | position-cleared=%d "
           "atr-floor-cleared=%d (atr_floor=%.2f pos_mult=%.2f big_body=%.2f)",
           _n_bull, _n_bear, _n_pos_cleared, _n_atr_cleared,
           _min_atr, _pat_pos_atr, _mult)
```

One debug line per timeframe sweep, logging raw detection counts (before
clearing) and how many bars each filter removed (sequential). Useful for
tuning the two filters: if `position-cleared` is near `detected`, the
extension filter is doing most of the work (or is too aggressive).

---

## 5. Edge cases and quirks summary

| Case | Behaviour |
|---|---|
| Doji (`open == close`) | Neither `bull` nor `bear` → can never be labelled. |
| First bar of series | No engulfing possible (`pbull`/`pbear` filled `False`); no Big Body possible (`avg` = own body, `mult > 1`). |
| Zero / tiny body | No NaN risk — all pattern tests are comparisons, never divisions by `body`. Tiny-body pins are still possible if wick ratios hold. |
| Multiple matches | `np.select` priority resolves to Pin Bar > Engulfing > Big Body; one label max per direction. |
| Engulfing ties | Non-strict `<=` / `>=` — exact body-boundary matches still qualify (unless rejected by the v2 cross-session rule or an optional quality filter). |
| Cross-session engulfing | Legacy mode allows it; `pattern_detector_v2_enabled=True` + `engulfing_same_session_only=True` rejects with `CROSS_SESSION` while raw geometric evidence survives. |
| Invalid OHLC (NaN/inf, `high < max(o,c)`, `low > min(o,c)`, `high < low`) | No raw or legacy label, detected flags `False`; `INVALID_OHLC` reason reported for geometric matches. |
| Bull pattern far **below** EMA | Kept (reversal setup); only the over-extended side is cleared. |
| `pattern_position_atr_mult = 0` | Extension filter disabled (explicit zero preserved). |
| NaN / inf / negative ATR (any floor setting) | Legacy label cleared, raw evidence preserved; reasons `ATR_NOT_READY` (or `ATR_ZERO` for exact 0). |
| Positive ATR below floor with `min_atr_filter > 0` | Legacy label cleared; reason `ATR_BELOW_FLOOR` (may combine with `EMA_EXTENSION`). |
| Non-finite `ema_fast` with extension filter enabled | Diagnostic `INSUFFICIENT_HISTORY`; legacy label not cleared by extension alone. |
| Raw evidence after clearing | `bullish_pattern_raw` / `bearish_pattern_raw` and six detected flags survive clearing; only `INVALID_OHLC` empties raw labels. |
| Missing `atr`/`ema_fast` columns | `KeyError` — detector must run after `IndicatorEngine`. |

---

## 6. Downstream consumption

**1. Funnel snapshot** (`ema.py:202-207`) — immediately after detection the
funnel records the pattern stage:

```python
ctx.funnel.snap("pattern", ctx.df["bullish_pattern"] != "",
                ctx.df["bearish_pattern"] != "")
```

This is the first survivor count in the per-timeframe kill-summary line.

**1b. Raw candidates + shadow decision engine** — `RawCandidateExtractor.extract(ctx)`
runs after detection and before `TrendFilters` (gated by
`raw_candidates_enabled`, `signal_decision_engine_enabled`, or
`section18_shadow_mode`). `SignalDecisionEngine.evaluate(ctx)` runs after
`EntryGates` only when `signal_decision_engine_enabled=True` (shadow first);
it writes `signal_stage`, `signal_executable`, `signal_block_reason`,
`candidate_direction`, `entry_method`, `feature_available_at`,
`legacy_signal`, `proposed_signal` additively and never mutates the legacy
`signal` column. Candidate audit rows are written as JSONL
(`monitoring/candidate_audit.py`) when a shadow output directory is configured.

**2. Base entry gate** (`entry_assembler.py:38`) — the *default* trend entry
requires a candle pattern (the legacy `bullish_pattern` / `bearish_pattern`
labels, not raw labels):

```python
long_entry  = up & (df["bullish_pattern"] != "") & allow_long
short_entry = down & (df["bearish_pattern"] != "") & allow_short
```

So for the standard "trend + pattern" entry, **a pattern is mandatory**. The
alternative methods (EMA crossover `xlong`, pullback `plong`, breakout
`blong`, strong-trend `slong`, and the trend engine) are OR-ed on top and do
**not** require a pattern — that is the "pattern-free" entry path.

**3. Signal labelling** (`signal_builder.py`):

- Line 57/62: on signal rows, the `pattern` column is copied from
  `bullish_pattern` / `bearish_pattern`.
- Lines 66–78: alternative-method rows **without** a candle pattern get
  override labels — `"EMA Crossover"`, `"Pullback"`, `"Breakout"`,
  `"Strong Trend"` — so every signal has a meaningful pattern name.
- Lines 103–111: the composite reason, e.g. `BUY:scalp:Bullish Engulfing`.
- Lines 113–130: `blocked_patterns` — an explicit **blocklist applied here**,
  after labelling, that can suppress any named pattern (candle or override).
  This is deliberately *outside* the detector so that both candle patterns and
  alternative entries can be blocked with one list.

**4. Trace diagnostics** (`ema.py`, `trace_diagnostics.py`) — when trace
mode is on, the per-bar explanation uses the pattern column to show why a bar
was or wasn't labelled.

**5. Trade rows and `execution_state` `open_positions`** — `SignalBuilder`
writes the final `pattern` label into the signal DataFrame; the backtester
copies that label into each trade row (`trades_<tf>.csv`), and
`engine/state_population.py::_state_from_trades` copies it into
`execution_state_<date>.json` as `open_positions[].pattern` (and/or
`closed_positions[].pattern`). The persistent ledger
(`engine/exec_ledger.py::_merge_ledger`) carries an open position and its
original `pattern`/`preset`/`label`/`best_tf` across later scans and winner
changes.

So a value such as `"pattern": "Bullish Engulfing"` is **descriptive
provenance**, not the component that creates or maintains an open position:

- It means the entry's signal label was produced by the bullish engulfing
  condition (`bull & pbear & open <= prev_close & close >= prev_open`) when the
  base trend+pattern entry fired (see §4.3 and §6.2).
- The position exists only because the strategy emitted a signal while the
  trade was still open in the winning simulation and the execution ledger kept
  it (or carried it forward). A detected `Bullish Engulfing` can still be
  blocked by warmup/opening-bell/slope/HTF/regime/chop/session/blocklist gates;
  alternative/trend entries instead carry override labels such as
  `"EMA Crossover"`, `"Pullback"`, `"Breakout"`, `"Strong Trend"`, or a trend
  engine kind.
- The pattern field does not set SL/TP or decide when the position closes; it
  is copied metadata from the originating signal/trade row.

---

## 7. Worked examples

### 7.1 Bullish Pin Bar

Bar: `open=100.0`, `close=101.0`, `high=101.5`, `low=98.0`

- `body = 1.0`, `upper = 101.5 - 101.0 = 0.5`, `lower = 100.0 - 98.0 = 2.0`
- `bull = True`
- Pin test: `lower (2.0) >= body*2 (2.0)` ✅ and `upper (0.5) <= body*0.75 (0.75)` ✅
- Engulfing: not applicable (previous bar bullish). Big Body: depends on `avg`.
- **Label: `"Bullish Pin Bar"`** — a clean rejection of the 98.0 low with a
  tight top wick.

### 7.2 Priority: Engulfing beats Big Body

Previous bar: `open=102.0`, `close=100.0` (bearish).
Current bar: `open=99.0`, `close=103.0`, `high=103.2`, `low=98.8`.
Assume rolling `avg` body = 1.5, `_mult = 1.5`.

- `body = 4.0`, `bull = True`, `pbear = True`
- Engulfing: `open (99.0) <= prev_close (100.0)` ✅ and
  `close (103.0) >= prev_open (102.0)` ✅ → **True**
- Big Body: `4.0 >= 1.5 * 1.5 = 2.25` → also True
- Pin: `lower (0.2) >= 8` ❌
- `np.select` order → **label: `"Bullish Engulfing"`** (the Big Body match is
  shadowed by priority).

### 7.3 Extension filter clears the pattern

`ema_fast = 100.0`, `atr = 2.0`, `pattern_position_atr_mult = 1.5`
→ `_max_dist = 3.0`.

- Bullish pattern with `close = 104.0`: `104.0 - 100.0 = 4.0 > 3.0` →
  **legacy label cleared** (chasing, 2 ATRs above the fast EMA);
  `bullish_pattern_raw` keeps `"Bullish Pin Bar"`, reason `EMA_EXTENSION`.
- Bullish pin with `close = 97.5`: `97.5 - 100.0 = -2.5`, not `> 3.0` →
  **kept** (reversal setup under the EMA).
- Bearish pattern with `close = 96.0`: `100.0 - 96.0 = 4.0 > 3.0` → cleared
  with `bearish_pattern_rejection_reason = "EMA_EXTENSION"`.
- Same bar with `pattern_position_atr_mult = 0` → no clearing at all.

### 7.4 ATR floor clears everything

`min_atr_filter = 5.0`, bar has `atr = 3.0` → `_atr_ok = False` → any bullish
**and** bearish legacy label on the bar is set to `""`; raw labels survive and
`bull_atr_cleared` / `bear_atr_cleared` are `True` with reason
`ATR_BELOW_FLOOR` (unless the bar was already position-cleared, in which case
the sequential count assigns it to `*_position_cleared` only and the reason is
`EMA_EXTENSION|ATR_BELOW_FLOOR`). If the bar was extended too, raw evidence is
still fully preserved.

---

## 8. Performance notes

- Fully vectorised NumPy/Pandas: every step is an element-wise Series/`np.select`
  operation — O(n) per column, no Python loops over bars.
- Runs once per timeframe sweep (`optimizer_tf.py` loop); the additive raw and
  diagnostic columns are cheap relative to the indicator computation and can be
  removed together by setting `preserve_raw_patterns=False` and
  `pattern_diagnostics_enabled=False` (exact legacy column set).
- Detector state is stateless and deterministic — same input always yields the
  same labels (no random, no lookahead beyond the previous-bar shift used for
  engulfing).
