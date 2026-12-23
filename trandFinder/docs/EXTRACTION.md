# Extraction & Equivalence Validation

## Method

1. **Trace the exact execution path** of `python run_answers.py
   quick_Live_answers.txt` in the original project: `main.py` → choice "1" →
   `InputHandler.collect()` (42 prompts) → `Application.run_timeframe_optimization()`
   → `run_live_feed_backtest()` → live session loop → per-trigger
   `_run_all_presets()` sweeps → stability ranking → execution-state ledger.
2. **Copy the reachable modules verbatim** into `src/trading_engine/`,
   rewriting only import paths (mechanical, validated by compile + tests).
   Replay/historical/scanner/optimization entry points and their exclusive
   modules were excluded — the live path's shared helpers were kept.
3. **Validate behaviour** at three levels (below).

## Validation levels

### 1. Recorded-artifact regression (`tests/regression/`)

The original project's recorded 2026-12-21 NIFTY session provides the exact
inputs (warm-up REST bars + finalized live bars) and outputs (per-preset
`signals_<tf>.csv` / `trades_<tf>.csv`). The test rebuilds the Quick-Live
config from the answers file, pins the recorded warm-up window, freezes the
wall clock at the recorded scan time, derives preset 10 exactly as
`_run_all_presets` does, and compares every cell of 1min..10min outputs.

**Result:** identical, except for a small, **pinned** artifact drift:

* The recorded artifacts predate a regime-detector rename and carry an
  extra `regime_confirmed` column (now `regime_valid`).
* The recorded artifacts were produced by an earlier source revision that
  generated **3 fewer entries** than the current source:
  - 1min 10:56 Bullish Pin Bar BUY,
  - 1min 11:04 Strong Trend BUY,
  - 3min 11:00 Breakout BUY.
* `trade_id` embeds the per-process session UUID (excluded).

The drift is pinned cell-by-cell in `KNOWN_SIGNAL_DRIFT` /
`KNOWN_EXTRA_TRADES` so **any** future change to either side fails loudly.

### 2. Original-source equivalence (`scripts/verify_equivalence.py`)

Runs the **original** engine (`src` package) and the extracted engine
(`trading_engine`) side by side on the same recorded inputs, with the same
frozen clock and pinned window, and diffs the resulting CSVs.

**Result:** `All outputs identical` — signals and trades for
1min/2min/3min/5min/10min are byte-identical between the original source
and the extraction. The recorded-artifact drift in (1) exists in the
original source as well, confirming it is a source-revision artifact, not an
extraction error.

### 3. Unit & integration suites (`tests/`)

98 tests cover the answers contract, model invariants, IST timezone
boundaries, fail-loud JSON parsing, candle aggregation (duplicates,
out-of-order ticks, volume resets, reconciliation, persistence),
preset/override logic, stability metrics/statuses, backtest exit resolution
(same-bar SL/TP, gap handling, partials, EOD, loss lock), indicator
correctness against reference computations, config validation, TOML loading,
execution-state ledger (carry-forward, stale-open filtering, skip-day,
atomic writes), and the live session loop with a fake feed.

## Why the recorded artifacts differ slightly from the current source

The recorded CSVs contain `regime_confirmed` and 3 fewer entries — both
traits are absent from the **current** original source (verified by grep and
by running the original engine on the same inputs). The source was refactored
after the session was recorded. The extraction targets the current source,
which is the exact code path the user's Quick-Live configuration executes
today.

## Determinism caveats

* The interactive flow derives the warm-up window from the real IST date, so
  re-running the answers flow on a different day produces a different window
  (correct behaviour — same as the original). Tests pin the window.
* Forming-bar exclusion depends on the wall clock; tests freeze it.
* Session UUIDs appear in CSV metadata headers and `trade_id`s; comparisons
  skip them.
