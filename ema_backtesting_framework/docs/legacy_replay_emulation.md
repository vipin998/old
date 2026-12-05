# Replaying the original 2026-11-11 five-loss sequence

Goal: reproduce the original live session's five-loss BUY cluster (preset 14,
qty 325) with the **current** signal generator, feeding the original session's
artifacts instead of re-fetching data.

## How to run it

```powershell
.venv\Scripts\python.exe runners/live_feed_backtest.py `
  --replay-date 2026-11-11 --mode snapshot --replay-speed instant --replay-end-time 15:30 `
  --replay-warmup-file exports-reply-old/live_feed_20261111/warmup_1m.csv `
  --replay-bars-file exports-reply-old/live_feed_20261111/bars_1m.csv `
  --preset 14 --qty 325 --target-template config/max_target_template.json `
  --crossover-entry --pattern-free-entry --legacy-entries
```

Output: `exports/replay_20261111/feed_backtest/run_153000_preset14_1/`

## Result: 4 of 5 cluster trades bit-exact

| Original trade | Replay (legacy) | Match |
|---|---|---|
| 10:56 Strong Trend BUY @25375.25 | ✅ exit 11:12 SL, pnl −1956.84 | bit-exact |
| 11:16 Bullish Big Body BUY @25393.25 | ✅ exit 11:18 SL, pnl −1780.19 | bit-exact |
| 11:33 EMA Crossover BUY @25388.70 | ✅ exit 11:36 SL, pnl −1749.41 | bit-exact |
| 11:40 Strong Trend BUY @25394.65 | ✅ exit 11:41 SL, pnl −1709.34 | bit-exact |
| 11:48 Strong Trend BUY @25386.15 | ❌ not reproducible (see below) | — |

Entry prices, exit prices, exit times, patterns and PnL match the original
`run_153000_all_presets` file to full float precision.

## Fixes made along the way (real bugs)

1. **Unstable warm-up/live dedup** (`src/services/live_bar_store.py`,
   `src/repositories/live_feed_repository.py`). The merged 1m frame sorted
   with quicksort (unstable) before `drop_duplicates(keep="first")`, so for
   overlapping minutes a tick-built bar could nondeterministically win over
   the REST warm-up bar. The original session kept warm-up REST on all 63
   overlapping minutes; the replay kept tick-built bars on 33, drifting every
   EMA for the whole afternoon. Fixed with stable `mergesort` + dedup-before-
   reorder; regression test
   `tests/test_live_feed_repository.py::test_merge_keeps_warmup_for_every_overlapping_minute`
   (fails on the old sort: 62/127 minutes contaminated).

2. **MTF anchor frames silently missing** (`src/services/timeframe_optimizer.py`).
   The 1h/1d anchor frames were only fetched when 1h/4h/1d were in the selected
   timeframes. With the default optimizer set the secondary anchor (htf2) was
   `None`, the `htf2_trend` column was never merged, and
   `require_htf2_alignment` silently no-opped. Anchors are now always fetched
   when intraday timeframes are selected, so htf2 alignment actually gates.

## The legacy entry emulation (`--legacy-entries`)

The original 11-11 live run used an uncommitted, stateful entry rule that is
not recoverable (the run happened on another machine; git's strategy file is
identical to today's; no `.pyc` survives). Exhaustive fitting on the original
signal CSV (scripts/fit_orig_rules2.py) proves **no bar-local rule** can
reproduce its fire pattern: it fired Strong Trend at 11:48 with fast-slope
20.6° while blocking 10:55 (38.9°) and 09:42–09:48 (45–78°) — every threshold
that admits 11:48 admits those bars.

`--legacy-entries` therefore emulates the observed behaviour as closely as
bar-local rules allow:

| Setting | Value | Evidence |
|---|---|---|
| `legacy_entry_mode` | raw min slope (no per-TF ×1.3) | 10:56 fires at fsl 52.3° with ssl 45.6° |
| `min_slope_degrees` | 45 | admits 10:56/11:40 (ssl ≥45.6/57.0), blocks 10:55 (35.1) and 11:15 (43.2) whose extra signal would shadow the 11:16 BBB trade |
| `pattern_free_strength_mult` | 1.0 | threshold = 45, original fired below the 58.5 default |
| `pattern_free_max_extension_atr` | 0 (off) | original fired at 0.79 ATR (11:40) and 2.2–3.3 ATR (12:11–12:13) |
| `crossover_min_slope` | 60 | blocks the 11:15 raw cross (fsl 57.1°) that would shadow 11:16; admits 11:33 (71.5°) |
| `require_htf2_alignment` | True | original had zero SELL trades while htf2=1 (all day until 15:01) and zero BUY trades after htf2 flipped |
| `max_same_direction_losses` | 9 @ 1440m | original stopped BUY trades for the rest of the day after the cluster; the emulation's 4 known extra morning loss-trades consume lock budget, hence 5+4 |
| `blocked_patterns` | Bullish/Bearish Pin Bar | original preset-14 trades contain zero pin-bar trades (always shadowed by an open position) |

## Known, accepted divergences

- **11:48 Strong Trend is not reproduced.** It fired on fast slope 20.6° /
  slow slope 15.3° — below every threshold that also admits the original's
  non-fire bars (10:55, 11:15, 09:42–09:48). It requires the lost stateful
  rule. The lock budget above deliberately leaves room for it if such a rule
  is ever recovered.
- **Extra morning trades** (09:31, 09:36, 09:48 Strong Trend; 10:18 EMA
  Crossover; 10:33/10:36/10:38/10:46 Strong Trend). The original generated no
  signals there (stateful suppression). They are losses/winners the original
  never had; they are why the lock threshold is 9 instead of 5.
- **Original SELL trades (15:01/15:05/15:09) come out as Strong Trend** at
  15:03/15:07/15:11 instead of EMA Crossover labels at 15:01/15:05/15:09 —
  the original crossover formula is part of the lost stateful rule.

## Diagnostic scripts

`scripts/` contains the analysis tooling: `compare_signals.py`,
`check_overlap_source.py`, `check_replay_source.py`, `check_morning_diffs.py`,
`quantify_ema_diffs.py`, `fit_orig_rules2.py`, `grid_search_signals.py`,
`cluster_detail.py`, `verify_cluster_exact.py`, `check_legacy_run2.py`, and
miscellaneous derivation experiments. They are read-only diagnostics.
