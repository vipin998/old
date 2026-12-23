# Configuration Reference

Three configuration surfaces exist; all three converge on the same
`BacktestConfig` and engine.

## 1. Answers file (canonical Quick-Live configuration)

`config/quick_Live_answers.txt` — copied verbatim from the original project.
Rules preserved exactly:

* Lines whose first non-blank character is `#` are comments and are stripped.
* **Blank lines are meaningful answers** ("accept the default") and are
  preserved. Do not add blank lines for spacing.
* The first answer answers the entry menu (`1` = live engine; `2` = replay,
  which is not part of this build and prints a scope message).

Run: `python -m trading_engine.answers config/quick_Live_answers.txt`

| Answer order | Prompt | Quick-Live value |
|---|---|---|
| 1 | run mode | `1` |
| 2 | symbol | *(blank → NIFTY)* |
| 3 | data source | *(any value — live feed is the only source in this build; the line is consumed for answers-file compatibility)* |
| 4 | warm-up days | `10` |
| 5 | feed packet | `full` (→ `quote` on index segment) |
| 6 | feed mode | `incremental` |
| 7 | recompute on | `bar_close` |
| 8 | run until | `market_close` |
| 9 | run plan | `gradual` |
| 10 | trigger timeframe | `1` (1min) |
| 11-13 | fast/slow EMA, min slope | `9` / `15` / `5` |
| 14 | load optimal params | *(blank → no)* |
| 15 | RR preset | `0` (run ALL, pick best PnL) |
| 16 | min trades | `5` |
| 17-19 | side, mode, qty | `both` / `both` / `1` |
| 20 | initial capital | `100000` |
| 21 | max stop per timeframe | `n` |
| 22-23 | advanced targets JSON + path | `y` / `max_target_template.json` |
| 24-31 | trailing, breakeven, volume (SMA 20 × 1.2), partial, stagnation, cooldown | `n n y n n n` |
| 32-42 | crossover (5°), pullback (0.5 ATR), breakout (5 bars), pattern-free (1.5×, 1min/2min, 1.5 ATR, momentum lead), blocked patterns | `y 5 y .5 y 5 y 1.5 (blank) 1.5 Y (blank)` |

> **Preserved gotcha:** answer 23 (`max_target_template.json`) is resolved
> relative to the working directory. When the file is not present there, the
> flow prints `File not found` and continues **without** the advanced target
> config — identical to the original. Copy the file next to your working
> directory (or pass `config/max_target_template.json`) if you want the
> advanced targets applied.

## 2. TOML configuration (declarative)

`config/live.toml.example` → run with `trandfinder --config config/live.toml`.
All keys map 1:1 onto the prompts; defaults reproduce the Quick-Live values.
Differences from the answers flow:

* A missing `target_config` file **fails loudly** instead of being skipped.
* Preset `6` (Custom) is rejected — it needs the interactive prompts.
* `start_date` / `end_date` can be pinned explicitly (otherwise derived
  from the current IST date).

## 3. Environment variables

Copied to `.env` (never committed). The loader reads real environment
variables first, then `.env`, then `.env.local` (`setdefault` semantics:
already-set variables win).

### Dhan credentials (required for live runs)

| Variable | Default | Purpose |
|---|---|---|
| `DHAN_CLIENT_ID` | — | DhanHQ client ID |
| `DHAN_ACCESS_TOKEN` | — | DhanHQ access token (refresh before expiry) |
| `DHAN_SECURITY_ID` | `13` | NIFTY 50 index |
| `DHAN_EXCHANGE_SEGMENT` | `IDX_I` | index segment |
| `DHAN_INSTRUMENT_TYPE` | `INDEX` | instrument type |

### Live feed overrides (all optional)

| Variable | Default |
|---|---|
| `LIVE_FEED_MODE` | `incremental` |
| `LIVE_FEED_WARMUP_DAYS` | `10` |
| `LIVE_FEED_FEED_MODE` | `full` |
| `LIVE_FEED_TRIGGER_TF` | `1min` |
| `LIVE_FEED_RECOMPUTE_ON` | `bar_close` |
| `LIVE_FEED_RECOMPUTE_INTERVAL_SEC` | `60` |
| `LIVE_FEED_RUN_UNTIL` | `market_close` |
| `LIVE_FEED_RECONNECT_MAX` | `10` |
| `LIVE_FEED_RECONNECT_BACKOFF_SEC` | `2` |
| `LIVE_FEED_RECONNECT_BACKOFF_MAX_SEC` | `60` |
| `LIVE_FEED_STALE_TIMEOUT_SEC` | `30` |
| `LIVE_FEED_PERSIST_TICKS` / `LIVE_FEED_PERSIST_BARS` | `true` |
| `LIVE_FEED_USE_REST_RECONCILE` | `true` |
| `LIVE_FEED_RECONCILE_TOLERANCE_PTS` | `0.05` |
| `LIVE_FEED_MAX_MEMORY_BARS` | `20000` |
| `LIVE_FEED_OPEN_MAX_AGE_MINUTES` | `10` |
| `LIVE_FEED_QUEUE_MAX` | `200000` |
| `LIVE_FEED_KEEP_LAST_RUNS` | `3` (config field) |

### Ranking / risk

| Variable | Default | Purpose |
|---|---|---|
| `LIVE_SKIP_PRESETS_ENABLED` | `true` | stable-winner skip optimization |
| `LIVE_SKIP_MIN_FIRSTS` | `15` | #1 finishes before the skip freezes |
| `LIVE_MIN_ATR_SL_MULT` | `1.0` | live stop floor |
| `RESEARCH_MODE` | unset | `1` suppresses execution-state writes |
| `RIDE_TREND_MODE` | unset | `1` enables ride-the-trend for every preset |

## Session outputs

`exports/live_feed_<YYYYMMDD>/`:

* `warmup_1m.csv`, `bars_1m.csv`, `ticks_<date>.csv` — recorded inputs
* `live_feed_run.log` — session log
* `live_feed_session_summary.csv` — one row per iteration
* `run_HHMMSS_all_presets/…` — per-iteration preset directories (kept last 3)
* `preset_comparison_<ts>.csv` — stability-ranked preset table (session dir
  and run dir)
* `preset_winner_history_<date>.csv`, `preset_stability_state_<date>.csv`
* `open_positions_all_presets.csv`, `open_positions_preset_summary.csv`
* `active_signal_monitor_<date>.csv`
* `execution_state_<YYYY-MM-DD>.json` — persistent bridge ledger (atomic)
