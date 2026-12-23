# trandFinder — EMA 9/15 Live Trading Engine

A production-grade, independently runnable extraction of the **Quick-Live
execution path** from the `ema_backtesting_framework` project: live market
data via DhanHQ MarketFeed v2 WebSocket, finalized 1-minute bar building,
per-trigger Risk/Reward preset sweeps, stability-engine ranking, and an
execution-state ledger for downstream bridges.

**No orders are ever placed by this engine.** It is a live signal/backtest
scanner. Educational tool — test in paper mode before any live use.

## Proven equivalence

- `scripts/verify_equivalence.py` runs the **original project's** engine and
  this extraction on the same recorded inputs (2026-12-21 NIFTY session) and
  asserts byte-identical `signals_<tf>.csv` / `trades_<tf>.csv` for
  1min/2min/3min/5min/10min.
- `tests/regression/test_live_session_equivalence.py` does the same against
  the recorded artifacts, with the small, **pinned and documented** drift
  caused by source revisions after the recording (see `docs/EXTRACTION.md`).

## Quick start

```bash
# 1. Install (Python 3.12+)
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -e ".[dev]"

# 2. Configure credentials (never commit .env)
copy .env.example .env
#    -> fill DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN (Data APIs plan required)

# 3a. Interactive run, driven by the canonical answers file (unchanged
#     stdin contract from the original project):
python -m trading_engine.answers config/quick_Live_answers.txt
python C:\Users\ADMIN\old\trandFinder\run_answers.py quick_Live_answers.txt 
# 3b. Interactive run without an answers file:
python -m trading_engine

# 3c. Declarative run from TOML (see config/live.toml.example):
trandfinder --config config/live.toml
```

Outputs land under `exports/live_feed_<YYYYMMDD>/`: `warmup_1m.csv`,
`bars_1m.csv`, `ticks_<date>.csv`, per-run `preset_comparison_*.csv`,
per-preset `signals_<tf>.csv` / `trades_<tf>.csv`, `open_positions_*.csv`,
`active_signal_monitor_<date>.csv`, `live_feed_session_summary.csv`,
`live_feed_run.log`, and the persistent bridge ledger
`execution_state_<YYYY-MM-DD>.json` (atomic writes).

## Project layout

```
trandFinder/
├── pyproject.toml            # PEP 621 metadata, ruff/mypy/pytest/bandit config
├── .pre-commit-config.yaml
├── .env.example              # placeholders only - no secrets
├── config/
│   ├── quick_Live_answers.txt    # canonical Quick-Live answers (blank lines matter)
│   ├── max_target_template.json
│   ├── nse_holidays.csv
│   ├── schema.json
│   └── live.toml.example
├── src/trading_engine/
│   ├── main.py / __main__.py / answers.py   # entry points
│   ├── engine/       # live orchestrator (Quick-Live path)
│   ├── models/       # BacktestConfig, TimeFrame, Trade
│   ├── config/       # Dhan credentials + TOML loader
│   ├── factories/    # composition root
│   ├── market_data/  # Dhan REST history + MarketFeed v2 client + live repository
│   ├── candles/      # tick -> 1m bar builder + finalized-bar store
│   ├── indicators/   # indicator DAG + regime features
│   ├── strategies/   # EMA 9/15 slope-and-pattern strategy
│   ├── risk/         # RR presets + per-preset feature overrides
│   ├── execution/    # bar-close backtester + timeframe optimizer + analyzer
│   ├── stability/    # closed-trade stability engine
│   ├── storage/      # session state + robust file I/O
│   ├── monitoring/   # feed driver + logging setup
│   ├── utils/        # timezone, data guards, validation, lint rules
│   └── prompts/      # interactive configuration collection
├── tests/
│   ├── unit/ integration/ regression/
│   └── fixtures/     # recorded 2026-12-21 session inputs/outputs
├── scripts/verify_equivalence.py
└── docs/             # ARCHITECTURE, AUDIT, CONFIGURATION, EXTRACTION, TROUBLESHOOTING
```

## Quality gates

```bash
python -m ruff check src tests scripts       # lint (clean)
python -m mypy                              # type check (clean on new code + tests)
python -m pytest tests --cov=trading_engine # 98 tests; 47% overall (see note)
python -m bandit -c pyproject.toml -r src   # no Medium/High findings
python -m pip_audit -r <runtime-deps>       # no known vulnerabilities
python -m pre_commit run --all-files        # full gate
```

> Coverage note: overall statement coverage is ~47% because the ported
> legacy modules carry many defensive branches that only trigger on
> malformed data. The critical business logic (indicators, backtester exits,
> stability engine, presets, candles, execution-state ledger, answers →
> config pipeline) is exercised by the equivalence regression and the unit/
> integration suites. Coverage alone is not proof of correctness — the
> equivalence validation is.

## Key behaviours preserved from the original

- The answers file is processed verbatim: `#` lines are comments, **blank
  lines are meaningful "accept default" answers**.
- The interactive prompt sequence, defaults, and per-preset live envelope
  (regime + chop veto, loss lock, 5m/15m anchors, stop floor) are unchanged.
- The data-source prompt is live-only in this build (historical REST was not
  extracted); it still consumes exactly one answer line, so the original
  answers file works unchanged.
- `full` feed packets degrade to `quote` for the NIFTY index segment.
- A template path given by the answers (`max_target_template.json`) is
  resolved relative to the working directory — if absent, the flow prints
  "File not found" and continues **without** the advanced target config
  (preserved exactly; TOML mode fails loudly instead).
- Only finalized bars reach the backtest; the forming bar is never used.

## Documentation

- `docs/ARCHITECTURE.md` — module map and execution flow
- `docs/AUDIT.md` — standards violations found in the original project
- `docs/EXTRACTION.md` — extraction methodology and equivalence results
- `docs/CONFIGURATION.md` — environment variables and configuration reference
- `docs/LOGGING.md` — centralized logging (levels, destinations, reload, redaction)
- `docs/TROUBLESHOOTING.md` — common issues

## Disclaimer

Trading involves substantial risk. This engine is provided for research and
paper trading; it never places orders. Past performance does not guarantee
future results.
