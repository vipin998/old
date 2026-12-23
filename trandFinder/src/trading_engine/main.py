"""Command-line entry point for the EMA 9/15 live trading engine.

Single flow: **live market feed backtesting (WebSocket)**. Historical
backtesting and replay are not part of this build.

Logging is initialized once here from ``config/logging.yaml`` (centralized,
reloadable at runtime — see ``docs/LOGGING.md``).

The interactive mode mirrors the original project's stdin contract so the
answers file keeps working: one line is consumed for the (removed) run-mode
menu, then the prompt flow of :func:`trading_engine.prompts.input.InputHandler.collect`
follows.

Usage::

    python -m trading_engine
    python -m trading_engine --config config/live.toml
    python run_answers.py config/quick_Live_answers.txt
"""

from __future__ import annotations

import argparse
import logging
import sys

from trading_engine.config import LiveConfigError, load_live_config_from_toml
from trading_engine.engine import Application
from trading_engine.monitoring.logging_config import (
    LoggingConfigError,
    configure_logging_from_file,
    shutdown_logging,
    trace_scope,
)

log = logging.getLogger(__name__)


def _run_interactive() -> int:
    """Run the interactive prompt flow (answers-file compatible)."""
    log.info("starting interactive live-feed flow")
    print()
    print("=== EMA 9/15 Live Trading Engine ===")
    print("Live market feed backtesting (WebSocket)")
    # One line is consumed for compatibility with the original answers file
    # (whose first answer selected the run mode).
    try:
        input("Press Enter to continue: ").strip()
    except EOFError:
        pass
    Application().run_timeframe_optimization()
    return 0


def _run_from_config(path: str) -> int:
    """Run the live engine from a declarative TOML configuration."""
    try:
        config = load_live_config_from_toml(path)
    except LiveConfigError as exc:
        log.error("config error: %s", exc)
        return 2
    log.info("configuration loaded from %s", path)
    app = Application()
    if not app._prepare_backtest(config, config.preset_label or "toml config"):
        log.error("config validation failed - aborting")
        return 2
    app.run_live_feed_backtest(config, _validated=True)
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="trandfinder",
        description="EMA 9/15 live trading engine (DhanHQ MarketFeed v2).",
    )
    parser.add_argument(
        "--config",
        metavar="PATH",
        help="TOML configuration file (skips the interactive prompts).",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable DEBUG logging.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        configure_logging_from_file(watch=True, verbose=args.verbose)
    except LoggingConfigError as exc:
        # A broken startup config must not silently pass: fall back to
        # built-in defaults so the application still runs with sane logging.
        print(f"WARNING: logging config invalid, using defaults: {exc}", file=sys.stderr)
        configure_logging_from_file(
            watch=False, verbose=args.verbose, force=True, use_defaults=True,
        )
    with trace_scope("startup"):
        try:
            if args.config:
                return _run_from_config(args.config)
            return _run_interactive()
        finally:
            shutdown_logging()


if __name__ == "__main__":
    sys.exit(main())
