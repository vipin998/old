"""Command-line interface for optionchain tools."""

from __future__ import annotations

import argparse
import logging
import sys
from typing import List, Optional


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="optionchain",
        description="NSE option chain tools + live order bridge "
                    "(mirrors the EMA framework's execution_state into real "
                    "Dhan orders).",
    )
    sub = parser.add_subparsers(dest="command")

    bridge = sub.add_parser(
        "bridge",
        help="watch execution_state_*.json and mirror paper positions to Dhan",
        description=(
            "Every poll it reads the framework's execution_state JSON. New "
            "open_positions are entered as real option buys (BUY->CE, "
            "SELL->PE, strike nearest to entry_price), and positions that "
            "moved to closed_positions are squared off. DRY RUN by default."
        ),
    )
    bridge.add_argument("--once", action="store_true",
                        help="run a single scan and exit")
    bridge.add_argument("--dry-run", dest="dry_run", action="store_true", default=None,
                        help="log orders without sending them (default per config)")
    bridge.add_argument("--live", dest="dry_run", action="store_false",
                        help="place REAL orders on Dhan (requires whitelisted IP)")
    bridge.add_argument("--poll-seconds", type=float, default=None,
                        help="poll interval in seconds")
    bridge.add_argument("--symbol", default=None, help="underlying (e.g. NIFTY)")
    bridge.add_argument("--expiry", default=None,
                        help="weekly | monthly | DD-MMM-YYYY | YYYY-MM-DD")
    bridge.add_argument("--state-file", default=None,
                        help="execution_state JSON path (auto-detected when omitted)")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    from .config import BridgeConfig

    if args.command not in (None, "bridge"):
        parser.print_help()
        return 1

    _configure_logging()
    cfg = BridgeConfig.load()
    if args.dry_run is not None:
        cfg.dry_run = args.dry_run
    if args.poll_seconds is not None:
        cfg.poll_seconds = args.poll_seconds
    if args.symbol:
        cfg.option_symbol = args.symbol
    if args.expiry:
        cfg.option_expiry = args.expiry
    if args.state_file:
        cfg.execution_state_path = args.state_file
    if args.once:
        cfg.once = True

    from .bridge import LiveOrderBridge
    from .dhan_client import DhanClient

    client = None
    if cfg.dhan_client_id and cfg.dhan_access_token:
        try:
            client = DhanClient(cfg.dhan_client_id, cfg.dhan_access_token)
        except Exception:
            client = None

    bridge_obj = LiveOrderBridge(cfg, client=client)
    if cfg.once:
        report = bridge_obj.tick()
        print(report)
        return 0
    try:
        bridge_obj.run()
    except KeyboardInterrupt:
        print("\nStopped by user.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
