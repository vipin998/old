"""Run the option-premium backtest over one or more ``execution_state_*.json`` files.

Usage:
    python -m runners.option_backtest_runner <state_path_or_dir> [options]

Maps each closed position in the state file to an ATM option trade:
    BUY  -> buy ATM Call (CE)
    SELL -> buy ATM Put (PE)

Historical ATM premiums are fetched from DhanHQ Expired Options Data API and
P&L is computed as (exit_premium - entry_premium) * lot_size * lots.
"""

import argparse
import glob
import os
import sys

from src.services.option_backtester import OptionBacktester

from src.repositories import DhanRepository


def _resolve_state_paths(path: str) -> list:
    if os.path.isdir(path):
        found = sorted(glob.glob(os.path.join(path, "execution_state_*.json")))
        if not found:
            found = sorted(glob.glob(os.path.join(path, "**", "execution_state_*.json"), recursive=True))
        return found
    return [path]


def main(argv=None):
    parser = argparse.ArgumentParser(description="NIFTY option-premium backtest from execution_state JSON")
    parser.add_argument("state_path", help="Path to an execution_state_*.json file or a directory containing them")
    parser.add_argument("--export-dir", default="exports/option_backtest",
                        help="Directory to write option_trades.csv and option_backtest_result.json")
    parser.add_argument("--lot-size", type=int, default=75, help="NIFTY option lot size")
    parser.add_argument("--lots", type=int, default=1, help="Number of option lots per trade")
    parser.add_argument("--strike", default="ATM", help="Strike relative to spot (ATM, ATM+1, ...)")
    parser.add_argument("--expiry-flag", default="WEEK", choices=["WEEK", "MONTH"])
    parser.add_argument("--expiry-code", type=int, default=0, choices=[0, 1, 2])
    parser.add_argument("--interval", type=int, default=1, choices=[1, 5, 15, 25, 60])
    parser.add_argument("--security-id", default=None, help="Underlying security id (default: from Dhan config)")
    args = parser.parse_args(argv)

    state_paths = _resolve_state_paths(args.state_path)
    if not state_paths:
        print(f"No execution_state_*.json files found under: {args.state_path}")
        return 1

    repo = DhanRepository()
    backtester = OptionBacktester(
        repo,
        lot_size=args.lot_size,
        lots=args.lots,
        strike=args.strike,
        expiry_flag=args.expiry_flag,
        expiry_code=args.expiry_code,
        interval=args.interval,
        security_id=args.security_id,
    )

    for sp in state_paths:
        print()
        print("=" * 80)
        print(f"OPTION BACKTEST: {sp}")
        print("=" * 80)
        payload = backtester.run(sp, export_dir=args.export_dir)
        summary = payload["summary"]
        print(f"  Total trades      : {summary['total_trades']}")
        print(f"  Wins / Losses     : {summary['win_count']} / {summary['loss_count']} "
              f"(WR {summary['win_rate_pct']}%)")
        print(f"  Option total P&L  : {summary['option_total_pnl']}")
        print(f"  Index total P&L   : {summary['index_total_pnl']}")
        if summary["error_count"]:
            print(f"  Errors (skipped)  : {summary['error_count']}")
        print(f"  Export dir        : {args.export_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
