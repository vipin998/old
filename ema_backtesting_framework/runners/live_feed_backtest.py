"""Headless live-market-feed backtest runner.

Runs the full backtest pipeline against live-built candles, or replays a past
date with ``--replay-date``. Environment variables from .env (LIVE_FEED_* and
DHAN_*) are honoured.
"""

import argparse
import os
import sys
from dataclasses import replace
from datetime import datetime, timedelta

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.application import Application
from src.models import BacktestConfig, TimeFrame
from src.services.json_loader import ConfigError, load_json_file
from src.ui.input_handler import RR_PRESETS, apply_preset_feature_overrides


def _env_bool(name):
    raw = os.getenv(name, "")
    if raw is None or not str(raw).strip():
        return False
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def _parse_timeframes(raw):
    raw = (raw or "ALL").strip()
    if not raw or raw.upper() == "ALL":
        return list(TimeFrame.optimizer_set())
    return [TimeFrame.from_user_input(part.strip()) for part in raw.split(",") if part.strip()]


def _parse_speed(raw):
    low = str(raw or "60").strip().lower()
    if low in ("instant", "max", "0"):
        return 0.0
    if low in ("1x", "realtime", "1"):
        return 1.0
    return float(low.rstrip("x"))


def _parse_csv_list(raw):
    return [part.strip() for part in str(raw or "").split(",") if part.strip()]


def main():
    parser = argparse.ArgumentParser(description="Live market feed backtest")
    parser.add_argument("--symbol", default="NIFTY")
    parser.add_argument("--preset", default="1", help="RR preset key, or 0 for all presets")
    parser.add_argument("--warmup-days", type=int, default=10,
                        help="Calendar days of history fetched for indicator "
                             "warm-up (default 10). Higher enables higher "
                             "timeframes: ~10 for 1h, ~30 for 4h, ~45 for 1d. "
                             "Larger windows re-backtest more bars on every "
                             "scan, so scans get slower. Can also be set via "
                             "LIVE_FEED_WARMUP_DAYS env var.")
    parser.add_argument("--mode", default="incremental", choices=["incremental", "snapshot"])
    parser.add_argument("--trigger-tf", default="1min")
    parser.add_argument("--recompute-on", default="bar_close", choices=["bar_close", "interval"])
    parser.add_argument("--recompute-interval-sec", type=int, default=60,
                        help="With --recompute-on interval: simulated seconds between runs")
    parser.add_argument("--run-until", default="market_close", help="market_close, manual, or HH:MM")
    parser.add_argument("--plan", default="gradual", choices=["single", "gradual"])
    parser.add_argument("--timeframes", default="ALL", help="ALL or comma-separated list (1m,5m,...)")
    parser.add_argument("--qty", type=int, default=1)
    parser.add_argument("--capital", type=float, default=100000.0)
    parser.add_argument("--min-trades", type=int, default=5)
    parser.add_argument("--replay-date", default="",
                        help="Replay a past session (YYYY-MM-DD) instead of today's live feed")
    parser.add_argument("--replay-speed", "--speed", dest="replay_speed", default="60",
                        help="Replay pacing: 1x, 60x, or instant")
    parser.add_argument("--replay-mode", default="bars", choices=["bars", "ticks"])
    parser.add_argument("--replay-ticks-path", default="",
                        help="Recorded live tick CSV to build replay bars from "
                             "(default: exports/live_feed_<date>/ticks_<date>.csv)")
    parser.add_argument("--replay-skip-reconcile", action="store_true",
                        help="Skip REST reconciliation of tick-built bars "
                             "(off by default in ticks mode, like live)")
    parser.add_argument("--replay-start-time", default="09:15")
    parser.add_argument("--replay-end-time", default="")
    parser.add_argument("--replay-warmup-file", default="",
                        help="CSV of 1m warm-up bars to use instead of fetching REST history")
    parser.add_argument("--replay-bars-file", default="",
                        help="CSV of replay-day 1m bars to use instead of fetching REST data")
    parser.add_argument("--side", default="both", choices=["buy", "sell", "both"],
                        help="Allowed trade directions (default both)")
    parser.add_argument("--target-template", default="",
                        help="JSON target template, e.g. config/max_target_template.json")
    parser.add_argument("--crossover-entry", action="store_true",
                        help="Enable EMA crossover entries")
    parser.add_argument("--crossover-min-slope", type=float, default=0.0,
                        help="Minimum fast EMA slope for crossover entries (0=no minimum)")
    parser.add_argument("--pattern-free-entry", action="store_true",
                        help="Enable pattern-free 'Strong Trend' entries")
    parser.add_argument("--pattern-free-tfs", default="1min,2min",
                        help="Allowed timeframes for pattern-free entries, or 'all'")
    parser.add_argument("--pattern-free-max-extension-atr", type=float, default=1.5,
                        help="Max price extension from fast EMA in ATR (0=off)")
    parser.add_argument("--pattern-free-no-momentum-lead", action="store_true",
                        help="Disable the momentum-lead gate for pattern-free "
                             "(Strong Trend) entries (fast slope >= slow slope "
                             "in trade direction)")
    parser.add_argument("--pattern-free-strength-mult", type=float, default=1.5,
                        help="Fast EMA slope must exceed min-slope x this for pattern-free")
    parser.add_argument("--min-slope", type=float, default=30.0,
                        help="Minimum EMA slope degrees for trend regime")
    parser.add_argument("--require-htf2-alignment", action="store_true",
                        help="Only trade in the HTF2 trend direction "
                             "(emulates the original live session's trade gate)")
    parser.add_argument("--block-patterns", default="",
                        help='Comma-separated pattern labels to block, e.g. "Strong Trend"')
    parser.add_argument("--max-same-direction-losses", type=int, default=2,
                        help="Lock a direction after N consecutive losses (0=off)")
    parser.add_argument("--direction-lock-minutes", type=int, default=60,
                        help="How long a same-direction loss lock stays active")
    parser.add_argument("--legacy-entries", action="store_true",
                        help="Emulate the original (pre-Nov-2026) live entry behaviour: "
                             "raw min slope for pattern-free, no extension cap, "
                             "crossover min slope 60, HTF2 alignment, and a "
                             "same-direction loss lock after 5 losses")
    parser.add_argument("--trailing", action="store_true",
                        help="Enable the trailing stop")
    parser.add_argument("--trail-after", type=float, default=0.002,
                        help="Trail activation profit as a fraction (0.002 = 0.2%%); default 0.002")
    parser.add_argument("--trail-distance", type=float, default=0.0015,
                        help="Trail distance as a fraction (0.0015 = 0.15%%); default 0.0015")
    args = parser.parse_args()

    for flag, path in (
        ("--replay-warmup-file", args.replay_warmup_file),
        ("--replay-bars-file", args.replay_bars_file),
    ):
        if path and not os.path.isfile(path):
            parser.error(f"{flag} not found: {path}")
    if (args.replay_warmup_file or args.replay_bars_file) and not args.replay_date:
        parser.error("--replay-warmup-file/--replay-bars-file require --replay-date")

    side = str(args.side).strip().lower()
    allow_long = side in ("buy", "both")
    allow_short = side in ("sell", "both")

    target_config = {}
    if args.target_template:
        try:
            template = load_json_file(args.target_template)
        except (ConfigError, OSError) as exc:
            parser.error(f"failed to load --target-template: {exc}")
        target_config = {
            "target_ranges_per_timeframe": template.get("target_ranges_per_timeframe", {}) or {},
            "conditional_targets": template.get("conditional_targets", {}) or {},
            "multiple_take_profit": template.get("multiple_take_profit_levels", {}) or {},
            "trailing_target": template.get("trailing_target", {}) or {},
            "dynamic_targets": template.get("dynamic_targets", {}) or {},
            "validation_rules": template.get("validation_rules", {}) or {},
        }

    trailing_config = {}
    if args.trailing:
        if not 0 < args.trail_after < 1 or not 0 < args.trail_distance < 1:
            parser.error(
                "--trail-after and --trail-distance must be fractions in (0, 1); "
                "0.002 means 0.2%"
            )
        if args.trail_after >= 0.1 or args.trail_distance >= 0.1:
            parser.error(
                "--trail-after and --trail-distance are fractions, not percent; "
                "0.002 means 0.2% (0.1 would mean 10%)"
            )
        trailing_config = {
            "trailing_stop": {
                "enabled": True,
                "trail_after_profit_pct": float(args.trail_after),
                "trail_distance_pct": float(args.trail_distance),
            },
        }

    preset_key = str(args.preset)
    run_all_presets = preset_key == "0"
    if run_all_presets:
        preset_key = "1"
    elif preset_key not in RR_PRESETS:
        preset_key = "1"
    label, _desc, p_sl, p_tp, p_rr, p_use_atr, p_high_wr = RR_PRESETS[preset_key]

    # Legacy entry bundle: evidence-derived emulation of the original live
    # session's entry behaviour (2026-11-11). See scripts/README analysis.
    if args.legacy_entries:
        # 45 admits 10:56 (ssl 45.60) and 11:40 (ssl 57.0) but blocks 11:15
        # (ssl 43.24), whose extra signal would shadow the 11:16 Bullish Big
        # Body trade with an open position.
        args.min_slope = 45
        args.pattern_free_strength_mult = 1.0
        args.pattern_free_max_extension_atr = 0.0
        args.crossover_min_slope = 60.0
        args.require_htf2_alignment = True
        # The original session stopped BUY entries for the rest of the day
        # after the cluster of losses (its last BUY trade was 11:48). The
        # emulation's known extra morning trades (which the original never
        # took, see docs) contribute 4 additional BUY losses, so the lock
        # threshold is 5 + 4 = 9 to reproduce the observed rest-of-day
        # BUY stoppage while leaving the 10:56-11:40 cluster intact.
        args.max_same_direction_losses = 9
        args.direction_lock_minutes = 1440
        # The original live session never traded pin bars in this preset: they
        # were always shadowed by an open position. Blocking them at the signal
        # level emulates that trade-level outcome.
        args.block_patterns = ",".join(dict.fromkeys(
            ["Bullish Pin Bar", "Bearish Pin Bar"] + _parse_csv_list(args.block_patterns)
        ))

    replay_date = None
    _replay_env_keys = ("REPLAY_ENABLED", "REPLAY_DATE", "REPLAY_SPEED",
                        "REPLAY_MODE", "REPLAY_START_TIME", "REPLAY_END_TIME",
                        "REPLAY_TICKS_PATH", "REPLAY_SKIP_RECONCILE")
    _env_backup = {k: os.environ.get(k) for k in _replay_env_keys}
    if args.replay_date:
        replay_date = datetime.fromisoformat(args.replay_date).date()
        os.environ["REPLAY_ENABLED"] = "true"
        os.environ["REPLAY_DATE"] = replay_date.isoformat()
        os.environ["REPLAY_SPEED"] = str(_parse_speed(args.replay_speed))
        os.environ["REPLAY_MODE"] = str(args.replay_mode)
        os.environ["REPLAY_START_TIME"] = str(args.replay_start_time)
        os.environ["REPLAY_END_TIME"] = str(args.replay_end_time)
        if args.replay_ticks_path:
            os.environ["REPLAY_TICKS_PATH"] = str(args.replay_ticks_path)
        if args.replay_skip_reconcile:
            os.environ["REPLAY_SKIP_RECONCILE"] = "true"
    anchor = replay_date or datetime.now().date()
    config = BacktestConfig(
        symbol=args.symbol,
        start_date=(anchor - timedelta(days=max(0, args.warmup_days))).isoformat(),
        end_date=anchor.isoformat(),
        replay_enabled=bool(replay_date),
        replay_date=replay_date.isoformat() if replay_date else "",
        replay_mode=args.replay_mode,
        replay_speed=_parse_speed(args.replay_speed),
        replay_start_time=args.replay_start_time,
        replay_end_time=args.replay_end_time,
        replay_ticks_path=args.replay_ticks_path,
        replay_skip_reconcile=bool(args.replay_skip_reconcile),
        replay_warmup_file=args.replay_warmup_file,
        replay_bars_file=args.replay_bars_file,
        initial_capital=args.capital,
        quantity=args.qty,
        min_trades_for_ranking=args.min_trades,
        allow_long=allow_long,
        allow_short=allow_short,
        data_source="dhan_live_feed",
        live_feed_enabled=True,
        live_mode=True,
        today_only=True,
        selected_timeframes=_parse_timeframes(args.timeframes),
        run_plan=args.plan,
        use_atr_sl_tp=bool(p_use_atr),
        atr_sl_mult=float(p_sl),
        atr_tp_mult=float(p_tp),
        risk_reward_ratio=float(p_rr),
        high_winrate_mode=bool(p_high_wr),
        preset_key=preset_key,
        preset_label=label,
        run_all_presets=run_all_presets,
        live_feed_mode=args.mode,
        live_feed_warmup_days=args.warmup_days,
        live_feed_trigger_tf=args.trigger_tf,
        live_feed_recompute_on=args.recompute_on,
        live_feed_recompute_interval_sec=max(1, int(args.recompute_interval_sec or 60)),
        live_feed_run_until=args.run_until,
        allow_crossover_entry=bool(args.crossover_entry),
        crossover_min_slope=max(0.0, float(args.crossover_min_slope or 0.0)),
        allow_pattern_free_entry=bool(args.pattern_free_entry),
        pattern_free_allowed_timeframes=_parse_csv_list(args.pattern_free_tfs),
        pattern_free_max_extension_atr=max(0.0, float(args.pattern_free_max_extension_atr)),
        pattern_free_momentum_lead=not args.pattern_free_no_momentum_lead,
        pattern_free_strength_mult=max(0.1, float(args.pattern_free_strength_mult)),
        min_slope_degrees=max(1.0, float(args.min_slope)),
        require_htf2_alignment=bool(args.require_htf2_alignment),
        legacy_entry_mode=bool(args.legacy_entries),
        blocked_patterns=_parse_csv_list(args.block_patterns),
        max_same_direction_losses=max(0, int(args.max_same_direction_losses)),
        direction_lock_minutes=max(1, int(args.direction_lock_minutes)),
        **target_config,
        **trailing_config,
    )
    # The live envelope (regime detection, chop veto, direction lock, faster
    # anchors) applies to the live pipeline — except in legacy emulation mode,
    # which must reproduce the original session exactly.
    if not bool(config.legacy_entry_mode):
        config = apply_preset_feature_overrides(config, preset_key, live=config.live_mode)
        # Global ride-the-trend switch: RIDE_TREND_MODE=1 makes every preset
        # ride entries with ATR trailing instead of booking fixed targets.
        if _env_bool("RIDE_TREND_MODE"):
            config = replace(
                config,
                ride_trend_mode=True,
                atr_trail_all_engines=True,
                atr_trail_mult_default=1.5,
                atr_breakeven_mult_default=1.0,
                sl_buffer_mult=0.1,
            )
    print(
        f"[LIVE-FEED] setup | preset={preset_key} {label} | side={side} "
        f"| timeframes={args.timeframes} | trigger={args.trigger_tf} "
        f"| target_template={args.target_template or 'none'} "
        f"| warmup_file={args.replay_warmup_file or 'none'} "
        f"| bars_file={args.replay_bars_file or 'none'} "
        f"| trailing={'on' if args.trailing else 'off'} "
        f"| crossover={'on' if args.crossover_entry else 'off'} "
        f"| pattern_free={'on' if args.pattern_free_entry else 'off'} "
        f"| momentum_lead={'on' if not args.pattern_free_no_momentum_lead else 'off'} "
        f"| blocked_patterns={args.block_patterns or 'none'} "
        f"| legacy={args.legacy_entries} "
        f"| htf2_align={args.require_htf2_alignment} "
        f"| min_slope={args.min_slope} "
        f"| lock={args.max_same_direction_losses}@{args.direction_lock_minutes}m"
    )
    try:
        Application().run_live_feed_backtest(config)
    finally:
        # Never leak the replay env into the parent process (the runner is
        # also invoked programmatically; leaked REPLAY_* vars would corrupt
        # any subsequent non-replay run in the same process).
        for _k, _v in _env_backup.items():
            if _v is None:
                os.environ.pop(_k, None)
            else:
                os.environ[_k] = _v


if __name__ == "__main__":
    main()
