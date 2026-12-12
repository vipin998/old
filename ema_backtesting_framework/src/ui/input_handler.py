import itertools
import os
from dataclasses import replace
from datetime import datetime, timedelta

from src.models import BacktestConfig, TimeFrame
from src.services.json_loader import ConfigError, load_json_file, load_optimization_template

_PRESET_VALIDATION_DONE = False


def _as_str_list(value, default=None):
    """Normalise a JSON/CLI list-or-comma-string into a list of strings."""
    if value is None:
        value = default
    if value is None:
        return []
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    try:
        return [str(part).strip() for part in value if str(part).strip()]
    except TypeError:
        return []


def _env_flag(name):
    """Read a boolean env var (1/true/yes/on)."""
    raw = os.getenv(name, "")
    if raw is None or not str(raw).strip():
        return False
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def _validate_all_presets_on_startup():
    global _PRESET_VALIDATION_DONE
    if _PRESET_VALIDATION_DONE:
        return
    _PRESET_VALIDATION_DONE = True

    try:
        from src.services.config_validator import validate_config, ValidationResult
    except ImportError:
        return

    issue_count = 0
    for key, (label, desc, p_sl, p_tp, p_rr, p_use_atr, p_high_wr) in RR_PRESETS.items():
        if key == "6":
            continue
        cfg = BacktestConfig(
            symbol="NIFTY",
            start_date="2024-01-01",
            end_date="2024-12-31",
            use_atr_sl_tp=bool(p_use_atr),
            atr_sl_mult=float(p_sl) if p_sl is not None else 1.5,
            atr_tp_mult=float(p_tp) if p_tp is not None else 0.6,
            risk_reward_ratio=float(p_rr) if p_rr is not None else 2.0,
            high_winrate_mode=bool(p_high_wr),
        )
        result = validate_config(cfg, strict_mode=False)
        for e in result.errors:
            print(f"  [PRESET-ERR] Preset [{key}] {label}: {e.message}")
            issue_count += 1
        for w in result.warnings:
            print(f"  [PRESET-WARN] Preset [{key}] {label}: {w.message}")
            issue_count += 1

    if issue_count == 0:
        preset_count = sum(1 for key in RR_PRESETS if key != "6")
        print(f"  [PRESETS] All {preset_count} presets passed validation.")
    else:
        print(f"  [PRESETS] {issue_count} issue(s) found across presets.")


# Risk/Reward presets to fix common "high win-rate but losing PnL" issue.
# Each preset is: (label, description, breakeven_wr, atr_sl, atr_tp, rr, use_atr, high_wr)
RR_PRESETS = {
    "1": ("Balanced (recommended)",  "ATR SL=1.0, TP=1.5  -> breakeven 40% WR",   1.0, 1.5, 2.0, True,  False),
    "2": ("Aggressive Trend Riding", "ATR SL=1.0, TP=2.5  -> breakeven 29% WR",   1.0, 2.5, 2.5, True,  False),
    "3": ("Conservative Scalping",   "ATR SL=0.8, TP=1.2  -> breakeven 40% WR",   0.8, 1.2, 1.5, True,  False),
    "4": ("Legacy RR=2",             "Candle SL, TP=2x SL -> breakeven 33% WR",   1.5, 0.6, 2.0, False, False),
    "6": ("Custom",                  "Manually enter all SL/TP/RR values",        None, None, None, None, None),
    "7": ("Tight Scalp High-WR",     "ATR SL=0.7, TP=1.0  -> breakeven 41% WR, high WR mode", 0.7, 1.0, 1.4, True,  True),
    "8": ("Wide Stop Trend",         "ATR SL=1.5, TP=3.0  -> breakeven 33% WR, ride big trends", 1.5, 3.0, 2.0, True,  False),
    "9": ("Asymmetric R:R 1:3",      "ATR SL=1.0, TP=3.0  -> breakeven 25% WR, large reward",   1.0, 3.0, 3.0, True,  False),
    "10": ("Quick Profit Lock",      "ATR SL=0.6, TP=0.9  -> breakeven 40% WR, fast exits",     0.6, 0.9, 1.5, True,  False),
    "11": ("Balanced Plus",          "ATR SL=1.2, TP=2.0  -> breakeven 38% WR, slight edge",    1.2, 2.0, 1.67, True, False),
    "12": ("Momentum Burst",         "ATR SL=1.0, TP=2.0  -> breakeven 33% WR, balanced momentum",  1.0, 2.0, 2.0, True,  False),
    "13": ("Swing Catcher",          "ATR SL=2.0, TP=4.0  -> breakeven 33% WR, wide swing trades",  2.0, 4.0, 2.0, True,  False),
    "14": ("Ultra Tight Scalp",      "ATR SL=0.5, TP=0.75 -> breakeven 40% WR, very fast scalps",   0.5, 0.75, 1.5, True, True),
    "15": ("R:R 1:4 Runner",         "ATR SL=1.0, TP=4.0  -> breakeven 20% WR, let winners run",    1.0, 4.0, 4.0, True,  False),
    "16": ("Balanced High-WR",       "ATR SL=0.8, TP=1.0  -> breakeven 44% WR, high WR mode",       0.8, 1.0, 1.25, True, True),
    "17": ("Trend Pullback",         "ATR SL=1.3, TP=2.6  -> breakeven 33% WR, pullback entries",   1.3, 2.6, 2.0, True,  False),
    "18": ("Breakout Hunter",        "ATR SL=1.5, TP=4.5  -> breakeven 25% WR, breakout R:R 1:3",   1.5, 4.5, 3.0, True,  False),
    "19": ("Mean Reversion",         "ATR SL=0.9, TP=1.1  -> breakeven 45% WR, MR high WR",         0.9, 1.1, 1.22, True, True),
    "20": ("Aggressive R:R 1:5",     "ATR SL=1.0, TP=5.0  -> breakeven 17% WR, max reward",         1.0, 5.0, 5.0, True,  False),
    "21": ("Volatility Hugger",      "ATR SL=1.1, TP=1.65 -> breakeven 40% WR, adapts to vol",      1.1, 1.65, 1.5, True,  False),
    "22": ("Scalper High-WR Plus",   "ATR SL=0.6, TP=0.7  -> breakeven 46% WR, very high WR target", 0.6, 0.7, 1.17, True, True),
    "23": ("Trend Rider 1:2.5",      "ATR SL=1.2, TP=3.0  -> breakeven 29% WR, smooth trend ride",  1.2, 3.0, 2.5, True,  False),
    "24": ("Balanced R:R 1:1.8",     "ATR SL=1.0, TP=1.8  -> breakeven 36% WR, moderate edge",      1.0, 1.8, 1.8, True,  False),
    "25": ("Wide SL Conservative",   "ATR SL=1.8, TP=2.7  -> breakeven 40% WR, fewer stop-outs",    1.8, 2.7, 1.5, True,  False),
    "26": ("Tight Trend 1:2",        "ATR SL=0.8, TP=1.6  -> breakeven 33% WR, tight but RR=2",     0.8, 1.6, 2.0, True,  False),
    "27": ("Premium High-WR",        "ATR SL=0.7, TP=0.8  -> breakeven 47% WR, prioritize WR",      0.7, 0.8, 1.14, True, True),
    "28": ("Big Move Hunter",        "ATR SL=1.4, TP=5.6  -> breakeven 20% WR, target outsized wins",1.4, 5.6, 4.0, True,  False),
    "29": ("Trend Confirm HTF",      "ATR SL=1.2, TP=2.0  -> HTF alignment + 2-bar trend, avoid fakeouts",1.2, 2.0, 1.67, True, False),
    "30": ("Anti-Hunt Swing",        "ATR SL=1.5, TP=3.0  -> swing SL+0.3 buffer, avoid stop hunts",       1.5, 3.0, 2.0, True,  False),
    "31": ("Vol Smart",              "ATR SL=1.0, TP=2.0  -> vol-adaptive SL + min range filter",          1.0, 2.0, 2.0, True,  False),
    "32": ("Trend Ignition",          "Regime router + 5m trend engine: regime flips, ORB ignition, pullbacks", 1.8, 5.0, 2.78, True, False),
    "33": ("Trend Runner",            "Wide trend stop + ATR trailing, no fixed TP (let trends run)", 1.8, 20.0, 20.0 / 1.8, True, False),
    "34": ("Ride The Trend",          "No fixed TP - punch & ride: ATR trail + breakeven, exit only on trail/SL/MTF-regime flip", 1.2, 5.0, 4.17, True, False),
}


# Internal base configurations used by the replay/scanner pipeline. These are
# not shown in any menu: the Run Template selector and its four options were
# removed. Only the fields needed to preserve the previous replay behaviour
# are kept.
REPLAY_BASE_TEMPLATE = {
    "label": "Replay Base",
    "desc": "Internal replay defaults",
    "values": {
        "symbol": "NIFTY", "days": 30, "plan": "gradual",
        "preset": "1", "qty": 75, "capital": 100000.0, "min_trades": 5,
        "side": "both", "mode": "both",
        "trailing_stop": True, "breakeven": True,
        "stagnation": True, "stag_bars": 5,
        "cooldown": True, "cool_bars": 2,
        "partial_exits": False, "volume_filter": False,
        "blocked_patterns": [],
        "pattern_free_allowed_timeframes": ["1min", "2min"],
        "pattern_free_max_extension_atr": 1.5,
    },
}

SCANNER_REPLAY_BASE_TEMPLATE = {
    "label": "Scanner Replay Base",
    "desc": "Internal scanner-replay defaults",
    "values": {
        "symbol": "NIFTY", "preset": "0",
        "qty": 75, "capital": 100000.0, "min_trades": 5,
        "side": "both", "mode": "both",
        "trailing_stop": True, "breakeven": True,
        "stagnation": True, "stag_bars": 5,
        "cooldown": True, "cool_bars": 2,
        "partial_exits": False, "volume_filter": False,
        "blocked_patterns": [],
        "pattern_free_allowed_timeframes": ["1min", "2min"],
        "pattern_free_max_extension_atr": 1.5,
    },
}


# Wide-stop trend presets: ATR trailing applies to every engine ("scalp"
# trades too), not just trend-engine trades.
_ATR_TRAIL_PRESETS = {"8", "13", "15", "18", "23", "28", "30"}

# Live stop floor: live scalping presets with an ATR stop tighter than this
# get widened (and their target scaled proportionally so R:R is preserved).
_LIVE_MIN_ATR_SL_MULT_DEFAULT = "1.0"


def apply_preset_feature_overrides(cfg, preset_key, live=False):
    """Apply per-preset feature overrides on top of the RR preset values.

    Presets 1-31 keep their original behaviour in non-live mode. Preset
    **32 "Trend Ignition"** opts into the full regime-detection stack
    (5-minute regime router + chop veto + trend engine). Preset **33 "Trend
    Runner"** uses the trend engine with ATR trailing and no fixed target.

    In live mode (``live=True``) every non-trend preset additionally gets the
    live envelope: regime detection + chop veto, a same-direction loss lock,
    a cooldown, faster 5m/15m MTF anchors, and a minimum ATR stop floor.
    """
    key = str(preset_key)

    # ---- Live stop floor (all presets, live mode only) ----
    if live and key != "6":
        floor = float(os.getenv("LIVE_MIN_ATR_SL_MULT", _LIVE_MIN_ATR_SL_MULT_DEFAULT)
                      or _LIVE_MIN_ATR_SL_MULT_DEFAULT)
        if bool(getattr(cfg, "use_atr_sl_tp", False)) or bool(getattr(cfg, "high_winrate_mode", False)):
            sl = float(getattr(cfg, "atr_sl_mult", 1.5) or 1.5)
            tp = float(getattr(cfg, "atr_tp_mult", 0.6) or 0.6)
            if 0 < sl < floor:
                scale = floor / sl
                cfg = replace(cfg, atr_sl_mult=floor,
                              atr_tp_mult=round(tp * scale, 6))

    # ---- Preset 32: Trend Ignition (full regime stack) ----
    if key == "32":
        return replace(
            cfg,
            regime_detection_enabled=True,
            regime_router_enabled=True,
            regime_scalp_only_in_range=True,
            regime_require_valid_entry=True,
            chop_veto_enabled=True,
            trend_engine_enabled=True,
            trend_sl_atr_mult=float(getattr(cfg, "atr_sl_mult", 1.8) or 1.8),
            trend_tp_atr_mult=float(getattr(cfg, "atr_tp_mult", 5.0) or 5.0),
            trend_trail_atr_mult=1.5,
            trend_breakeven_atr=1.0,
            trend_atr_trail_enabled=True,
            trend_exit_on_regime_flip=True,
            mtf_anchor_1m_primary="5min",
            mtf_anchor_1m_secondary="15min",
            mtf_strength_mode="rolling",
            mtf_neutral_pass_strength=0.60,
            mtf_transition_pass_enabled=True,
            mtf_slope_mode="atr",
            max_same_direction_losses=2,
            direction_lock_minutes=60,
            breakout_use_fractal_levels=True,
            pullback_require_established_trend=True,
        )

    # ---- Preset 33: Trend Runner (trend engine + ATR trail, no fixed TP) ----
    if key == "33":
        return replace(
            cfg,
            regime_detection_enabled=True,
            regime_router_enabled=True,
            chop_veto_enabled=True,
            trend_engine_enabled=True,
            trend_sl_atr_mult=float(getattr(cfg, "atr_sl_mult", 1.8) or 1.8),
            trend_tp_atr_mult=float(getattr(cfg, "atr_tp_mult", 20.0) or 20.0),
            trend_trail_atr_mult=1.5,
            trend_breakeven_atr=2.0,
            trend_atr_trail_enabled=True,
            trend_exit_on_regime_flip=True,
            atr_trail_all_engines=True,
            atr_trail_mult_default=1.5,
            atr_breakeven_mult_default=2.0,
            atr_tp_mult=float(getattr(cfg, "atr_tp_mult", 20.0) or 20.0),
            max_same_direction_losses=2,
            direction_lock_minutes=60,
            breakout_use_fractal_levels=True,
            pullback_require_established_trend=True,
            # 3min is excluded: replay data (2026-09-14..2026-12-11) shows
            # Trend Runner on 3min lost -206.89 (the only losing Trend Runner
            # timeframe), while 1min/2min/5min are all net positive.
            selected_timeframes=[TimeFrame.M1, TimeFrame.M2, TimeFrame.M5, TimeFrame.M10],
        )

    # ---- Preset 34: Ride The Trend (no fixed TP - ride every entry) ----
    if key == "34":
        return replace(
            cfg,
            ride_trend_mode=True,
            regime_detection_enabled=True,
            regime_router_enabled=True,
            chop_veto_enabled=True,
            trend_engine_enabled=False,
            atr_trail_all_engines=True,
            atr_trail_mult_default=1.5,
            atr_breakeven_mult_default=1.0,
            max_same_direction_losses=2,
            direction_lock_minutes=60,
            breakout_use_fractal_levels=True,
            pullback_require_established_trend=True,
            # Anti stop-hunt buffer: slightly wider stop so noise wicks do not
            # stop the trade out before the trend runs.
            sl_buffer_mult=0.15,
        )

    # ---- Wide trend presets: ATR trailing on every engine ----
    if key in _ATR_TRAIL_PRESETS:
        cfg = replace(
            cfg,
            atr_trail_all_engines=True,
            atr_trail_mult_default=1.5,
            atr_breakeven_mult_default=2.0,
        )

    # ---- Live envelope: regime context + loss locks + faster anchors ----
    if live and key not in ("6", "32", "33"):
        # Never weaken an explicitly-configured risk lock: only raise the
        # default (0-2 losses / 0-60 minutes) up to the live floor.
        _lock_losses = int(getattr(cfg, "max_same_direction_losses", 0) or 0)
        _lock_minutes = int(getattr(cfg, "direction_lock_minutes", 0) or 0)
        cfg = replace(
            cfg,
            regime_detection_enabled=True,
            regime_router_enabled=True,
            regime_scalp_only_in_range=False,
            regime_require_valid_entry=False,
            trend_engine_enabled=False,
            chop_veto_enabled=True,
            max_same_direction_losses=max(_lock_losses, 2),
            direction_lock_minutes=max(_lock_minutes, 60),
            cooldown_enabled=True,
            cooldown_bars=2,
            mtf_anchor_1m_primary="5min",
            mtf_anchor_1m_secondary="15min",
            breakout_use_fractal_levels=True,
            pullback_require_established_trend=True,
        )
    return cfg


class InputHandler:
    def collect(self, live_mode: bool = False, replay_mode: bool = False):
        _validate_all_presets_on_startup()
        print()
        print('=== 9/15 EMA Optimizer (v13 High-Winrate) ===')

        print()
        print('--- Manual Setup ---')
        symbol = input('Symbol label (report only) default NIFTY: ').strip() or 'NIFTY'

        live_feed_enabled = False
        live_feed_mode = "incremental"
        live_feed_warmup_days = 10
        live_feed_feed_mode = "quote"
        live_feed_recompute_on = "bar_close"
        live_feed_recompute_interval_sec = 60
        live_feed_trigger_tf = "1min"
        live_feed_run_until = "market_close"

        if not live_mode:
            try:
                from src.config import Config
                Config._load_env_files()
            except Exception:
                pass
            print()
            print('--- Data Source ---')
            print('  [1] Historical REST (default)')
            print('  [2] Live market feed (WebSocket)')
            data_source_choice = input('Choose data source [1/2] default 1: ').strip() or '1'

            if data_source_choice == '2':
                live_feed_enabled = True
                default_warmup = os.getenv('LIVE_FEED_WARMUP_DAYS', '10')
                live_feed_warmup_days = int(
                    input(f'Warm-up days from history (default {default_warmup}): ').strip()
                    or default_warmup
                )
                default_feed = os.getenv('LIVE_FEED_FEED_MODE', 'quote').lower()
                feed_raw = input(
                    f'Live feed packet [ticker/quote/full] default {default_feed}: '
                ).strip().lower() or default_feed
                live_feed_feed_mode = feed_raw if feed_raw in {'ticker', 'quote', 'full'} else 'quote'

                default_mode = os.getenv('LIVE_FEED_MODE', 'incremental').lower()
                mode_raw = input(
                    f'Live feed mode [snapshot/incremental] default {default_mode}: '
                ).strip().lower() or default_mode
                live_feed_mode = mode_raw if mode_raw in {'snapshot', 'incremental'} else 'incremental'

                default_recompute = os.getenv('LIVE_FEED_RECOMPUTE_ON', 'bar_close').lower()
                recompute_raw = input(
                    f'Recompute on [bar_close/interval] default {default_recompute}: '
                ).strip().lower() or default_recompute
                live_feed_recompute_on = (
                    recompute_raw if recompute_raw in {'bar_close', 'interval'} else 'bar_close'
                )
                if live_feed_recompute_on == 'interval':
                    default_interval = os.getenv('LIVE_FEED_RECOMPUTE_INTERVAL_SEC', '60')
                    live_feed_recompute_interval_sec = int(
                        input(f'Recompute interval seconds (default {default_interval}): ').strip()
                        or default_interval
                    )

                default_run_until = os.getenv('LIVE_FEED_RUN_UNTIL', 'market_close')
                run_until_raw = input(
                    f'Run until [market_close/manual/HH:MM] default {default_run_until}: '
                ).strip() or default_run_until
                live_feed_run_until = self._parse_run_until(run_until_raw)

        today_only = False
        if live_mode:
            today = datetime.now().date()
            from_date = (today - timedelta(days=5)).isoformat()
            to_date = today.isoformat()
            if not replay_mode:
                print(f'Live mode - using: {from_date} to {to_date}')
            today_only = True
        elif live_feed_enabled:
            today = datetime.now().date()
            from_date = (today - timedelta(days=max(0, live_feed_warmup_days))).isoformat()
            to_date = today.isoformat()
            today_only = True
            print(f'Live feed mode - warm-up from: {from_date} to {to_date}')
        else:
            days_raw = input('Days back (0 for today only, e.g. 365 for last 1 year) - leave blank to enter dates: ').strip()
            if days_raw:
                days = int(days_raw)
                today = datetime.now().date()
                if days == 0:
                    from_date = (today - timedelta(days=5)).isoformat()
                    to_date = today.isoformat()
                    print(f'Days=0 -> using today only: {to_date} (with {from_date}+ for EMA warmup)')
                    today_only = True
                else:
                    to_date = (today + timedelta(days=1)).isoformat()
                    from_date = (today - timedelta(days=days)).isoformat()
            else:
                from_date = input('From date YYYY-MM-DD: ').strip() or '2024-01-01'
                to_date = input('To date YYYY-MM-DD: ').strip() or '2024-12-31'
                from_date, to_date = self._validate_date_range(from_date, to_date)

        plan = (input('Run plan [single/gradual/optimize] default gradual: ').strip().lower() or 'gradual')
        if plan not in {'single','gradual','optimize'}:
            plan = 'gradual'
        if live_feed_enabled and plan == 'optimize':
            print('  [LIVE-FEED] plan=optimize is not supported on partial live data; switching to gradual.')
            plan = 'gradual'
        if replay_mode and plan == 'optimize':
            print('  [REPLAY] plan=optimize is not supported; switching to single.')
            plan = 'single'

        # Parameter optimization setup
        param_ranges = {}
        num_workers = 4
        if plan == 'optimize':
            print('\n=== Parameter Optimization Setup ===')
            opt_mode = input('Optimization mode [quick/full/extended/custom] default quick: ').strip().lower() or 'quick'

            # Set number of workers for multithreading
            num_workers_input = input('Number of parallel workers (default 4, recommended 4-8): ').strip()
            if num_workers_input:
                num_workers = int(num_workers_input)
                num_workers = max(1, min(num_workers, 16))  # Clamp between 1 and 16
            print(f'Using {num_workers} parallel workers')

            if opt_mode == 'quick':
                param_ranges = {
                    "ema_fast_period": [8, 9, 10],
                    "ema_slow_period": [15, 17, 19],
                    "min_slope_degrees": [25, 30, 35],
                    "risk_reward_ratio": [2.0, 2.5, 3.0],
                    "min_trend_bars": [0, 2],
                    "sl_buffer_mult": [0.0, 0.2],
                }
                print('Using quick parameter ranges (108 combinations)')
            elif opt_mode == 'full':
                # Load from template if available
                template_path = 'config/full_optimization_template.json'
                if os.path.isfile(template_path):
                    param_ranges = load_optimization_template(template_path)
                    num_combos = len(list(itertools.product(*param_ranges.values())))
                    print(f'Loaded parameter ranges from template (estimated {num_combos} combinations)')
                else:
                    param_ranges = {
                        "ema_fast_period": [7, 8, 9, 10, 11],
                        "ema_slow_period": [13, 15, 17, 19, 21],
                        "min_slope_degrees": [20, 25, 30, 35, 40],
                        "risk_reward_ratio": [1.5, 2.0, 2.5, 3.0],
                        "atr_sl_mult": [0.8, 1.0, 1.2, 1.5],
                        "atr_tp_mult": [0.8, 1.0, 1.2, 1.5, 2.0],
                        "min_trend_bars": [0, 1, 2, 3],
                        "sl_buffer_mult": [0.0, 0.1, 0.2, 0.3],
                        "swing_lookback": [3, 5, 7],
                        "min_range_atr_mult": [0.0, 0.3, 0.5],
                    }
                    print('Using full parameter ranges (67500 combinations - this will take significant time)')
            elif opt_mode == 'extended':
                # Load extended template with 15000+ combinations
                template_path = 'config/full_optimization_template.json'
                if os.path.isfile(template_path):
                    param_ranges = load_optimization_template(template_path)
                    num_combos = len(list(itertools.product(*param_ranges.values())))
                    print(f'Loaded comprehensive parameter ranges from template (estimated {num_combos} combinations)')
                    print('This will take 12-24 hours - recommended to run overnight')
                else:
                    print('Template not found, using custom mode')
            else:
                # Custom
                print('Enter parameter ranges (comma-separated values, or press Enter to skip):')
                fast_range = input('  Fast EMA periods (e.g., 8,9,10): ').strip()
                if fast_range:
                    param_ranges["ema_fast_period"] = [int(x) for x in fast_range.split(',')]
                slow_range = input('  Slow EMA periods (e.g., 15,17,19): ').strip()
                if slow_range:
                    param_ranges["ema_slow_period"] = [int(x) for x in slow_range.split(',')]
                slope_range = input('  Min slope degrees (e.g., 25,30,35): ').strip()
                if slope_range:
                    param_ranges["min_slope_degrees"] = [float(x) for x in slope_range.split(',')]
                rr_range = input('  Risk/Reward ratios (e.g., 2.0,2.5,3.0): ').strip()
                if rr_range:
                    param_ranges["risk_reward_ratio"] = [float(x) for x in rr_range.split(',')]
                trend_bars = input('  Min trend bars (optional, e.g., 0,2,3): ').strip()
                if trend_bars:
                    param_ranges["min_trend_bars"] = [int(x) for x in trend_bars.split(',')]
                sl_buf = input('  SL buffer mult (optional, e.g., 0.0,0.1,0.2): ').strip()
                if sl_buf:
                    param_ranges["sl_buffer_mult"] = [float(x) for x in sl_buf.split(',')]

            if not param_ranges:
                print('No parameter ranges specified, using quick mode')
                param_ranges = {
                    "ema_fast_period": [8, 9, 10],
                    "ema_slow_period": [15, 17, 19],
                    "min_slope_degrees": [25, 30, 35],
                    "risk_reward_ratio": [2.0, 2.5, 3.0],
                }

            # For optimization, allow selecting multiple timeframes or all
            tf_raw = input('Timeframes for optimization (comma-separated like 1m,5m,15m or ALL): ').strip().upper() or 'ALL'
            if tf_raw == 'ALL':
                selected = list(TimeFrame.optimizer_set())
                print(f'Optimizing for all timeframes: {[tf.value for tf in selected]}')
            else:
                parts = [p.strip() for p in tf_raw.split(',') if p.strip()]
                selected = [TimeFrame.from_user_input(p) for p in parts]
                print(f'Optimizing for timeframes: {[tf.value for tf in selected]}')
        else:
            selected = []
            if plan == 'single':
                tf_raw = input('Timeframes to run (comma-separated like 1m,2m,5m) or ALL: ').strip().lower()
                if tf_raw and tf_raw != 'all':
                    parts = [p.strip() for p in tf_raw.split(',') if p.strip()]
                    selected = [TimeFrame.from_user_input(p) for p in parts]

        if live_feed_enabled:
            default_trigger = self._smallest_timeframe(selected)
            trigger_raw = input(
                f'Trigger timeframe (default {default_trigger}): '
            ).strip().lower() or default_trigger
            try:
                live_feed_trigger_tf = TimeFrame.from_user_input(trigger_raw).value
            except ValueError:
                print(f'  [LIVE-FEED] Invalid trigger timeframe {trigger_raw!r}; using {default_trigger}')
                live_feed_trigger_tf = default_trigger

        fast = int(input('Fast EMA default 9: ').strip() or '9')
        slow = int(input('Slow EMA default 15: ').strip() or '15')
        slope = float(input('Min slope degrees default 30: ').strip() or '30')

        # Option to load optimal parameters from previous optimization
        load_optimal = input('Load optimal parameters from JSON? [y/N]: ').strip().lower() == 'y'
        optimal_params = {}
        if load_optimal:
            json_path = input('JSON file path (default: exports/parameter_optimization/best_parameters.json): ').strip()
            if not json_path:
                json_path = 'exports/parameter_optimization/best_parameters.json'
            if os.path.isfile(json_path):
                try:
                    optimal_params = load_json_file(json_path)
                    print(f'Loaded optimal parameters from {json_path}')
                    for param, value in optimal_params.items():
                        print(f'  {param}: {value}')
                except ConfigError as e:
                    print(f'ERROR loading optimal parameters: {e}')
                    print('  The JSON file is malformed; proceeding without optimal parameters.')
            else:
                print(f'File not found: {json_path}')

        # ----- Risk/Reward preset selector -----
        print()
        print('--- Risk/Reward Preset ---')
        print('  [0] Run ALL presets       - Try every preset and pick best PnL')
        for k, (label, desc, *_rest) in RR_PRESETS.items():
            print(f'  [{k}] {label:<24} - {desc}')
        preset_key = (input(f'Choose preset [0-{max(int(k) for k in RR_PRESETS)}] default 1: ').strip() or '1')
        if preset_key not in RR_PRESETS and preset_key != '0':
            preset_key = '1'
        run_all_presets = preset_key == '0'
        if run_all_presets:
            preset_key = '1'
        _label, _desc, p_sl, p_tp, p_rr, p_use_atr, p_high_wr = RR_PRESETS[preset_key]
        if run_all_presets:
            print('Selected: Run ALL presets (will iterate and report best)')
        else:
            print(f'Selected: {_label}')

        if preset_key == '6':
            high_wr = input('High win-rate mode? [y/N]: ').strip().lower() == 'y'
            target_wr = float(input('Target win rate % default 80: ').strip() or '80')
            confirm_next = input('Next-bar confirmation entry? [y/N]: ').strip().lower() == 'y'
            use_atr = input('Use ATR-based SL/TP? [y/N]: ').strip().lower() == 'y'
            atr_period = int(input('ATR period default 14: ').strip() or '14')
            atr_sl = float(input('ATR SL multiplier default 1.0: ').strip() or '1.0')
            atr_tp = float(input('ATR TP multiplier default 1.5: ').strip() or '1.5')
            rr = float(input('RR (legacy candle SL/TP) default 2: ').strip() or '2')
        else:
            high_wr = bool(p_high_wr)
            target_wr = 80.0
            confirm_next = False
            use_atr = bool(p_use_atr)
            atr_period = 14
            atr_sl = float(p_sl)
            atr_tp = float(p_tp)
            rr = float(p_rr)

        # Apply optimal params override (must be after preset assignment)
        if optimal_params:
            if 'ema_fast_period' in optimal_params:
                fast = optimal_params['ema_fast_period']
            if 'ema_slow_period' in optimal_params:
                slow = optimal_params['ema_slow_period']
            if 'min_slope_degrees' in optimal_params:
                slope = optimal_params['min_slope_degrees']
            if 'risk_reward_ratio' in optimal_params:
                rr = optimal_params['risk_reward_ratio']
            if 'atr_sl_mult' in optimal_params:
                atr_sl = optimal_params['atr_sl_mult']
            if 'atr_tp_mult' in optimal_params:
                atr_tp = optimal_params['atr_tp_mult']

        min_trades = int(input('Min trades for ranking default 5: ').strip() or '5')
        side_choice = (input('Allow trades [buy/sell/both] default both: ').strip().lower() or 'both')
        if side_choice not in {'buy', 'sell', 'both'}:
            side_choice = 'both'
        allow_long = side_choice in {'buy', 'both'}
        allow_short = side_choice in {'sell', 'both'}
        mode = (input('Mode [signals/trades/both] default both: ').strip().lower() or 'both')
        if mode not in {'signals','trades','both'}:
            mode = 'both'

        qty = int(input('Quantity default 1: ').strip() or '1')
        capital = float(input('Initial capital default 100000: ').strip() or '100000')

        # Max stop loss per timeframe
        max_sl_per_tf = {}
        enable_max_sl = input('Enable max stop limit per timeframe? [y/N]: ').strip().lower() == 'y'
        if enable_max_sl:
            print('Enter max stop loss for each timeframe (leave blank to skip):')
            for tf in TimeFrame.optimizer_set():
                max_sl = input(f'  Max stop loss for {tf.value} (e.g., 50 for 50 points): ').strip()
                if max_sl:
                    try:
                        max_sl_per_tf[tf.value] = float(max_sl)
                    except ValueError:
                        print(f'    Invalid value for {tf.value}, skipping')

        # Max target per timeframe
        max_tgt_per_tf = {}
        target_ranges = {}
        min_tgt_per_tf = {}
        pct_tgt_per_tf = {}
        conditional_tgt = {}
        multi_tp = {}
        trail_tgt = {}
        dyn_tgt = {}
        val_rules = {}

        use_json = input('Load advanced target config from JSON file? [y/N]: ').strip().lower() == 'y'
        if use_json:
            json_path = input('JSON file path (default: config/max_target_template.json): ').strip()
            if not json_path:
                json_path = 'config/max_target_template.json'
            if os.path.isfile(json_path):
                try:
                    data = load_json_file(json_path)
                    target_ranges = data.get('target_ranges_per_timeframe', {})
                    conditional_tgt = data.get('conditional_targets', {})
                    multi_tp = data.get('multiple_take_profit_levels', {})
                    trail_tgt = data.get('trailing_target', {})
                    dyn_tgt = data.get('dynamic_targets', {})
                    val_rules = data.get('validation_rules', {})

                    # Extract max values from target_ranges for backward compatibility
                    if target_ranges:
                        for tf, cfg_range in target_ranges.items():
                            if cfg_range and cfg_range.get('max') is not None:
                                max_tgt_per_tf[tf] = cfg_range['max']
                            if cfg_range and cfg_range.get('min') is not None:
                                min_tgt_per_tf[tf] = cfg_range['min']
                            if cfg_range and cfg_range.get('percentage') is not None:
                                pct_tgt_per_tf[tf] = cfg_range['percentage']

                    print(f'Loaded advanced target config from {json_path}')
                    if multi_tp.get('enabled'):
                        print(f'  - Multiple take-profit: {len(multi_tp.get("levels", []))} levels')
                    if trail_tgt.get('enabled'):
                        print(f'  - Trailing target enabled')
                    if dyn_tgt.get('enabled'):
                        print(f'  - Dynamic targets enabled')
                except ConfigError as e:
                    print(f'ERROR loading JSON: {e}')
                    print('  The JSON file is malformed; continuing without advanced target config.')
            else:
                print(f'File not found: {json_path}')
        else:
            enable_max_tgt = input('Enable max target limit per timeframe? [y/N]: ').strip().lower() == 'y'
            if enable_max_tgt:
                print('Enter max target for each timeframe (leave blank to skip):')
                for tf in TimeFrame.optimizer_set():
                    max_tgt = input(f'  Max target for {tf.value} (e.g., 100 for 100 points): ').strip()
                    if max_tgt:
                        try:
                            max_tgt_per_tf[tf.value] = float(max_tgt)
                        except ValueError:
                            print(f'    Invalid value for {tf.value}, skipping')

        # ---- Trade Improvement Options ----
        print()
        print('--- Trade Improvement Features ---')

        # Trailing stop
        trail_stop_enabled = input('Enable trailing stop loss? [y/N]: ').strip().lower() == 'y'
        trailing_stop = {
            "enabled": trail_stop_enabled,
            "trail_after_profit_pct": 0.5,
            "trail_distance_pct": 0.3,
        }
        if trail_stop_enabled:
            trail_after = input('  Activate trail after profit % default 0.5: ').strip()
            if trail_after:
                trailing_stop["trail_after_profit_pct"] = float(trail_after)
            trail_dist = input('  Trail distance % default 0.3: ').strip()
            if trail_dist:
                trailing_stop["trail_distance_pct"] = float(trail_dist)

        # Breakeven stop
        be_enabled = input('Enable breakeven stop? [y/N]: ').strip().lower() == 'y'
        breakeven_stop = {
            "enabled": be_enabled,
            "breakeven_trigger_pct": 0.5,
            "breakeven_buffer_pct": 0.1,
        }
        if be_enabled:
            be_trigger = input('  Trigger after % of target reached default 0.5: ').strip()
            if be_trigger:
                breakeven_stop["breakeven_trigger_pct"] = float(be_trigger)
            be_buffer = input('  Buffer above entry % default 0.1: ').strip()
            if be_buffer:
                breakeven_stop["breakeven_buffer_pct"] = float(be_buffer)

        # Volume filter
        vol_enabled = input('Enable volume confirmation? [y/N]: ').strip().lower() == 'y'
        volume_filter = {
            "enabled": vol_enabled,
            "volume_sma_period": 20,
            "volume_multiplier": 1.2,
        }
        if vol_enabled:
            vol_period = input('  Volume SMA period default 20: ').strip()
            if vol_period:
                volume_filter["volume_sma_period"] = int(vol_period)
            vol_mult = input('  Volume multiplier default 1.2: ').strip()
            if vol_mult:
                volume_filter["volume_multiplier"] = float(vol_mult)

        # Partial exits
        partial_enabled = input('Enable partial take-profit exits? [y/N]: ').strip().lower() == 'y'
        partial_exits = {
            "enabled": partial_enabled,
            "levels": [
                {"fraction": 0.33, "multiplier": 1.0},
                {"fraction": 0.33, "multiplier": 2.0},
                {"fraction": 0.34, "multiplier": 3.0},
            ],
        }

        # Stagnation exit
        stag_enabled = input('Enable stagnation exit (close trade after N bars)? [y/N]: ').strip().lower() == 'y'
        stag_bars = 5
        if stag_enabled:
            stag_bars = int(input('  Max bars before stagnation exit default 5: ').strip() or '5')

        # Cooldown
        cool_enabled = input('Enable signal cooldown (min bars between trades)? [y/N]: ').strip().lower() == 'y'
        cool_bars = 2
        if cool_enabled:
            cool_bars = int(input('  Min bars between signals default 2: ').strip() or '2')

        # ---- Enhanced Entry Logic ----
        print()
        print('--- Enhanced Entry Methods (alternative triggers) ---')
        crossover_entry = input('Enable EMA crossover entry (fast crosses slow)? [y/N]: ').strip().lower() == 'y'
        crossover_min_sl = 0.0
        if crossover_entry:
            crossover_min_sl = float(input('  Min fast EMA slope for crossover (0=none, default 0): ').strip() or '0')

        pullback_entry = input('Enable pullback-to-EMA entry? [y/N]: ').strip().lower() == 'y'
        pullback_max_atr = 0.5
        if pullback_entry:
            pullback_max_atr = float(input('  Max distance from EMA in ATR (default 0.5): ').strip() or '0.5')

        breakout_entry = input('Enable breakout entry (break recent range)? [y/N]: ').strip().lower() == 'y'
        breakout_bars = 5
        if breakout_entry:
            breakout_bars = int(input('  Breakout lookback bars (default 5): ').strip() or '5')

        pattern_free_entry = input('Enable pattern-free entry in strong trends? [y/N]: ').strip().lower() == 'y'
        pf_strength_mult = 1.5
        pf_allowed_tfs = ["1min", "2min"]
        pf_max_extension_atr = 1.5
        pf_momentum_lead = True
        if pattern_free_entry:
            pf_strength_mult = float(input('  Fast slope strength multiplier (default 1.5): ').strip() or '1.5')
            pf_tfs_raw = input(
                '  Allowed pattern-free timeframes (comma-separated, default 1min,2min; "all"=any): '
            ).strip() or '1min,2min'
            pf_allowed_tfs = [] if pf_tfs_raw.lower() == 'all' else [
                part.strip() for part in pf_tfs_raw.split(',') if part.strip()
            ]
            pf_max_extension_atr = float(
                input('  Max price extension from fast EMA in ATR (default 1.5, 0=off): ').strip() or '1.5'
            )
            pf_momentum_lead = input(
                '  Require fast EMA slope to lead slow EMA slope (momentum lead)? [Y/n]: '
            ).strip().lower() != 'n'

        blocked_raw = input(
            'Block any entry patterns? (comma-separated, blank=none, e.g. "Strong Trend"): '
        ).strip()
        blocked_patterns = [part.strip() for part in blocked_raw.split(',') if part.strip()]

        print()

        cfg = BacktestConfig(
            num_workers=num_workers,
            symbol=symbol,
            start_date=from_date,
            end_date=to_date,
            initial_capital=capital,
            quantity=qty,
            ema_fast_period=fast,
            ema_slow_period=slow,
            min_slope_degrees=slope,
            risk_reward_ratio=rr,
            min_trades_for_ranking=min_trades,
            evaluation_mode=mode,
            data_source='dhan_live_feed' if live_feed_enabled else 'dhan',
            live_feed_enabled=live_feed_enabled,
            live_feed_mode=live_feed_mode,
            live_feed_warmup_days=live_feed_warmup_days,
            live_feed_feed_mode=live_feed_feed_mode,
            live_feed_trigger_tf=live_feed_trigger_tf,
            live_feed_recompute_on=live_feed_recompute_on,
            live_feed_recompute_interval_sec=live_feed_recompute_interval_sec,
            live_feed_run_until=live_feed_run_until,
            allow_short=allow_short,
            allow_long=allow_long,
            selected_timeframes=selected,
            run_plan=plan,
            high_winrate_mode=high_wr,
            target_win_rate_pct=target_wr,
            confirm_next_bar=confirm_next,
            use_atr_sl_tp=use_atr,
            atr_period=atr_period,
            atr_sl_mult=atr_sl,
            atr_tp_mult=atr_tp,
            max_stop_loss_per_timeframe=max_sl_per_tf,
            max_target_per_timeframe=max_tgt_per_tf,
            target_ranges_per_timeframe=target_ranges,
            min_target_per_timeframe=min_tgt_per_tf,
            percentage_target_per_timeframe=pct_tgt_per_tf,
            conditional_targets=conditional_tgt,
            multiple_take_profit=multi_tp,
            trailing_target=trail_tgt,
            dynamic_targets=dyn_tgt,
            validation_rules=val_rules,
            param_ranges=param_ranges,
            trailing_stop=trailing_stop,
            breakeven_stop=breakeven_stop,
            volume_filter=volume_filter,
            partial_exits=partial_exits,
            stagnation_exit_enabled=stag_enabled,
            stagnation_bars=stag_bars,
            cooldown_enabled=cool_enabled,
            cooldown_bars=cool_bars,
            live_mode=live_mode or live_feed_enabled,
            allow_crossover_entry=crossover_entry,
            crossover_min_slope=crossover_min_sl,
            allow_pullback_entry=pullback_entry,
            pullback_max_distance_atr=pullback_max_atr,
            allow_breakout_entry=breakout_entry,
            breakout_lookback_bars=breakout_bars,
            allow_pattern_free_entry=pattern_free_entry,
            pattern_free_strength_mult=pf_strength_mult,
            pattern_free_allowed_timeframes=pf_allowed_tfs,
            pattern_free_max_extension_atr=pf_max_extension_atr,
            pattern_free_momentum_lead=pf_momentum_lead,
            blocked_patterns=blocked_patterns,
        )
        cfg = replace(cfg,
            run_all_presets=run_all_presets,
            today_only=today_only,
            preset_key=preset_key,
            preset_label=_label)
        cfg = apply_preset_feature_overrides(
            cfg, preset_key, live=bool(live_mode or live_feed_enabled))

        # Global ride-the-trend switch (live/replay only): when
        # RIDE_TREND_MODE=1 every preset stops booking fixed targets and
        # rides entries with ATR trailing + ATR breakeven instead.
        if (live_mode or live_feed_enabled) and _env_flag("RIDE_TREND_MODE"):
            cfg = replace(
                cfg,
                ride_trend_mode=True,
                atr_trail_all_engines=True,
                atr_trail_mult_default=1.5,
                atr_breakeven_mult_default=1.0,
                # Wider stop (10%) so noise wicks don't stop the trade out
                # before the trend can run.
                sl_buffer_mult=0.1,
            )

        # Replay applies its date/feed overrides after this method returns, so
        # validating the intermediate live config would be misleading. The
        # replay entry points validate the final config before running.
        if not replay_mode:
            _validate_on_collect(cfg)
        return cfg

    @staticmethod
    def _parse_run_until(value):
        raw = str(value or "market_close").strip()
        low = raw.lower()
        if low in ("market_close", "close"):
            return "market_close"
        if low in ("manual", "ctrl+c", "ctrlc"):
            return "manual"
        try:
            datetime.strptime(raw, "%H:%M")
            return raw
        except ValueError:
            print(f"  [LIVE-FEED] Invalid run-until {raw!r}; using market_close")
            return "market_close"

    @staticmethod
    def _smallest_timeframe(selected):
        order = [tf.value for tf in TimeFrame.optimizer_set()]
        chosen = [tf.value for tf in (selected or [])] or order
        for name in order:
            if name in chosen:
                return name
        return "1min"

    @staticmethod
    def _validate_date_range(from_date, to_date):
        today = datetime.now().date()
        max_window = BacktestConfig.date_max_future_window_days
        try:
            fd = datetime.fromisoformat(from_date).date()
            td = datetime.fromisoformat(to_date).date()
        except (ValueError, TypeError) as exc:
            print(f"  [DATE] Invalid date format: {exc}. Use YYYY-MM-DD.")
            return from_date, to_date

        if fd > td:
            print(f"  [DATE] start_date '{from_date}' is after end_date '{to_date}'. Swapping.")
            from_date, to_date = td.isoformat(), fd.isoformat()
            fd, td = td, fd

        cutoff = today + timedelta(days=max_window)
        if td > cutoff:
            trimmed = today - timedelta(days=1)
            print(
                f"  [DATE] end_date '{to_date}' is in the future "
                f"(cutoff={cutoff.isoformat()}). Auto-trimmed to yesterday: '{trimmed.isoformat()}'."
            )
            return from_date, trimmed.isoformat()

        return from_date, to_date

    def replay_base_config(self, scanner: bool = False):
        """Return the internal base config used by replay (no menu templates)."""
        base = SCANNER_REPLAY_BASE_TEMPLATE if scanner else REPLAY_BASE_TEMPLATE
        return self._apply_template(base, live_mode=True)

    @staticmethod
    def _parse_replay_dates(raw, default_day, today=None):
        """Parse the replay-date prompt.

        Accepts ``YYYY-MM-DD`` for one session, or a plain number ``N`` for a
        range: every calendar day from ``today - N`` through ``today``. The
        caller filters non-trading days so a shorthand range can skip
        weekends/holidays while an explicit bad date is still rejected.

        Returns ``(dates, days_back)`` where ``days_back`` is None for an
        explicit date.
        """
        text = str(raw or "").strip()
        if not text:
            return [default_day], None
        if text.isdigit():
            days_back = int(text)
            if days_back > 3650:
                raise ValueError(
                    f"days-back value {days_back} is too large (maximum 3650)."
                )
            today = today or datetime.now().date()
            start = today - timedelta(days=days_back)
            return (
                [start + timedelta(days=offset) for offset in range(days_back + 1)],
                days_back,
            )
        try:
            return [datetime.fromisoformat(text).date()], None
        except ValueError:
            raise ValueError(
                f"Invalid date {text!r}. Use YYYY-MM-DD or a number of days "
                "(e.g. 5 = today-5 through today)."
            )

    def collect_replay(self, scanner: bool = False):
        """Collect the minimal config needed to replay a past live session."""
        _validate_all_presets_on_startup()
        from src.services.ist_timezone import is_trading_day

        default_day = datetime.now().date() - timedelta(days=1)
        while default_day.weekday() >= 5:
            default_day -= timedelta(days=1)

        print()
        print("=== Replay live pipeline (market closed) ===")
        print(
            "  Tip: enter a number (e.g. 5) to replay every session from "
            "today-5 through today."
        )
        raw_date = input(
            "Replay date YYYY-MM-DD or days-back N "
            f"(default {default_day.isoformat()}): "
        ).strip()
        try:
            replay_dates, days_back = self._parse_replay_dates(raw_date, default_day)
        except ValueError as exc:
            print(f"  [REPLAY] {exc}")
            return None

        today = datetime.now().date()
        if any(day > today for day in replay_dates):
            print("  [REPLAY] Replay date cannot be in the future.")
            return None

        if days_back is None:
            if not is_trading_day(replay_dates[0]):
                print(f"  [REPLAY] {replay_dates[0]} is not an NSE trading day.")
                return None
        else:
            requested = len(replay_dates)
            replay_dates = [day for day in replay_dates if is_trading_day(day)]
            skipped = requested - len(replay_dates)
            if not replay_dates:
                print(
                    f"  [REPLAY] No NSE trading days in the last {days_back} "
                    f"day(s) "
                    f"({today - timedelta(days=days_back)} -> {today})."
                )
                return None
            print(
                f"  [REPLAY] Last {days_back} day(s): "
                f"{replay_dates[0].isoformat()} -> {replay_dates[-1].isoformat()}, "
                f"{len(replay_dates)} session(s)"
                + (f"; {skipped} non-trading day(s) skipped" if skipped else "")
            )

        speed_raw = input(
            "Replay speed [1x realtime / 60x / instant] default instant: "
        ).strip().lower() or "instant"
        if speed_raw in ("instant", "0", "max"):
            speed = 0.0
        elif speed_raw in ("1x", "realtime", "1"):
            speed = 1.0
        else:
            try:
                speed = float(speed_raw.rstrip("x"))
            except ValueError:
                speed = 60.0

        # Data source: bars (REST) or ticks (recorded live tick feed).
        # Tick replay rebuilds 1m bars through the exact same LiveBarBuilder
        # the live session used, so the backtest sees the same bars live built.
        # The ticks source is PER DATE: for multi-session replays each date
        # resolves its own recorded feed at run time, and dates without one
        # fall back to REST bars. Offering ticks as the default only makes
        # sense when every selected date has a recorded live session.
        ticks_by_date = {day: self._find_recorded_ticks(day) for day in replay_dates}
        missing_ticks = [day for day in replay_dates if not ticks_by_date.get(day)]
        if len(replay_dates) == 1:
            recorded_ticks = ticks_by_date.get(replay_dates[-1])
            source_default = "ticks" if recorded_ticks else "bars"
        else:
            recorded_ticks = None
            source_default = "bars" if missing_ticks else "ticks"
        if len(replay_dates) > 1 and missing_ticks:
            print(
                f"  [REPLAY] No recorded tick feed for "
                f"{len(missing_ticks)}/{len(replay_dates)} session(s): "
                + ", ".join(day.isoformat() for day in missing_ticks)
                + " (defaults to bars)"
            )
        source_raw = input(
            "Replay data source [bars/ticks] "
            f"default {source_default} "
            "(ticks = rebuild bars from the recorded live tick feed, like live): "
        ).strip().lower() or source_default
        if source_raw not in ("bars", "ticks"):
            source_raw = source_default
        replay_mode = source_raw
        replay_ticks_path = ""
        replay_skip_reconcile = True
        if replay_mode == "ticks":
            if len(replay_dates) == 1:
                # Single date: pin the exact file so the run fails loudly
                # if it disappears before the session starts.
                replay_ticks_path = recorded_ticks or ""
                if not recorded_ticks:
                    expected = os.path.join(
                        "exports",
                        f"live_feed_{replay_dates[-1].strftime('%Y%m%d')}",
                        f"ticks_{replay_dates[-1].strftime('%Y%m%d')}.csv",
                    )
                    print(
                        f"  [REPLAY] No recorded tick feed found for "
                        f"{replay_dates[-1]}. Run the live feed on that date first "
                        f"(expected: {expected}) or choose bars."
                    )
                else:
                    print(f"  [REPLAY] Using recorded ticks: {recorded_ticks}")
            else:
                # Multi-date: leave the path empty so every date resolves its
                # own recorded feed; dates without one fall back to REST bars.
                for day in replay_dates:
                    path = ticks_by_date.get(day)
                    print(
                        f"  [REPLAY] {day}: "
                        + (f"recorded ticks {path}" if path else "no recorded ticks (REST bars)")
                    )

        # Full strategy setup: reuse the manual backtesting flow so replay
        # exposes the same EMA, preset, risk, target and entry options.
        cfg = self.collect(live_mode=True, replay_mode=True)
        run_all_presets = bool(getattr(cfg, "run_all_presets", False))

        if str(getattr(cfg, "run_plan", "gradual")).lower() == "optimize":
            print("  [REPLAY] plan=optimize is not supported; using single.")
            cfg = replace(cfg, run_plan="single")

        warmup_raw = input("Warm-up days before replay date (default 5): ").strip() or "5"
        try:
            warmup_days = max(0, int(warmup_raw))
        except ValueError:
            warmup_days = 5

        start_date = (replay_dates[0] - timedelta(days=warmup_days)).isoformat()
        end_date = replay_dates[-1].isoformat()
        if scanner:
            step_raw = input("Scan step minutes default 1: ").strip() or "1"
            try:
                step = max(1, int(step_raw))
            except ValueError:
                step = 1
            cfg = replace(
                cfg,
                data_source="dhan_replay",
                run_plan="gradual",
                selected_timeframes=list(TimeFrame.optimizer_set()),
                replay_step_minutes=step,
            )
        else:
            # Tick replay mirrors the live session's minute-by-minute
            # evaluation, so incremental 1-minute cadence is the parity default.
            if replay_mode == "ticks":
                default_mode = "incremental"
            else:
                default_mode = "snapshot" if run_all_presets else "incremental"
            feed_mode = input(
                f"Live feed mode [snapshot/incremental] default {default_mode} "
                "(snapshot = one full-day run, fastest): "
            ).strip().lower() or default_mode
            if feed_mode not in ("snapshot", "incremental"):
                feed_mode = default_mode

            # Recompute cadence controls how often the full backtest pipeline
            # runs. Replay speed only changes wall-clock sleeps, so a 1-minute
            # cadence still pays the full compute cost 375 times per session.
            # ALL presets is especially heavy, so default it to a coarser
            # cadence that still samples the whole day.
            recompute_minutes = 1
            recompute_on = "bar_close"
            if feed_mode == "incremental":
                if replay_mode == "ticks":
                    default_cadence = "1"
                    cadence_help = "1 = every minute, exactly like the live session"
                elif run_all_presets:
                    default_cadence = "15"
                    cadence_help = "1=~2h, 15=~7min, 30=~4min, 60=~2min"
                else:
                    default_cadence = "3"
                    cadence_help = "1=~4min, 2=~2min, 3=~76s"
                cadence_raw = input(
                    "Recompute every N simulated minutes "
                    f"[{cadence_help}] default {default_cadence}: "
                ).strip() or default_cadence
                try:
                    recompute_minutes = max(1, int(cadence_raw))
                except ValueError:
                    recompute_minutes = int(default_cadence)
                if recompute_minutes > 1:
                    recompute_on = "interval"

            # REST reconciliation: the live feed replaced tick-built bars with
            # official REST bars (within tolerance) at finalize time. Mirror
            # that by default in tick mode.
            if replay_mode == "ticks":
                rec_raw = input(
                    "Apply REST reconciliation like the live feed did? [Y/n] "
                    "default Y: "
                ).strip().lower()
                replay_skip_reconcile = rec_raw in ("n", "no")

            cfg = replace(
                cfg,
                data_source="dhan_live_feed",
                live_feed_enabled=True,
                live_feed_mode=feed_mode,
                live_feed_trigger_tf="1min",
                live_feed_recompute_on=recompute_on,
                live_feed_recompute_interval_sec=recompute_minutes * 60,
                live_feed_run_until="market_close",
                live_feed_warmup_days=warmup_days,
            )

        cfg = replace(
            cfg,
            start_date=start_date,
            end_date=end_date,
            replay_enabled=True,
            replay_date=replay_dates[-1].isoformat(),
            replay_dates=[day.isoformat() for day in replay_dates],
            replay_speed=speed,
            replay_start_time="09:15",
            replay_end_time="",
            replay_force_paper=True,
            live_feed_warmup_days=warmup_days,
            live_mode=True,
            today_only=True,
            replay_mode=replay_mode,
            replay_ticks_path=replay_ticks_path,
            replay_skip_reconcile=replay_skip_reconcile,
        )
        return cfg

    def _find_recorded_ticks(self, day):
        """Return the recorded live tick feed path for ``day`` if it exists."""
        import os as _os
        day_str = day.strftime("%Y%m%d")
        path = _os.path.join("exports", f"live_feed_{day_str}", f"ticks_{day_str}.csv")
        return path if _os.path.isfile(path) else ""

    def _apply_template(self, tmpl, live_mode):
        v = tmpl["values"]
        symbol = v.get("symbol", "NIFTY")
        today = datetime.now().date()
        today_only = False

        if live_mode:
            from_date = (today - timedelta(days=5)).isoformat()
            to_date = today.isoformat()
            today_only = True
        elif "days" in v:
            days = v["days"]
            if days == 0:
                from_date = (today - timedelta(days=5)).isoformat()
                to_date = today.isoformat()
                today_only = True
            else:
                to_date = (today + timedelta(days=1)).isoformat()
                from_date = (today - timedelta(days=days)).isoformat()
        else:
            from_date = (today - timedelta(days=30)).isoformat()
            to_date = (today + timedelta(days=1)).isoformat()

        plan = v.get("plan", "gradual")
        param_ranges = {}
        num_workers = v.get("num_workers", 4)
        selected = []

        if plan == "optimize":
            if plan == "optimize":
                num_workers = v.get("num_workers", 8)
                opt_mode = v.get("opt_mode", "quick")
                if opt_mode == "quick":
                    param_ranges = {
                        "ema_fast_period": [8, 9, 10],
                        "ema_slow_period": [15, 17, 19],
                        "min_slope_degrees": [25, 30, 35],
                        "risk_reward_ratio": [2.0, 2.5, 3.0],
                    }
                elif opt_mode in ("full", "extended"):
                    template_path = "config/full_optimization_template.json"
                    if os.path.isfile(template_path):
                        param_ranges = load_optimization_template(template_path)
                    if not param_ranges:
                        param_ranges = {
                            "ema_fast_period": [7, 8, 9, 10, 11],
                            "ema_slow_period": [13, 15, 17, 19, 21],
                            "min_slope_degrees": [20, 25, 30, 35, 40],
                            "risk_reward_ratio": [1.5, 2.0, 2.5, 3.0],
                            "atr_sl_mult": [0.8, 1.0, 1.2, 1.5],
                            "atr_tp_mult": [0.8, 1.0, 1.2, 1.5, 2.0],
                        }

            tf_raw = v.get("timeframes", "ALL")
            if tf_raw == "ALL":
                selected = list(TimeFrame.optimizer_set())
            else:
                parts = [p.strip() for p in tf_raw.split(",") if p.strip()]
                selected = [TimeFrame.from_user_input(p) for p in parts]
        elif plan == "single":
            selected = []

        # --- Preset ---
        preset_key = str(v.get("preset", "1"))
        run_all_presets = preset_key == "0"
        if run_all_presets:
            preset_key = "1"
        _label, _desc, p_sl, p_tp, p_rr, p_use_atr, p_high_wr = RR_PRESETS[preset_key]
        high_wr = bool(p_high_wr)
        target_wr = 80.0
        confirm_next = False
        use_atr = bool(p_use_atr)
        atr_period = 14
        atr_sl = float(p_sl)
        atr_tp = float(p_tp)
        rr = float(p_rr)

        fast = v.get("fast_ema", 9)
        slow = v.get("slow_ema", 15)
        slope = v.get("slope", 30)

        min_trades = v.get("min_trades", 5)
        side_choice = str(v.get("side", "both")).strip().lower()
        allow_long = side_choice in ("buy", "both")
        allow_short = side_choice in ("sell", "both")
        mode = v.get("mode", "both")

        qty = v.get("qty", 1)
        capital = v.get("capital", 100000.0)

        max_sl_per_tf = {}
        max_tgt_per_tf = {}
        target_ranges = {}
        min_tgt_per_tf = {}
        pct_tgt_per_tf = {}
        conditional_tgt = {}
        multi_tp = {}
        trail_tgt = {}
        dyn_tgt = {}
        val_rules = {}

        # --- Trade Improvement Features ---
        ts = v.get("trailing_stop", False)
        trailing_stop = {
            "enabled": ts,
            "trail_after_profit_pct": v.get("trail_after_pct", 0.5),
            "trail_distance_pct": v.get("trail_dist_pct", 0.3),
        }

        be = v.get("breakeven", False)
        breakeven_stop = {
            "enabled": be,
            "breakeven_trigger_pct": v.get("be_trigger_pct", 0.5),
            "breakeven_buffer_pct": v.get("be_buffer_pct", 0.1),
        }

        vol = v.get("volume_filter", False)
        volume_filter = {
            "enabled": vol,
            "volume_sma_period": 20,
            "volume_multiplier": 1.2,
        }

        partial_enabled = v.get("partial_exits", False)
        partial_exits = {
            "enabled": partial_enabled,
            "levels": [
                {"fraction": 0.33, "multiplier": 1.0},
                {"fraction": 0.33, "multiplier": 2.0},
                {"fraction": 0.34, "multiplier": 3.0},
            ],
        }

        stag_enabled = v.get("stagnation", False)
        stag_bars = v.get("stag_bars", 5)

        cool_enabled = v.get("cooldown", False)
        cool_bars = v.get("cool_bars", 2)

        cfg = BacktestConfig(
            num_workers=num_workers,
            symbol=symbol,
            start_date=from_date,
            end_date=to_date,
            initial_capital=capital,
            quantity=qty,
            ema_fast_period=fast,
            ema_slow_period=slow,
            min_slope_degrees=slope,
            risk_reward_ratio=rr,
            min_trades_for_ranking=min_trades,
            evaluation_mode=mode,
            data_source="dhan",
            allow_short=allow_short,
            allow_long=allow_long,
            selected_timeframes=selected,
            run_plan=plan,
            high_winrate_mode=high_wr,
            target_win_rate_pct=target_wr,
            confirm_next_bar=confirm_next,
            use_atr_sl_tp=use_atr,
            atr_period=atr_period,
            atr_sl_mult=atr_sl,
            atr_tp_mult=atr_tp,
            max_stop_loss_per_timeframe=max_sl_per_tf,
            max_target_per_timeframe=max_tgt_per_tf,
            target_ranges_per_timeframe=target_ranges,
            min_target_per_timeframe=min_tgt_per_tf,
            percentage_target_per_timeframe=pct_tgt_per_tf,
            conditional_targets=conditional_tgt,
            multiple_take_profit=multi_tp,
            trailing_target=trail_tgt,
            dynamic_targets=dyn_tgt,
            validation_rules=val_rules,
            param_ranges=param_ranges,
            trailing_stop=trailing_stop,
            breakeven_stop=breakeven_stop,
            volume_filter=volume_filter,
            partial_exits=partial_exits,
            stagnation_exit_enabled=stag_enabled,
            stagnation_bars=stag_bars,
            cooldown_enabled=cool_enabled,
            cooldown_bars=cool_bars,
            live_mode=live_mode,
            allow_crossover_entry=v.get("crossover_entry", False),
            crossover_min_slope=v.get("crossover_min_slope", 0.0),
            allow_pullback_entry=v.get("pullback_entry", False),
            pullback_max_distance_atr=v.get("pullback_max_atr", 0.5),
            allow_breakout_entry=v.get("breakout_entry", False),
            breakout_lookback_bars=v.get("breakout_lookback", 5),
            allow_pattern_free_entry=v.get("pattern_free_entry", False),
            pattern_free_strength_mult=v.get("pf_strength_mult", 1.5),
            pattern_free_allowed_timeframes=_as_str_list(
                v.get("pattern_free_allowed_timeframes"), ["1min", "2min"]
            ),
            pattern_free_max_extension_atr=float(
                v.get("pattern_free_max_extension_atr", 1.5)
            ),
            pattern_free_momentum_lead=bool(v.get("pf_momentum_lead", True)),
            blocked_patterns=_as_str_list(v.get("blocked_patterns"), []),
        )
        cfg = replace(cfg,
            run_all_presets=run_all_presets,
            today_only=today_only,
            preset_key=preset_key,
            preset_label=_label)
        cfg = apply_preset_feature_overrides(cfg, preset_key, live=False)
        _validate_on_collect(cfg)
        return cfg


def _validate_on_collect(cfg):
    try:
        from src.services.config_validator import validate_config, print_validation_summary
        result = validate_config(cfg, strict_mode=False)
        print_validation_summary(result, context=cfg.preset_label or "main config")
        if result.has_errors:
            print("  WARNING: Config has validation errors. Backtest results may be unreliable.")
    except ImportError:
        pass
