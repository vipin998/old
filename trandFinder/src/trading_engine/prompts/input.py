"""Interactive configuration collection for the live engine.

Extracted from the original project's ``src/ui/input_handler.py``. The prompt
sequence and defaults are byte-for-byte identical so that the original answers
file (``config/quick_Live_answers.txt``) drives exactly the same configuration
— blank lines are meaningful "accept the default" answers and are preserved by
the answers feeder (see :mod:`trading_engine.answers`).
"""

from __future__ import annotations

import itertools
import logging
import os
from dataclasses import replace
from datetime import date, datetime, timedelta

from trading_engine.config import Config
from trading_engine.models import BacktestConfig, TimeFrame
from trading_engine.risk.presets import RR_PRESETS, apply_preset_feature_overrides
from trading_engine.utils.json_loader import (
    ConfigError,
    load_json_file,
    load_optimization_template,
)

_prompts_log = logging.getLogger(__name__)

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


def _grid_values(param_ranges) -> list:
    """Return the parameter-range lists of a grid for itertools.product."""
    from typing import Any, Iterable, cast

    return [cast(Iterable[Any], list(values)) for values in param_ranges.values()]


def _validate_all_presets_on_startup():
    """Validate every RR preset once per process and print any issues."""
    global _PRESET_VALIDATION_DONE
    if _PRESET_VALIDATION_DONE:
        return
    _PRESET_VALIDATION_DONE = True

    try:
        from trading_engine.utils.validation import validate_config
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


class InputHandler:
    """Collects a :class:`BacktestConfig` through the interactive prompt flow."""

    def collect(self):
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

        try:
            Config._load_env_files()
        except Exception:
            pass
        print()
        print('--- Data Source ---')
        print('  [2] Live market feed (WebSocket) - the only source in this build')
        # Exactly one line is consumed here so the original answers file
        # (which answers "2") keeps working unchanged; historical REST is
        # not part of the extracted live engine.
        input('Choose data source [2] default 2: ').strip()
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

        # Historical REST mode does not exist in this build; the live feed
        # is always enabled.
        today = datetime.now().date()
        from_date = (today - timedelta(days=max(0, live_feed_warmup_days))).isoformat()
        to_date = today.isoformat()
        today_only = True
        print(f'Live feed mode - warm-up from: {from_date} to {to_date}')

        plan = (input('Run plan [single/gradual/optimize] default gradual: ').strip().lower() or 'gradual')
        if plan not in {'single','gradual','optimize'}:
            plan = 'gradual'
        if live_feed_enabled and plan == 'optimize':
            print('  [LIVE-FEED] plan=optimize is not supported on partial live data; switching to gradual.')
            plan = 'gradual'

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
                    num_combos = len(list(itertools.product(*_grid_values(param_ranges))))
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
                    num_combos = len(list(itertools.product(*_grid_values(param_ranges))))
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
                _prompts_log.warning("[prompts] JSON file not found: %s (tried cwd/config/project root)", json_path)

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
            # Non-"6" presets always define numeric SL/TP/RR values.
            assert p_sl is not None and p_tp is not None and p_rr is not None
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
                        print('  - Trailing target enabled')
                    if dyn_tgt.get('enabled'):
                        print('  - Dynamic targets enabled')
                except ConfigError as e:
                    print(f'ERROR loading JSON: {e}')
                    print('  The JSON file is malformed; continuing without advanced target config.')
            else:
                print(f'File not found: {json_path}')
                _prompts_log.warning("[prompts] advanced target config not found: %s "
                                     "(multi-TP/trailing/dynamic targets NOT applied)", json_path)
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
            from trading_engine.utils.guards import parse_trail_after, parse_trailing_pct
            trail_after = input('  Activate trail after profit % default 0.5: ').strip()
            if trail_after:
                try:
                    trailing_stop["trail_after_profit_pct"] = parse_trail_after(trail_after, default=0.5)
                except ValueError as exc:
                    print(f"    Invalid value ({exc}); using default 0.5")
            trail_dist = input('  Trail distance % default 0.3: ').strip()
            if trail_dist:
                try:
                    trailing_stop["trail_distance_pct"] = parse_trailing_pct(
                        trail_dist, field="trail_distance_pct", default=0.3
                    )
                except ValueError as exc:
                    print(f"    Invalid value ({exc}); using default 0.3")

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

        # ---- Data mode: LIVE (default) | HISTORICAL (replay recorded ticks) ----
        # HISTORICAL runs the exact live pipeline on recorded ticks; set
        # DATA_MODE / REPLAY_DATE / REPLAY_SPEED via env for non-interactive
        # runs (the answers file only answers the data-mode prompt).
        default_data_mode = (os.getenv("DATA_MODE", "") or "LIVE").strip().upper()
        try:
            data_mode_raw = input(
                f'Data mode [LIVE/HISTORICAL] default {default_data_mode}: '
            ).strip().upper() or default_data_mode
        except EOFError:
            data_mode_raw = default_data_mode
        data_mode = data_mode_raw if data_mode_raw in ("LIVE", "HISTORICAL") else "LIVE"

        replay_date = (os.getenv("REPLAY_DATE", "") or "").strip()
        replay_speed = 60.0
        if data_mode == "HISTORICAL":
            try:
                replay_date = input(
                    f'Replay date YYYY-MM-DD (default {replay_date or "today"}): '
                ).strip() or replay_date
            except EOFError:
                pass
            default_speed = (os.getenv("REPLAY_SPEED", "") or "").strip()
            try:
                speed_raw = input(
                    f'Replay speed (0=instant, 60=60x; default {default_speed or "60"}): '
                ).strip() or default_speed or "60"
                replay_speed = float(speed_raw)
            except (EOFError, ValueError):
                replay_speed = float(default_speed or "60")

            # The warm-up window must end on the replay date, not wall-clock
            # today: warm_up() reads cfg.start_date/end_date.
            replay_d = date.fromisoformat(replay_date) if replay_date else today
            from_date = (replay_d - timedelta(days=max(0, live_feed_warmup_days))).isoformat()
            to_date = replay_d.isoformat()
            print(f'Live feed mode - historical replay: warm-up from {from_date} '
                  f'to {to_date} | speed={replay_speed:g}x')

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
            data_mode=data_mode,
            replay_date=replay_date,
            replay_speed=replay_speed,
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
            live_mode=True,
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
        cfg = apply_preset_feature_overrides(cfg, preset_key, live=True)

        # Global ride-the-trend switch: when RIDE_TREND_MODE=1 every preset
        # stops booking fixed targets and rides entries with ATR trailing +
        # ATR breakeven instead.
        if _env_flag("RIDE_TREND_MODE"):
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

        _validate_on_collect(cfg)
        _prompts_log.debug(
            "[flow] prompts: config built | symbol=%s tf=%s warmup_days=%s feed=%s "
            "preset=%s qty=%s capital=%s",
            cfg.symbol,
            cfg.live_feed_trigger_tf,
            cfg.live_feed_warmup_days,
            cfg.live_feed_feed_mode,
            cfg.preset_key,
            cfg.quantity,
            cfg.initial_capital,
        )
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


def _validate_on_collect(cfg):
    from trading_engine.utils.validation import (
        print_validation_summary,
        validate_config,
    )
    result = validate_config(cfg, strict_mode=False)
    print_validation_summary(result, context=cfg.preset_label or "main config")
    if result.has_errors:
        print("  WARNING: Config has validation errors. Backtest results may be unreliable.")
