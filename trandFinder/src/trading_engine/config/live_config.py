"""TOML configuration loader for the live engine.

The answers file (``config/quick_Live_answers.txt``) remains the canonical
Quick-Live configuration and is supported verbatim. This module adds a
declarative alternative: a TOML file that maps 1:1 onto
:class:`trading_engine.models.BacktestConfig`, so the same engine can be
driven without the interactive prompt flow (see ``config/live.toml.example``).

Fields mirror the prompt answers exactly — defaults match the prompts, and
the same per-preset overrides (:func:`apply_preset_feature_overrides`) and
validation are applied.
"""

from __future__ import annotations

import logging
import os
import tomllib
from dataclasses import replace
from typing import Any, Dict, List

from trading_engine.models import BacktestConfig, TimeFrame
from trading_engine.risk.presets import RR_PRESETS, apply_preset_feature_overrides

_config_log = logging.getLogger(__name__)


class LiveConfigError(ValueError):
    """Raised when the TOML live configuration is missing or invalid."""


class _Section:
    """Small helper that applies defaults and reports unknown/missing keys."""

    def __init__(self, section: str, data: dict, defaults: dict):
        self.section = section
        self.data = data or {}
        self.defaults = dict(defaults)

    def value(self, key: str, default=None, cast=None, choices=None):
        if key not in self.data:
            return self.defaults.get(key, default)
        raw = self.data[key]
        if choices is not None and raw not in choices:
            raise LiveConfigError(
                f"[{self.section}] {key}={raw!r} is not one of {sorted(choices)}"
            )
        if cast is None:
            return raw
        try:
            return cast(raw)
        except (TypeError, ValueError) as exc:
            raise LiveConfigError(
                f"[{self.section}] {key}={raw!r} cannot be parsed: {exc}"
            ) from exc


def _as_list(value, default=None) -> List[str]:
    if value is None:
        value = default
    if value is None:
        return []
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    return [str(part).strip() for part in value if str(part).strip()]


def load_live_config_from_toml(path: str) -> BacktestConfig:
    """Build a live-feed :class:`BacktestConfig` from a TOML file.

    Args:
        path: Path to the TOML configuration file.

    Raises:
        LiveConfigError: If the file is missing/unparsable or contains an
            invalid value.
    """
    if not os.path.isfile(path):
        raise LiveConfigError(f"Live config file not found: {path}")
    try:
        with open(path, "rb") as fh:
            doc = tomllib.load(fh)
    except tomllib.TOMLDecodeError as exc:
        raise LiveConfigError(f"Cannot parse {path}: {exc}") from exc

    live = _Section("live", doc.get("live", {}), {
        "symbol": "NIFTY",
        "warmup_days": 10,
        "feed_mode": "full",
        "mode": "incremental",
        "recompute_on": "bar_close",
        "recompute_interval_sec": 60,
        "run_until": "market_close",
        "trigger_tf": "1min",
        "run_plan": "gradual",
        "start_date": None,
        "end_date": None,
    })
    strategy = _Section("strategy", doc.get("strategy", {}), {
        "fast_ema": 9,
        "slow_ema": 15,
        "min_slope_degrees": 30.0,
        "load_optimal": None,
    })
    risk = _Section("risk", doc.get("risk", {}), {
        "preset": "0",
        "min_trades": 5,
        "side": "both",
        "mode": "both",
        "quantity": 1,
        "capital": 100000.0,
        "max_stop_limit": False,
        "target_config": "config/max_target_template.json",
    })
    improvements = _Section("improvements", doc.get("improvements", {}), {
        "trailing_stop": False,
        "breakeven": False,
        "volume_filter": True,
        "volume_sma_period": 20,
        "volume_multiplier": 1.2,
        "partial_exits": False,
        "stagnation": False,
        "cooldown": False,
    })
    performance = _Section("performance", doc.get("performance", {}), {
        "perf_enabled": True,
        "shared_cache_enabled": True,
        "workers": 1,
        "parallel_enabled": False,
        "worker_max": 4,
        "reserved_cpu_cores": 2,
        "reserved_ram_gb": 4.0,
        "snapshot_cache_enabled": True,
        "export_mode": "full",
        "log_profile": "verbose",
    })
    entries = _Section("entries", doc.get("entries", {}), {
        "crossover": True,
        "crossover_min_slope": 5.0,
        "pullback": True,
        "pullback_max_atr": 0.5,
        "breakout": True,
        "breakout_lookback": 5,
        "pattern_free": True,
        "pattern_free_strength_mult": 1.5,
        "pattern_free_allowed_timeframes": ["1min", "2min"],
        "pattern_free_max_extension_atr": 1.5,
        "pattern_free_momentum_lead": True,
        "blocked_patterns": [],
    })

    symbol = str(live.value("symbol", cast=str))
    warmup_days = int(live.value("warmup_days", cast=int))
    feed_mode = str(live.value("feed_mode", cast=str, choices={"ticker", "quote", "full"}))
    mode = str(live.value("mode", cast=str, choices={"snapshot", "incremental"}))
    recompute_on = str(live.value("recompute_on", cast=str, choices={"bar_close", "interval"}))
    run_until = str(live.value("run_until", cast=str))
    plan = str(live.value("run_plan", cast=str, choices={"single", "gradual"}))
    if plan == "optimize":
        raise LiveConfigError(
            "[live] run_plan=optimize is not supported for live-fed backtests"
        )

    trigger_raw = str(live.value("trigger_tf", cast=str))
    try:
        trigger_tf = TimeFrame.from_user_input(trigger_raw).value
    except ValueError as exc:
        raise LiveConfigError(f"[live] trigger_tf={trigger_raw!r} is invalid") from exc

    from_date = str(live.value("start_date") or _days_ago_iso(warmup_days))
    to_date = str(live.value("end_date") or _today_iso())

    preset_key = str(risk.value("preset", cast=str))
    run_all_presets = preset_key == "0"
    if run_all_presets:
        preset_key = "1"
    if preset_key not in RR_PRESETS:
        raise LiveConfigError(f"[risk] preset={preset_key} is not a configured preset")
    if preset_key == "6":
        raise LiveConfigError(
            "[risk] preset 6 (Custom) needs the interactive prompts to collect "
            "its manual SL/TP/RR values; use presets 0-5 or 7-34 in TOML mode"
        )
    _label, _desc, p_sl, p_tp, p_rr, p_use_atr, p_high_wr = RR_PRESETS[preset_key]
    assert p_sl is not None and p_tp is not None and p_rr is not None

    side = str(risk.value("side", cast=str, choices={"buy", "sell", "both"}))
    eval_mode = str(risk.value("mode", cast=str, choices={"signals", "trades", "both"}))

    target_config = str(risk.value("target_config", cast=str))
    target_ranges: Dict[str, Any] = {}
    conditional_tgt: Dict[str, Any] = {}
    multi_tp: Dict[str, Any] = {}
    trail_tgt: Dict[str, Any] = {}
    dyn_tgt: Dict[str, Any] = {}
    val_rules: Dict[str, Any] = {}
    max_tgt_per_tf: Dict[str, float] = {}
    min_tgt_per_tf: Dict[str, float] = {}
    pct_tgt_per_tf: Dict[str, float] = {}
    if target_config and os.path.isfile(target_config):
        from trading_engine.utils.json_loader import load_json_file

        data = load_json_file(target_config)
        target_ranges = data.get("target_ranges_per_timeframe", {})
        conditional_tgt = data.get("conditional_targets", {})
        multi_tp = data.get("multiple_take_profit_levels", {})
        trail_tgt = data.get("trailing_target", {})
        dyn_tgt = data.get("dynamic_targets", {})
        val_rules = data.get("validation_rules", {})
        for tf_name, cfg_range in target_ranges.items():
            if cfg_range and cfg_range.get("max") is not None:
                max_tgt_per_tf[tf_name] = cfg_range["max"]
            if cfg_range and cfg_range.get("min") is not None:
                min_tgt_per_tf[tf_name] = cfg_range["min"]
            if cfg_range and cfg_range.get("percentage") is not None:
                pct_tgt_per_tf[tf_name] = cfg_range["percentage"]
    elif target_config:
        raise LiveConfigError(
            f"[risk] target_config {target_config!r} not found — this build "
            f"fails loudly instead of silently skipping the advanced targets"
        )

    cfg = BacktestConfig(
        symbol=symbol,
        start_date=from_date,
        end_date=to_date,
        initial_capital=float(risk.value("capital", cast=float)),
        quantity=int(risk.value("quantity", cast=int)),
        ema_fast_period=int(strategy.value("fast_ema", cast=int)),
        ema_slow_period=int(strategy.value("slow_ema", cast=int)),
        min_slope_degrees=float(strategy.value("min_slope_degrees", cast=float)),
        risk_reward_ratio=float(p_rr),
        min_trades_for_ranking=int(risk.value("min_trades", cast=int)),
        evaluation_mode=eval_mode,
        data_source="dhan_live_feed",
        live_feed_enabled=True,
        live_feed_mode=mode,
        live_feed_warmup_days=warmup_days,
        live_feed_feed_mode=feed_mode,
        live_feed_trigger_tf=trigger_tf,
        live_feed_recompute_on=recompute_on,
        live_feed_recompute_interval_sec=int(
            live.value("recompute_interval_sec", cast=int)
        ),
        live_feed_run_until=run_until,
        allow_short=side in ("sell", "both"),
        allow_long=side in ("buy", "both"),
        selected_timeframes=[],
        run_plan=plan,
        high_winrate_mode=bool(p_high_wr),
        target_win_rate_pct=80.0,
        confirm_next_bar=False,
        use_atr_sl_tp=bool(p_use_atr),
        atr_period=14,
        atr_sl_mult=float(p_sl),
        atr_tp_mult=float(p_tp),
        max_stop_loss_per_timeframe={},
        max_target_per_timeframe=max_tgt_per_tf,
        target_ranges_per_timeframe=target_ranges,
        min_target_per_timeframe=min_tgt_per_tf,
        percentage_target_per_timeframe=pct_tgt_per_tf,
        conditional_targets=conditional_tgt,
        multiple_take_profit=multi_tp,
        trailing_target=trail_tgt,
        dynamic_targets=dyn_tgt,
        validation_rules=val_rules,
        param_ranges={},
        trailing_stop={
            "enabled": bool(improvements.value("trailing_stop", cast=bool)),
            "trail_after_profit_pct": 0.5,
            "trail_distance_pct": 0.3,
        },
        breakeven_stop={
            "enabled": bool(improvements.value("breakeven", cast=bool)),
            "breakeven_trigger_pct": 0.5,
            "breakeven_buffer_pct": 0.1,
        },
        volume_filter={
            "enabled": bool(improvements.value("volume_filter", cast=bool)),
            "volume_sma_period": int(improvements.value("volume_sma_period", cast=int)),
            "volume_multiplier": float(improvements.value("volume_multiplier", cast=float)),
        },
        partial_exits={
            "enabled": bool(improvements.value("partial_exits", cast=bool)),
            "levels": [
                {"fraction": 0.33, "multiplier": 1.0},
                {"fraction": 0.33, "multiplier": 2.0},
                {"fraction": 0.34, "multiplier": 3.0},
            ],
        },
        stagnation_exit_enabled=bool(improvements.value("stagnation", cast=bool)),
        stagnation_bars=5,
        cooldown_enabled=bool(improvements.value("cooldown", cast=bool)),
        cooldown_bars=2,
        live_mode=True,
        allow_crossover_entry=bool(entries.value("crossover", cast=bool)),
        crossover_min_slope=float(entries.value("crossover_min_slope", cast=float)),
        allow_pullback_entry=bool(entries.value("pullback", cast=bool)),
        pullback_max_distance_atr=float(entries.value("pullback_max_atr", cast=float)),
        allow_breakout_entry=bool(entries.value("breakout", cast=bool)),
        breakout_lookback_bars=int(entries.value("breakout_lookback", cast=int)),
        allow_pattern_free_entry=bool(entries.value("pattern_free", cast=bool)),
        pattern_free_strength_mult=float(
            entries.value("pattern_free_strength_mult", cast=float)
        ),
        pattern_free_allowed_timeframes=_as_list(
            entries.value("pattern_free_allowed_timeframes"), ["1min", "2min"]
        ),
        pattern_free_max_extension_atr=float(
            entries.value("pattern_free_max_extension_atr", cast=float)
        ),
        pattern_free_momentum_lead=bool(
            entries.value("pattern_free_momentum_lead", cast=bool)
        ),
        blocked_patterns=_as_list(entries.value("blocked_patterns"), []),
        sweep_perf_enabled=bool(performance.value("perf_enabled", cast=bool)),
        sweep_shared_cache_enabled=bool(
            performance.value("shared_cache_enabled", cast=bool)
        ),
        live_backtest_workers=int(performance.value("workers", cast=int)),
        parallel_preset_enabled=bool(
            performance.value("parallel_enabled", cast=bool)
        ),
        parallel_worker_max=int(performance.value("worker_max", cast=int)),
        parallel_reserved_cpu_cores=int(
            performance.value("reserved_cpu_cores", cast=int)
        ),
        parallel_reserved_ram_gb=float(
            performance.value("reserved_ram_gb", cast=float)
        ),
        parallel_snapshot_cache_enabled=bool(
            performance.value("snapshot_cache_enabled", cast=bool)
        ),
        sweep_export_mode=str(
            performance.value(
                "export_mode", cast=str, choices={"full", "summary", "none"}
            )
        ),
        sweep_log_profile=str(
            performance.value(
                "log_profile", cast=str, choices={"verbose", "routine"}
            )
        ),
    )
    cfg = replace(
        cfg,
        run_all_presets=run_all_presets,
        today_only=True,
        preset_key=preset_key,
        preset_label=_label,
    )
    cfg = apply_preset_feature_overrides(cfg, preset_key, live=True)
    _config_log.debug(
        "[config] TOML loaded | preset=%s run_all=%s symbol=%s warmup_days=%s",
        preset_key, run_all_presets, symbol, warmup_days,
    )
    return cfg


def _today_iso() -> str:
    from trading_engine.utils.timezone import ist_today

    return ist_today().isoformat()


def _days_ago_iso(days: int) -> str:
    from datetime import timedelta

    from trading_engine.utils.timezone import ist_today

    return (ist_today() - timedelta(days=max(0, int(days)))).isoformat()
