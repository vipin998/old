"""Risk/Reward presets and per-preset feature overrides.

Extracted verbatim from the original project's ``src/ui/input_handler.py``
(behaviour preserved exactly, including the live stop floor and the live
"envelope" applied to every non-trend preset). Presets are the backbone of the
"run ALL presets and pick best PnL" Quick-Live flow.
"""

from __future__ import annotations

import logging
import os
from dataclasses import replace

from trading_engine.models import TimeFrame
from trading_engine.utils.guards import (
    normalize_trailing_config,
    parse_trail_after,
    parse_trailing_pct,
)

_presets_log = logging.getLogger(__name__)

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

# Wide-stop trend presets: ATR trailing applies to every engine ("scalp"
# trades too), not just trend-engine trades.
_ATR_TRAIL_PRESETS = {"8", "13", "15", "18", "23", "28", "30"}

# Scalp / high-win-rate presets trade the FAST timeframes only. On 10-15min
# their tight stops and high-WR gates produce ~0 entries and the optimizer
# falls back to a starved timeframe (observed 2026-12-28 replay: presets
# 7/16 stuck on 15min with zero trades all day while the bridge executed
# almost nothing). Scoped to 1-5min in live mode (same mechanism preset 33
# already uses for its own timeframe list).
_SCALP_TF_SCOPE_KEYS = {"3", "7", "10", "14", "16", "19", "22", "27"}
_SCALP_TF_SCOPE = [TimeFrame.M1, TimeFrame.M2, TimeFrame.M3, TimeFrame.M5]

# Target-profile mapping: one target philosophy per preset. The interactive
# JSON load applies a single template to every preset; profiles fix that so
# tight scalps no longer inherit trend-runner target widening.
#   - scalp: fixed ATR target, no pattern/slope/ATR widening (fast exits)
#   - trend_runner: the max_target_template profit-max package (widening +
#     multi-TP levels)
#   - balanced: moderate widening (lower multipliers, capped)
# Note: presets 32/33/34 manage targets through their own trend-engine
# overrides (early return in apply_preset_feature_overrides) and never
# receive a profile - by design (33 has no fixed TP at all).
_TARGET_PROFILE_SCALP = {"3", "7", "10", "14", "16", "19", "22", "27"}
_TARGET_PROFILE_TREND = {"2", "8", "13", "15", "18", "20", "23", "28", "30", "32", "33", "34"}
_TARGET_PROFILE_CACHE = {}


def _env_float(name, default):
    """Parse a float env knob, falling back on junk values."""
    try:
        return float(os.getenv(name, "") or default)
    except ValueError:
        return float(default)


def _env_trail_after(name, default):
    """Strict config-boundary parse for trailing activation env knobs."""
    return parse_trail_after(os.getenv(name, ""), default=float(default))


def _env_trail_distance(name, default):
    """Strict config-boundary parse for trailing distance env knobs."""
    return parse_trailing_pct(
        os.getenv(name, ""), field=name, default=float(default)
    )


def _preset_target_profile(key):
    """Target profile name for a preset key."""
    key = str(key)
    if key in _TARGET_PROFILE_SCALP:
        return "scalp"
    if key in _TARGET_PROFILE_TREND:
        return "trend_runner"
    return "balanced"


def _load_target_profile(profile):
    """Load a target-profile JSON (cached; project-root relative).

    The trend_runner profile IS the canonical config/max_target_template.json
    (single source of truth); scalp/balanced live in config/target_profiles/.
    Returns {} when the file is missing so a broken profile degrades to the
    prompt-loaded template instead of crashing the sweep.
    """
    if profile in _TARGET_PROFILE_CACHE:
        return _TARGET_PROFILE_CACHE[profile]
    try:
        from pathlib import Path

        from trading_engine.utils.json_loader import load_json_file

        _root = Path(__file__).resolve().parents[3]
        if profile == "trend_runner":
            path = _root / "config" / "max_target_template.json"
        else:
            path = _root / "config" / "target_profiles" / f"{profile}.json"
        data = load_json_file(str(path)) if path.is_file() else {}
    except Exception:
        data = {}
    _TARGET_PROFILE_CACHE[profile] = data
    return data


def _apply_target_profile(cfg, preset_key):
    """Override the prompt-loaded target template with the preset's profile."""
    data = _load_target_profile(_preset_target_profile(preset_key))
    if not data:
        return cfg
    return replace(
        cfg,
        target_ranges_per_timeframe=dict(data.get("target_ranges_per_timeframe") or {}),
        conditional_targets=dict(data.get("conditional_targets") or {}),
        multiple_take_profit=dict(data.get("multiple_take_profit_levels") or {}),
        trailing_target=dict(data.get("trailing_target") or {}),
        dynamic_targets=dict(data.get("dynamic_targets") or {}),
        validation_rules=dict(data.get("validation_rules") or {}),
    )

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
    _presets_log.debug("[presets] override | preset=%s live=%s", key, live)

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
        return normalize_trailing_config(replace(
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
        ))

    # ---- Preset 33: Trend Runner (trend engine + ATR trail, no fixed TP) ----
    if key == "33":
        return normalize_trailing_config(replace(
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
        ))

    # ---- Preset 34: Ride The Trend (no fixed TP - ride every entry) ----
    if key == "34":
        return normalize_trailing_config(replace(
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
        ))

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
        # Volume confirmation and slope-acceleration are REMOVED from the
        # live path by default (user-requested 2026-12-29): on the IDX_I
        # feed volume is estimated/noisy and the acceleration gate adds
        # latency (it blocks the early bars of every reversal while the
        # slope decelerates).  LIVE_VOLUME_FILTER=1 re-enables the
        # prompt-loaded volume filter; LIVE_SLOPE_ACCEL_LOOKBACK=2+ re-enables
        # the acceleration gate with that lookback.
        _vol_gate = dict(getattr(cfg, "volume_filter", {}) or {})
        _vol_gate["enabled"] = str(
            os.getenv("LIVE_VOLUME_FILTER", "0") or "0"
        ).strip().lower() not in ("0", "false", "no", "off")
        # Scalp/high-WR presets: constrain the optimizer's candidate
        # timeframes to 1-5min so a starved 15min can never win best_tf.
        _tf_scope = getattr(cfg, "selected_timeframes", None)
        if key in _SCALP_TF_SCOPE_KEYS:
            _tf_scope = list(_SCALP_TF_SCOPE)
        # Best-TF ranking floor (answers default 5): env-overridable so thin
        # timeframes can rank on quiet days (relaxGate.md §1 fix 3).
        _min_rank = int(getattr(cfg, "min_trades_for_ranking", 5) or 5)
        _min_rank_raw = str(os.getenv("LIVE_MIN_TRADES_FOR_RANKING", "") or "").strip()
        if _min_rank_raw:
            try:
                _min_rank = max(0, int(float(_min_rank_raw)))
            except ValueError:
                pass
        cfg = replace(
            cfg,
            regime_detection_enabled=True,
            # Counter-regime entry router: on by default in live mode, but
            # env-overridable (LIVE_REGIME_ROUTER=0 disables it).
            regime_router_enabled=(
                str(os.getenv("LIVE_REGIME_ROUTER", "1") or "1")
                .strip().lower() not in ("0", "false", "no", "off")
            ),
            # Early reversal entries (late-entry fix): OFF by default;
            # LIVE_EARLY_ENTRIES=1 re-instates at most one entry per fresh
            # EMA-crossover event when candle evidence is strong and all hard
            # safety gates pass.  See docs/Download reversal.md.
            reversal_early_enabled=(
                str(os.getenv("LIVE_EARLY_ENTRIES", "0") or "0")
                .strip().lower() not in ("0", "false", "no", "off")
            ),
            # EMA-order alignment gate (trend chain): LIVE_EMA_ALIGNMENT=0
            # removes it - redundant with slope+HTF+regime direction checks
            # (relaxGate.md §5).
            require_ema_alignment=(
                str(os.getenv("LIVE_EMA_ALIGNMENT", "1") or "1")
                .strip().lower() not in ("0", "false", "no", "off")
            ),
            # Regime classification thresholds (trend strength / direction):
            # lower to flip regimes earlier, 0 to disable the condition.
            regime_adx_trend_min=_env_float(
                "LIVE_REGIME_ADX_TREND_MIN",
                str(getattr(cfg, "regime_adx_trend_min", 22.0) or 22.0)),
            regime_di_spread_min=_env_float(
                "LIVE_REGIME_DI_SPREAD_MIN",
                str(getattr(cfg, "regime_di_spread_min", 0.05) or 0.05)),
            regime_scalp_only_in_range=False,
            regime_require_valid_entry=False,
            trend_engine_enabled=False,
            chop_veto_enabled=True,
            # Sideways EMA-gap filter: relaxed (off) by default in live mode
            # (it killed the 10:14 cross bar on 2026-12-29 and only ~4
            # candidates/day); LIVE_SIDEWAYS_FILTER=1 re-enables it.
            avoid_sideways_market=(
                str(os.getenv("LIVE_SIDEWAYS_FILTER", "0") or "0")
                .strip().lower() not in ("0", "false", "no", "off")
            ),
            # Scalp/high-WR presets trade 1-5min only (see _SCALP_TF_SCOPE).
            selected_timeframes=_tf_scope,
            # TF-suitability floor: scalp/high-WR presets get 1.2 (their
            # post-floor TP/SL is 1.25-1.43, so the hard-coded 1.5 skipped
            # every sub-10min TF for them - observed 2026-12-28 replay:
            # presets 7/16 "skipped: low TF with tight TP" on all TFs).
            # Env-overridable for every preset: LIVE_TF_MIN_TP_SL.
            tf_suitability_min_tp_sl_ratio=_env_float(
                "LIVE_TF_MIN_TP_SL",
                "1.2" if key in _SCALP_TF_SCOPE_KEYS else "1.5"),
            min_trades_for_ranking=_min_rank,
            max_same_direction_losses=max(_lock_losses, 2),
            direction_lock_minutes=max(_lock_minutes, 60),
            cooldown_enabled=True,
            cooldown_bars=2,
            mtf_anchor_1m_primary="5min",
            mtf_anchor_1m_secondary="15min",
            breakout_use_fractal_levels=True,
            pullback_require_established_trend=True,
            # Live tuning knobs (env-overridable):
            #  - regime router: LIVE_REGIME_ROUTER=0 disables the
            #    counter-regime entry veto (no longs in a confirmed
            #    downtrend, no shorts in a confirmed uptrend).
            #  - volume confirmation: REMOVED by default; LIVE_VOLUME_FILTER=1
            #    re-enables the prompt-loaded volume filter.
            #  - sideways EMA-gap filter: relaxed (off) by default;
            #    LIVE_SIDEWAYS_FILTER=1 re-enables it.
            #  - rolling-chop entry veto (0 disables): suppress NEW entries
            #    when the rolling chop ratio exceeds this. The ratio is
            #    sum|dClose| / (rolling high-low range) over
            #    live_chop_veto_window bars; it is >= 1.0 in ANY trending
            #    market (triangle inequality: path >= net range) and
            #    measures roughly the number of direction swings per window.
            #    A threshold of 0.75 is below the mathematical minimum and
            #    vetoes EVERY bar. Observed NIFTY 1-min values: median ~3.7,
            #    p95 ~5.8, max ~7.5, so 5.0 vetoes only the ~15% most
            #    oscillating (whipsaw) bars.
            #  - session entry window [start, end) IST: entries only inside.
            #  - index volume relaxation: IDX_I volume is noisy/estimated;
            #    < 1 lowers the volume-confirmation threshold for INDEX runs
            #    (only relevant when LIVE_VOLUME_FILTER=1).
            volume_filter=_vol_gate,
            live_chop_veto_max_chop=float(os.getenv("LIVE_CHOP_VETO_MAX", "5.0") or "5.0"),
            session_entry_start=str(os.getenv("LIVE_SESSION_ENTRY_START", "09:30") or ""),
            session_entry_end=str(os.getenv("LIVE_SESSION_ENTRY_END", "15:15") or ""),
            volume_filter_index_relax=float(
                os.getenv("LIVE_VOLUME_FILTER_INDEX_RELAX", "0.5") or "0.5"),
            # Regime-based target scaling: exit-side regime filter. Bigger
            # targets when the trade aligns with the HTF trend, smaller in
            # range/chop. Env-overridable multipliers and on/off.
            regime_target_scaling={
                "enabled": str(os.getenv("LIVE_REGIME_TARGET_SCALING", "1") or "1")
                .strip().lower() not in ("0", "false", "no", "off"),
                "trend_multiplier": _env_float("LIVE_REGIME_TARGET_TREND_MULT", "1.3"),
                "sideways_multiplier": _env_float("LIVE_REGIME_TARGET_RANGE_MULT", "0.8"),
            },
            # Complete the exit-side design in live mode: partial exits lock
            # 2/3 of the position at 1x/2x/3x target while a trailing stop
            # protects the runner. Both are prompt-gated (default OFF) in the
            # interactive flow; live turns them on, env-reversible.
            partial_exits={
                "enabled": str(os.getenv("LIVE_PARTIAL_EXITS", "1") or "1")
                .strip().lower() not in ("0", "false", "no", "off"),
                "levels": [
                    {"fraction": 0.33, "multiplier": 1.0},
                    {"fraction": 0.33, "multiplier": 2.0},
                    {"fraction": 0.34, "multiplier": 3.0},
                ],
            },
            trailing_stop={
                "enabled": str(os.getenv("LIVE_TRAILING_STOP", "1") or "1")
                .strip().lower() not in ("0", "false", "no", "off"),
                "trail_after_profit_pct": _env_trail_after("LIVE_TRAIL_ACTIVATION_PCT", 0.5),
                "trail_distance_pct": _env_trail_distance("LIVE_TRAIL_DISTANCE_PCT", 0.3),
            },
            # Trend-confirmation in the buy/sell decision (env-gated): the
            # higher-timeframe trend and price-vs-EMA position must agree with
            # the trade direction - instead of generating counter-trend
            # signals that the backtester silently deletes afterwards.
            require_htf_alignment=str(os.getenv("LIVE_HTF_ALIGNMENT", "1") or "1")
            .strip().lower() not in ("0", "false", "no", "off"),
            require_price_above_emas=str(os.getenv("LIVE_PRICE_POSITION", "1") or "1")
            .strip().lower() not in ("0", "false", "no", "off"),
            require_price_below_emas=str(os.getenv("LIVE_PRICE_POSITION", "1") or "1")
            .strip().lower() not in ("0", "false", "no", "off"),
            # Daily-bias direction gate: suppress counter-bias entries when
            # today's bars clearly lean one way.
            daily_bias_gate={
                "enabled": str(os.getenv("LIVE_DAILY_BIAS_GATE", "1") or "1")
                .strip().lower() not in ("0", "false", "no", "off"),
                "min_proportion": _env_float("LIVE_DAILY_BIAS_MIN_PROP", "0.6"),
                "min_bars": 3,
            },
            # Slope measure for the trend chain: "angle" (legacy degrees) or
            # "atr" (EMA per-bar move / ATR - comparable across volatility).
            slope_mode=str(os.getenv("LIVE_SLOPE_MODE", "angle") or "angle"),
            min_slope_atr=_env_float("LIVE_SLOPE_MIN_ATR", "0.10"),
            # Five-state market-state gate (TRANSITION=WAIT, SIDEWAYS blocks
            # trend-following entries).
            market_state_gate={
                "enabled": str(os.getenv("LIVE_MARKET_STATE_GATE", "1") or "1")
                .strip().lower() not in ("0", "false", "no", "off"),
            },
        )

    # ---- Slope-acceleration lookback (live tuning knob, all presets) ----
    # REMOVED by default (0 disables the acceleration gate - it blocks the
    # early bars of every reversal while the fast slope decelerates, which is
    # exactly the late-entry latency).  Set LIVE_SLOPE_ACCEL_LOOKBACK=2+ to
    # re-enable with that lookback; larger N = smoother momentum gate.
    if live and key != "6":
        _accel_raw = str(os.getenv("LIVE_SLOPE_ACCEL_LOOKBACK", "0") or "0").strip()
        if _accel_raw:
            try:
                cfg = replace(
                    cfg, slope_acceleration_lookback=max(0, int(float(_accel_raw))))
            except ValueError:
                pass

    # ---- Per-preset target profile (live mode, env-gated) ----
    # The interactive JSON applies ONE target template to every preset;
    # profiles give each preset a matching exit philosophy (scalps keep
    # fixed targets, trend presets get the widening package). Disable with
    # LIVE_TARGET_PROFILES=0 to use the prompt-loaded template everywhere.
    if live and key != "6":
        _profiles_on = str(os.getenv("LIVE_TARGET_PROFILES", "1") or "1").strip().lower()
        if _profiles_on not in ("0", "false", "no", "off"):
            cfg = _apply_target_profile(cfg, key)
            _presets_log.debug("[presets] target profile=%s | preset=%s",
                               _preset_target_profile(key), key)
    return normalize_trailing_config(cfg)
