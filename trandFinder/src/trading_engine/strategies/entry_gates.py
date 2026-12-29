"""EntryGates: post-entry filters applied after every entry path.

Volume confirmation (with index relaxation), minimum bar range, the final
direction gate, the trend-engine join, the NaN-ATR gate, the daily-bias
direction gate, the session entry window and the rolling-chop entry veto.
Every gate snaps its survivor counts into the sweep's funnel.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from trading_engine.utils.guards import (
    get_nonnegative_float,
    resolve_config_value,
)

_log = logging.getLogger(__name__)


class EntryGates:
    """Post-entry gates: volume, range, direction, atr, bias, session, chop."""

    @staticmethod
    def apply(ctx):
        df = ctx.df
        config = ctx.config
        long_entry = ctx.long_entry
        short_entry = ctx.short_entry
        _log.debug("[entrygates] start | long=%d short=%d",
                   int(long_entry.sum()), int(short_entry.sum()))

        # Per-gate survivor counts for one compact kill-summary line.
        _stage_counts = []

        def _snap(stage):
            ctx.funnel.snap(stage, long_entry, short_entry)
            _stage_counts.append((stage, int(long_entry.sum())))

        # Volume confirmation: require entry bar volume > SMA × multiplier
        vol_filter = getattr(config, "volume_filter", {})
        if vol_filter and vol_filter.get("enabled", False) and "volume" in df.columns:
            vol_period = int(vol_filter.get("volume_sma_period", 20) or 20)
            vol_mult = float(vol_filter.get("volume_multiplier", 1.2) or 1.2)
            if vol_mult > 0:
                vol_sma = df["volume"].rolling(vol_period, min_periods=1).mean()

                # Weight the threshold by volume quality so estimated
                # (zero/NaN-filled) bars have a reduced effective threshold.
                _quality = pd.Series(1.0, index=df.index)
                if bool(getattr(config, "volume_quality_weight_enabled", True)) and "volume_quality" in df.columns:
                    _quality = df["volume_quality"].fillna(1.0)

                # Index-volume relaxation: IDX_I "volume" is noisy/estimated,
                # so a full-strength filter rejects ~80% of otherwise valid
                # entries. volume_filter_index_relax < 1 lowers the threshold.
                _vol_relax = 1.0
                if str(getattr(config, "instrument_type", "") or "").upper() == "INDEX":
                    _vol_relax = float(getattr(config, "volume_filter_index_relax", 1.0) or 1.0)

                vol_ok = df["volume"] >= vol_sma * vol_mult * _quality * _vol_relax

                # Below the min-volume floor, treat the filter as passed — don't
                # let unreliable (near-zero) volume data gate an entry decision.
                min_vol = float(getattr(config, "min_volume_for_filter", 100) or 100)
                if min_vol > 0:
                    vol_ok = vol_ok | (df["volume"] < min_vol)

                long_entry = long_entry & vol_ok
                short_entry = short_entry & vol_ok
                ctx.vol_ctx = {
                    "sma": vol_sma.to_numpy(),
                    "mult": vol_mult,
                    "min_vol": min_vol,
                    "relax": _vol_relax,
                }
        _snap("volume")

        # B4: Minimum bar range filter - skip entry when range is too small
        # Low-volatility bars have a higher chance of getting stopped out by noise.
        min_range_atr = float(getattr(config, "min_range_atr_mult", 0.0) or 0.0)
        ctx.min_range_atr = min_range_atr
        if min_range_atr > 0:
            _bar_range = df["high"] - df["low"]
            _min_range = df["atr"] * min_range_atr
            _range_ok = _bar_range >= _min_range
            long_entry = long_entry & _range_ok
            short_entry = short_entry & _range_ok
        _snap("range")

        # Final direction gate: no entry path (base, crossover, pullback,
        # breakout, pattern-free, trend engine) may bypass the configured side.
        long_entry = long_entry & bool(getattr(config, "allow_long", True))
        short_entry = short_entry & bool(getattr(config, "allow_short", True))

        # Trend-engine entries join the entry masks AFTER the direction gate.
        # They were already gated inside the regime section; this OR keeps the
        # single long_entry/short_entry pipeline for the rest of the method.
        long_entry = long_entry | ctx.trend_long
        short_entry = short_entry | ctx.trend_short
        _snap("joined")

        # NaN-ATR gate: a missing ATR makes the SL/TP computation fall back
        # to the 1% emergency stop, silently changing the risk profile.
        # Drop those bars at the source instead of patching them later.
        if "atr" in df.columns:
            _atr_valid = df["atr"].notna()
            long_entry = long_entry & _atr_valid
            short_entry = short_entry & _atr_valid
        _snap("atrnan")

        # === Daily-bias direction gate (optional) ===
        # Count today's bull vs bear bars on THIS timeframe; when one side
        # dominates beyond min_proportion, suppress counter-bias entries.
        _bias_gate = getattr(config, "daily_bias_gate", {}) or {}
        if (_bias_gate.get("enabled", False)
                and "datetime" in df.columns and not df.empty):
            _min_bias_prop = float(_bias_gate.get("min_proportion", 0.6) or 0.0)
            _min_bias_bars = int(_bias_gate.get("min_bars", 3) or 3)
            try:
                _days = pd.to_datetime(df["datetime"]).dt.date
                _today_rows = _days == _days.max()
                _t = df.loc[_today_rows]
                if len(_t) >= _min_bias_bars:
                    _bull = int((_t["close"] > _t["open"]).sum())
                    _bear = int((_t["close"] < _t["open"]).sum())
                    _bias_tot = _bull + _bear
                    _bias_prop = max(_bull, _bear) / _bias_tot if _bias_tot else 0.0
                    if _bias_tot >= _min_bias_bars and _bias_prop >= _min_bias_prop:
                        _bias_dir = 1 if _bull > _bear else -1
                        if _bias_dir == 1:
                            short_entry = short_entry & False
                        else:
                            long_entry = long_entry & False
                        if _log.isEnabledFor(logging.DEBUG):
                            _log.debug(
                                "[entrygates] daily-bias gate | bias=%s bull=%d bear=%d "
                                "prop=%.2f - counter-bias entries suppressed",
                                "BULL" if _bias_dir == 1 else "BEAR",
                                _bull, _bear, _bias_prop,
                            )
            except Exception as _bias_exc:
                _log.debug("[entrygates] daily-bias gate skipped (%s)", _bias_exc)
        _snap("biasgate")

        # === Five-state market-state gate (SignalController design) ===
        # TRANSITION      -> WAIT: conflicting evidence, suppress ALL entries.
        # SIDEWAYS        -> no trend-following entries (pattern-free/trend
        #                    engine); candle-pattern scalps stay allowed.
        # HIGH_VOLATILITY -> logged only; risk rules apply via
        #                    volatility_sl_adjust / size_multiplier.
        _state_gate = getattr(config, "market_state_gate", {}) or {}
        if (_state_gate.get("enabled", False) and "market_state" in df.columns):
            _state = df["market_state"].fillna("TRANSITION").astype(str)
            _transition_mask = _state == "TRANSITION"
            if _transition_mask.any():
                long_entry = long_entry & ~_transition_mask
                short_entry = short_entry & ~_transition_mask
            _side_mask = _state == "SIDEWAYS"
            # Safe default for frames with no SIDEWAYS bars (e.g. a timeframe
            # with zero candles): _trend_follow must exist even when the
            # assignment below is skipped, otherwise the debug summary line
            # raises UnboundLocalError and kills that timeframe's backtest.
            _trend_follow = pd.Series(False, index=df.index)
            if _side_mask.any():
                _trend_follow = (
                    ctx.entry_methods["slong"] | ctx.entry_methods["sshort"]
                    | ctx.trend_long | ctx.trend_short
                )
                long_entry = long_entry & ~(_side_mask & _trend_follow)
                short_entry = short_entry & ~(_side_mask & _trend_follow)
            if _log.isEnabledFor(logging.DEBUG):
                _log.debug("[entrygates] market-state | %s transition_blocked=%d "
                           "sideways_trend_blocked=%d",
                           _state.value_counts().to_dict(),
                           int(_transition_mask.sum()),
                           int((_side_mask & _trend_follow).sum()))
        _snap("marketstate")

        # Session entry window: entries only inside
        # [session_entry_start, session_entry_end) IST. Empty strings = no
        # window (legacy behavior for existing backtests).
        win_start = str(getattr(config, "session_entry_start", "") or "").strip()
        win_end = str(getattr(config, "session_entry_end", "") or "").strip()
        ctx.win_start = win_start
        ctx.win_end = win_end
        if (win_start or win_end) and "datetime" in df.columns:
            _times = pd.to_datetime(df["datetime"]).dt.time
            _gate = pd.Series(True, index=df.index)
            try:
                if win_start:
                    _gate &= _times >= pd.Timestamp(win_start).time()
                if win_end:
                    _gate &= _times < pd.Timestamp(win_end).time()
            except ValueError:
                pass  # malformed window config: treat as no window
            long_entry = long_entry & _gate
            short_entry = short_entry & _gate
        _snap("session")

        # Rolling-chop entry veto (live early-warning): when the rolling
        # chop ratio (sum|dClose| / rolling high-low range over the window)
        # exceeds live_chop_veto_max_chop, suppress NEW entries on those
        # bars. Open positions are unaffected (exits still run), so this is
        # exactly "stop opening new option legs when the market whipsaws".
        # Applies to every entry path (it sits after the direction gate and
        # the trend-engine join), works identically in live and replay, and
        # marks each vetoed bar in the "chop_veto" column for inspection.
        chop_max = resolve_config_value(
            config, "live_chop_veto_max_chop", 0.0, get_nonnegative_float,
            float(getattr(config, "live_chop_veto_max_chop", 0.0) or 0.0),
        )
        ctx.chop_max = chop_max
        if chop_max > 0 and "close" in df.columns:
            _chop_win = max(2, int(getattr(config, "live_chop_veto_window", 60) or 60))
            _roll_sum = df["close"].diff().abs().rolling(
                _chop_win, min_periods=_chop_win).sum()
            if "high" in df.columns and "low" in df.columns:
                _roll_rng = (
                    df["high"].rolling(_chop_win, min_periods=_chop_win).max()
                    - df["low"].rolling(_chop_win, min_periods=_chop_win).min()
                )
            else:
                _roll_rng = (
                    df["close"].rolling(_chop_win, min_periods=_chop_win).max()
                    - df["close"].rolling(_chop_win, min_periods=_chop_win).min()
                )
            _roll_chop = _roll_sum / _roll_rng.replace(0, np.nan)
            _chop_ok = ~(_roll_chop > chop_max)
            _chop_ok = _chop_ok.fillna(True)  # warm-up window: no veto
            long_entry = long_entry & _chop_ok
            short_entry = short_entry & _chop_ok
            df["chop_veto"] = ~_chop_ok
        _snap("chop")

        ctx.long_entry = long_entry
        ctx.short_entry = short_entry

        if _log.isEnabledFor(logging.DEBUG):
            _kills = []
            _prev_c = None
            for _st, _c in _stage_counts:
                if _prev_c is not None and _c < _prev_c:
                    _kills.append(f"{_st}={_prev_c - _c}")
                _prev_c = _c
            _log.debug(
                "[entrygates] done | long=%d short=%d (chop_max=%.2f window=%s->%s) | kills: %s",
                int(long_entry.sum()), int(short_entry.sum()),
                chop_max, win_start or "-", win_end or "-",
                " ".join(_kills) if _kills else "-",
            )
        else:
            _log.debug("[entrygates] done | long=%d short=%d (chop_max=%.2f "
                       "window=%s->%s)",
                       int(long_entry.sum()), int(short_entry.sum()),
                       chop_max, win_start or "-", win_end or "-")
        return ctx
