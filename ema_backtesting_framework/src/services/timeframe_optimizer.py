import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.models import TimeFrame
from .backtest_service import BacktestService, _timeframe_minutes, _tf_min_bars
from .column_registry import strip_component_prefixes
from .ist_timezone import IST
from .pandas_guard import validate_signals_dataframe, validate_no_nan, defensive_copy, isolate_ohlcv, mark_readonly, \
    reset_state_for_run, identify_forming_bars
from .performance_analyzer import PerformanceAnalyzer
from .session_manager import write_csv_with_metadata


def _canonical_ist_datetime(series):
    """Normalize a datetime column to a single tz-aware dtype.

    Frames come from different sources (live bar store vs Dhan REST
    intraday vs Dhan REST daily) and each can parse timestamps into a
    different numpy unit (us / s / ns). ``pd.merge_asof`` requires the
    merge key to have the SAME dtype, otherwise it raises
    ``incompatible merge keys [0] datetime64[us, UTC+05:30] and
    datetime64[s, UTC+05:30]``. Normalizing both sides to IST + ns
    makes the anchor merge source-agnostic.
    """
    s = pd.to_datetime(series)
    if s.dt.tz is None:
        s = s.dt.tz_localize(IST)
    else:
        s = s.dt.tz_convert(IST)
    if hasattr(s.dt, "as_unit"):  # pandas >= 2.0 (pre-2.0 is always ns)
        s = s.dt.as_unit("ns")
    return s


class TimeframeOptimizer:
    def __init__(self, repository, strategy_factory):
        self.repository = repository
        self.strategy_factory = strategy_factory
        self.analyzer = PerformanceAnalyzer()

    def _resample(self, df: pd.DataFrame, rule: str) -> pd.DataFrame:
        if df is None or df.empty:
            return df if df is not None else pd.DataFrame()
        if not pd.api.types.is_datetime64_any_dtype(df["datetime"]):
            df = df.copy()
            df["datetime"] = pd.to_datetime(df["datetime"])
        return (
            df.set_index("datetime")
              .resample(rule, closed="right", label="right")
              .agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum"})
              .dropna()
              .reset_index()
        )

    def optimize(self, config, export_dir: Optional[str]=None, export_signals: bool=True, export_trades: bool=True) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, pd.DataFrame]]:
        reset_state_for_run(config)

        mode = (config.evaluation_mode or "both").lower()
        timeframes = config.selected_timeframes or TimeFrame.optimizer_set()

        if export_dir:
            os.makedirs(export_dir, exist_ok=True)

        tf_names = {t.value for t in timeframes}
        need_1m = any(t in tf_names for t in ["1min","2min","3min","5min","10min","15min","30min"])
        # MTF anchor tiers (15m/1h/daily trends) feed htf/htf2 alignment for the
        # selected timeframes; fetch them even when 1h/4h/1d are not selected,
        # otherwise require_htf2_alignment silently no-ops (htf2 column absent).
        need_1h = any(t in tf_names for t in ["1h","4h"]) or need_1m
        need_1d = "1d" in tf_names or need_1m

        def _fetch_1m():
            try:
                return self.repository.fetch_intraday(config.start_date, config.end_date, 1, config=config)
            except Exception as e:
                print(f"  WARN: Failed to fetch 1m data: {e}")
                return None

        def _fetch_1h():
            try:
                return self.repository.fetch_intraday(config.start_date, config.end_date, 60, config=config)
            except Exception as e:
                print(f"  WARN: Failed to fetch 1h data: {e}")
                return None

        def _fetch_1d():
            try:
                return self.repository.fetch_daily(config.start_date, config.end_date, config=config)
            except Exception as e:
                print(f"  WARN: Failed to fetch 1d data: {e}")
                return None

        futures = {}
        with ThreadPoolExecutor(max_workers=3) as ex:
            if need_1m:
                futures["1m"] = ex.submit(_fetch_1m)
            if need_1h:
                futures["1h"] = ex.submit(_fetch_1h)
            if need_1d:
                futures["1d"] = ex.submit(_fetch_1d)

            from .worker_guard import safe_future_result_verbose, WorkerStatus

            def _fetch_with_guard(future, name):
                if future is None:
                    return None
                result, status, err_msg = safe_future_result_verbose(
                    future, timeout=None, label=f"data-fetch-{name}"
                )
                if status == WorkerStatus.WORKER_ERROR:
                    print(f"  WARN: Data fetch worker {name} crashed: {err_msg}")
                elif status == WorkerStatus.TIMED_OUT:
                    print(f"  WARN: Data fetch worker {name} timed out")
                return result

            base_1m = _fetch_with_guard(futures.get("1m"), "1m")
            base_1h = _fetch_with_guard(futures.get("1h"), "1h")
            base_1d = _fetch_with_guard(futures.get("1d"), "1d")

        if base_1m is None:
            need_1m = False
        if base_1h is None:
            need_1h = False
        if base_1d is None:
            need_1d = False

        frames: Dict[str, pd.DataFrame] = {}
        if base_1m is not None:
            frames.update({
                "1min": isolate_ohlcv(base_1m, config),
                "2min": self._resample(base_1m, "2min"),
                "3min": self._resample(base_1m, "3min"),
                "5min": self._resample(base_1m, "5min"),
                "10min": self._resample(base_1m, "10min"),
                "15min": self._resample(base_1m, "15min"),
                "30min": self._resample(base_1m, "30min"),
            })
        if base_1h is not None:
            frames.update({
                "1h": isolate_ohlcv(base_1h, config),
                "4h": self._resample(base_1h, "4h"),
            })
        if base_1d is not None:
            frames["1d"] = isolate_ohlcv(base_1d, config)

        replay_now = getattr(config, "replay_now", None)
        if replay_now is not None:
            cutoff = pd.Timestamp(replay_now)
            if cutoff.tzinfo is None:
                cutoff = cutoff.tz_localize(IST)
            else:
                cutoff = cutoff.tz_convert(IST)
            for _name, _frame in list(frames.items()):
                if _frame is None or _frame.empty:
                    continue
                _dt = pd.to_datetime(_frame["datetime"])
                if getattr(_dt.dt, "tz", None) is None:
                    _dt = _dt.dt.tz_localize(IST)
                else:
                    _dt = _dt.dt.tz_convert(IST)
                frames[_name] = _frame[_dt <= cutoff].reset_index(drop=True)

        for _tf in frames:
            mark_readonly(frames[_tf], config)

        # ---- Pre-flight TF suitability: skip timeframes the range can't support ----
        # Total market minutes available per source base. A timeframe is only
        # run when its source has enough minutes to produce >= tf_min_bars bars.
        _minutes_1m = len(base_1m) if base_1m is not None else 0
        _minutes_1h = (len(base_1h) * 60) if base_1h is not None else 0
        _minutes_1d = (len(base_1d) * 1440) if base_1d is not None else 0

        _INTRADAY_TFS = {"1min", "2min", "3min", "5min", "10min", "15min", "30min"}
        _TF_ORDER = ["1min", "2min", "3min", "5min", "10min",
                     "15min", "30min", "1h", "4h", "1d"]

        def _source_minutes(tf_name):
            if tf_name in _INTRADAY_TFS:
                return _minutes_1m
            if tf_name in ("1h", "4h"):
                return _minutes_1h
            if tf_name == "1d":
                return _minutes_1d
            return 0

        # Some strategies hard-require a minimum bar count to generate
        # signals (e.g. EMAStrategy's NAN-GUARD: max(fast, slow, atr) x
        # warmup multiplier). When the strategy exposes that requirement,
        # align the TF-suitability preflight with it so TFs the date range
        # can only half-warm are skipped cleanly instead of crashing inside
        # the strategy after the preflight let them through.
        _min_bars_fn = None
        try:
            _min_bars_fn = getattr(
                self.strategy_factory.create(getattr(config, "strategy_type", None)),
                "min_bars_required", None,
            )
        except Exception:
            _min_bars_fn = None

        def _strategy_min_bars(tf_obj) -> int:
            if _min_bars_fn is None:
                return 0
            try:
                return max(0, int(_min_bars_fn(replace(config, timeframe=tf_obj))))
            except Exception:
                return 0

        def _effective_min_bars(tf_obj, tf_minutes) -> int:
            return max(_tf_min_bars(config, tf_minutes), _strategy_min_bars(tf_obj))

        def _fallback_tf(tf_name):
            if tf_name not in _TF_ORDER:
                return None
            for lower in reversed(_TF_ORDER[:_TF_ORDER.index(tf_name)]):
                frame = frames.get(lower)
                if frame is None or frame.empty:
                    continue
                lower_min = _timeframe_minutes(replace(config, timeframe=TimeFrame(lower)))
                lower_min_bars = _effective_min_bars(TimeFrame(lower), lower_min)
                if _source_minutes(lower) < lower_min * lower_min_bars:
                    continue
                return lower
            return None

        def _skipped_row(tf_name, reason):
            return {
                "timeframe": tf_name,
                "candles": 0, "buy_signals": 0, "sell_signals": 0,
                "total_signals": 0, "total_trades": 0,
                "winning_trades": 0, "losing_trades": 0,
                "win_rate_pct": 0.0, "total_pnl": 0.0,
                "profit_factor": 0.0,
                "error": f"skipped: {reason}",
            }

        # Pre-compute anchor trends for tiered MTF signal filter
        #   1m/2m/3m/5m/10m  → align with 15m
        #   15m/30m           → align with 1h
        #   1h                → align with current day trend
        #   4h/1d             → align with last 5 days trend
        def _compute_trend(source_df, label, fast=12, slow=26, ms=25):
            if source_df is None:
                return None
            df = source_df.copy().sort_values("datetime")
            df["ema_fast"] = df["close"].ewm(span=fast, adjust=False).mean()
            df["ema_slow"] = df["close"].ewm(span=slow, adjust=False).mean()
            slope_mode = str(getattr(config, "mtf_slope_mode", "degrees") or "degrees")
            if slope_mode == "atr":
                # Scale-independent slope: ema.diff() / ATR instead of raw
                # arctan degrees (a 1-point move at a 25,000 index level is
                # ~45 degrees, so degrees are meaningless across levels).
                _tr1 = (df["high"] - df["low"]).abs()
                _tr2 = (df["high"] - df["close"].shift(1)).abs()
                _tr3 = (df["low"] - df["close"].shift(1)).abs()
                _tr = pd.concat([_tr1, _tr2, _tr3], axis=1).max(axis=1)
                _atr_anchor = _tr.ewm(alpha=1 / 14, adjust=False).mean().replace(0.0, np.nan)
                df["_slope"] = df["ema_fast"].diff() / _atr_anchor
                _slope_min = float(getattr(config, "mtf_slope_atr_min", 0.10) or 0.10)
                df["_trend"] = 0
                df.loc[df["_slope"] >= _slope_min, "_trend"] = 1
                df.loc[df["_slope"] <= -_slope_min, "_trend"] = -1
            else:
                df["_slope"] = np.degrees(np.arctan(df["ema_fast"].diff()))
                df["_trend"] = 0
                df.loc[df["_slope"] >= ms, "_trend"] = 1
                df.loc[df["_slope"] <= -ms, "_trend"] = -1
            n_up = int((df["_trend"] == 1).sum())
            n_down = int((df["_trend"] == -1).sum())
            n_total = n_up + n_down + int((df["_trend"] == 0).sum())
            proportion = max(n_up, n_down) / n_total if n_total > 0 else 0.0
            print(f"    [MTF] {label} trend: up={n_up} down={n_down} neutral={int((df['_trend']==0).sum())} bars "
                  f"(strength={proportion:.0%})")
            result = df[["datetime", "_trend", "_slope"]].rename(
                columns={"_trend": "htf_trend", "_slope": "htf_slope"})
            strength_mode = str(getattr(config, "mtf_strength_mode", "global") or "global")
            if strength_mode == "rolling":
                # Rolling strength: proportion of the dominant direction over a
                # recent window (default 12 bars) instead of the whole range.
                _lb = max(1, int(getattr(config, "mtf_strength_lookback_bars", 12) or 12))
                _up_roll = (result["htf_trend"] == 1).rolling(_lb, min_periods=1).mean()
                _dn_roll = (result["htf_trend"] == -1).rolling(_lb, min_periods=1).mean()
                result["htf_strength"] = pd.concat([_up_roll, _dn_roll], axis=1).max(axis=1)
            else:
                result["htf_strength"] = proportion
            return result

        # Daily / multi-day trend from 1d bars (last 5 days)
        htf_daily = _compute_trend(frames.get("1d"), "1d (5-day)")

        # Intraday 5m / 15m / 1h trends (5m exists so preset 32's 5m primary
        # anchor for 1m-class entries can flip earlier than the legacy 15m).
        htf_5m = _compute_trend(frames.get("5min"), "5m")
        htf_15m = _compute_trend(frames.get("15min"), "15m")
        htf_1h  = _compute_trend(frames.get("1h"), "1h")

        # Build a "current day bias" from intraday 1h bars.
        #   Count today's 1h bars: if more are bullish than bearish → +1, else → -1.
        #   This lets the 1h filter follow the real-time intraday direction.
        htf_today = None
        if "1h" in frames:
            h1 = frames["1h"].copy()
            replay_now = getattr(config, "replay_now", None)
            if replay_now is not None:
                today_str = pd.Timestamp(replay_now).date().isoformat()
            else:
                from datetime import datetime
                today_str = datetime.now().date().isoformat()
            h1_today = h1[h1["datetime"].astype(str).str.startswith(today_str)]
            # Exclude the last bar (may be incomplete in live / today-only mode)
            if len(h1_today) > 1:
                h1_today = h1_today.iloc[:-1]
            if not h1_today.empty:
                bull = int((h1_today["close"] > h1_today["open"]).sum())
                bear = int((h1_today["close"] < h1_today["open"]).sum())
                bias = 1 if bull > bear else (-1 if bear > bull else 0)
                # Assign the bias to every bar of the day by using the earliest
                # 1h bar's datetime as the anchor for merge_asof
                first_dt = h1_today["datetime"].iloc[0]
                total = bull + bear
                proportion = max(bull, bear) / total if total > 0 else 0.0
                htf_today = pd.DataFrame({
                    "datetime": [pd.Timestamp(first_dt)],
                    "htf_trend": [bias],
                    "htf_slope": [0.0],
                    "htf_strength": [proportion],
                })
                label = f"today bias: bull={bull} bear={bear}"
                trend_label = "BULL" if bias == 1 else ("BEAR" if bias == -1 else "NEUTRAL")
                print(f"    [MTF] today bias: {trend_label}  (bull={bull} bear={bear})")
            else:
                # No 1h bars for today yet — no filter
                print(f"    [MTF] today bias: no 1h bars yet -- no filter")

        htf_secondary = {
            "1min": htf_1h, "2min": htf_1h, "3min": htf_1h,
            "5min": htf_1h, "10min": htf_1h,
            "15min": htf_daily, "30min": htf_daily,
        }
        htf_by_target = {
            "1min": htf_15m, "2min": htf_15m, "3min": htf_15m,
            "5min": htf_15m, "10min": htf_15m,
            "15min": htf_1h, "30min": htf_1h,
            "1h": htf_today,
            "4h": htf_daily, "1d": htf_daily,
        }

        # Configurable MTF anchors for 1m-class entries. Preset 32 uses
        # 5min primary / 15min secondary so the veto can flip much earlier
        # than the legacy 15m/1h pair. Defaults preserve legacy behaviour.
        _anchor_map = {
            "5min": htf_5m, "15min": htf_15m, "1h": htf_1h, "1d": htf_daily,
        }
        _prim_1m = _anchor_map.get(
            str(getattr(config, "mtf_anchor_1m_primary", "15min") or "15min")
        )
        if _prim_1m is None:
            _prim_1m = htf_15m
        _sec_1m = _anchor_map.get(
            str(getattr(config, "mtf_anchor_1m_secondary", "1h") or "1h")
        )
        if _sec_1m is None:
            _sec_1m = htf_1h
        for _tf_k in ("1min", "2min", "3min", "5min", "10min"):
            htf_by_target[_tf_k] = _prim_1m
            htf_secondary[_tf_k] = _sec_1m

        # Per-timeframe preset suitability: sub-10min TFs need wide TP/SL ratio
        #   to overcome noise. High-WR / tight-TP presets get skipped on these TFs.
        LOW_TF = {"1min", "2min", "3min", "5min", "10min"}
        MID_TF = {"15min", "30min"}

        def _preset_ok_for_tf(tf_name):
            if tf_name in LOW_TF:
                if getattr(config, "use_atr", False):
                    sl = max(float(getattr(config, "atr_sl_mult", 1.0)), 0.1)
                    tp = float(getattr(config, "atr_tp_mult", 1.0))
                    return (tp / sl) >= 1.5
                else:
                    return float(getattr(config, "risk_reward_ratio", 1.0)) >= 1.5
            return True

        rows: List[Dict] = []
        trades_by_tf: Dict[str, pd.DataFrame] = {}
        all_trades_frames: List[pd.DataFrame] = []

        for tf in timeframes:
            tf_name = tf.value
            try:
                if not _preset_ok_for_tf(tf_name):
                    rows.append(_skipped_row(tf_name, "low TF with tight TP"))
                    continue

                # Pre-flight TF suitability: skip (or fall back) when the date
                # range cannot produce a meaningful number of bars at this
                # resolution (e.g. a 60-min range resampled to 4h is empty).
                frame = frames.get(tf_name)
                _tf_min = _timeframe_minutes(replace(config, timeframe=tf))
                _min_bars = _effective_min_bars(tf, _tf_min)
                _src_min = _source_minutes(tf_name)
                _insufficient = (
                    (frame is None or frame.empty)
                    or (bool(getattr(config, "tf_skip_on_insufficient_data", True))
                        and _src_min < _tf_min * _min_bars)
                )

                if _insufficient:
                    fallback = None
                    if bool(getattr(config, "tf_fallback_enabled", False)):
                        fallback = _fallback_tf(tf_name)
                    if fallback is not None:
                        print(f"  [TF-FALLBACK] {tf_name} not available for this range, "
                              f"using {fallback} instead.")
                        data = defensive_copy(frames[fallback], config)
                        cfg = replace(config, timeframe=TimeFrame(fallback))
                    else:
                        print(f"  [TF-SKIP] Skipping {tf_name} TF: date range has {_src_min} minutes, "
                              f"requires at least {_tf_min * _min_bars} minutes "
                              f"({_min_bars} bars x {_tf_min} min).")
                        rows.append(_skipped_row(
                            tf_name,
                            f"insufficient data: {_src_min} minutes < "
                            f"{_tf_min * _min_bars} required",
                        ))
                        continue
                else:
                    data = defensive_copy(frame, config)
                    cfg = replace(config, timeframe=tf)

                strategy = self.strategy_factory.create(cfg.strategy_type)

                # Merge the primary anchor-trend into this timeframe's data
                anchor = htf_by_target.get(tf_name)
                if anchor is not None:
                    data = data.sort_values("datetime").reset_index(drop=True)
                    merge_dir = str(getattr(cfg, "mtf_merge_asof_direction", "backward") or "backward")
                    # Normalize both merge keys to the same datetime dtype:
                    # target frames and anchors can originate from different
                    # sources (live store vs REST intraday vs REST daily) with
                    # different units, and merge_asof rejects mixed dtypes.
                    data["datetime"] = _canonical_ist_datetime(data["datetime"])
                    anchor = anchor.copy()
                    anchor["datetime"] = _canonical_ist_datetime(anchor["datetime"])
                    data = pd.merge_asof(data, anchor, on="datetime",
                                         direction=merge_dir)
                    data["htf_trend"] = data["htf_trend"].fillna(0).astype(int)
                    data["htf_slope"] = data["htf_slope"].fillna(0.0)

                    # Merge secondary anchor (one more level up) for cascade
                    sec = htf_secondary.get(tf_name)
                    if sec is not None:
                        sec_df = sec.rename(columns={
                            "htf_trend": "htf2_trend",
                            "htf_slope": "htf2_slope",
                            "htf_strength": "htf2_strength",
                        })
                        sec_df["datetime"] = _canonical_ist_datetime(sec_df["datetime"])
                        data = pd.merge_asof(
                            data, sec_df, on="datetime", direction=merge_dir
                        )
                        data["htf2_trend"] = data["htf2_trend"].fillna(0).astype(int)
                        data["htf2_slope"] = data["htf2_slope"].fillna(0.0)
                        data["htf2_strength"] = data["htf2_strength"].fillna(0.0)

                    # HTF lag: shift HTF data forward so backtest only uses
                    # completed HTF bars (mimics live mode delay). Prevents
                    # the backtest from "seeing" a just-closed HTF bar whose
                    # close coincides with the current LTF bar timestamp.
                    if bool(getattr(cfg, "htf_backtest_live_parity", True)):
                        lag = int(getattr(cfg, "htf_lag_bars", 1))
                        if lag > 0:
                            htf_cols = [c for c in data.columns
                                        if c.startswith("htf") or c.startswith("htf2")]
                            for col in htf_cols:
                                data[col] = data[col].shift(lag)
                            data["htf_trend"] = data["htf_trend"].fillna(0).astype(int)
                            if "htf_slope" in data.columns:
                                data["htf_slope"] = data["htf_slope"].fillna(0.0)
                            if "htf_strength" in data.columns:
                                data["htf_strength"] = data["htf_strength"].fillna(0.0)
                            if "htf2_trend" in data.columns:
                                data["htf2_trend"] = data["htf2_trend"].fillna(0).astype(int)
                            if "htf2_slope" in data.columns:
                                data["htf2_slope"] = data["htf2_slope"].fillna(0.0)
                            if "htf2_strength" in data.columns:
                                data["htf2_strength"] = data["htf2_strength"].fillna(0.0)

                # Detect forming bars in live mode (exclude incomplete current bar)
                live_mode = bool(getattr(cfg, "live_mode", False))
                if live_mode:
                    tf_minutes = {"1min": 1, "2min": 2, "3min": 3, "5min": 5,
                                  "10min": 10, "15min": 15, "30min": 30,
                                  "1h": 60, "4h": 240, "1d": 1440}
                    interval = tf_minutes.get(tf_name, 1)
                    data = identify_forming_bars(data, interval, config=cfg)

                signals_df = strategy.generate_signals(data, cfg)
                buy_signals = int((signals_df["signal"] == 1).sum())
                sell_signals = int((signals_df["signal"] == -1).sum())
                total_signals = int((signals_df["signal"] != 0).sum())

                if export_dir and export_signals:
                    _export_signals = signals_df
                    if bool(getattr(cfg, "column_export_strip_prefix", True)):
                        _export_signals = strip_component_prefixes(_export_signals)
                    write_csv_with_metadata(
                        os.path.join(export_dir, f"signals_{tf_name}.csv"),
                        _export_signals, add_metadata=True,
                    )

                base = {
                    "timeframe": tf_name,
                    "candles": int(len(data)),
                    "buy_signals": buy_signals,
                    "sell_signals": sell_signals,
                    "total_signals": total_signals,
                    "error": "",
                }

                if mode == "signals":
                    base.update({"total_trades": 0, "winning_trades": 0, "losing_trades": 0, "win_rate_pct": 0.0, "total_pnl": 0.0, "profit_factor": 0.0})
                    rows.append(base)
                    continue

                if getattr(cfg, "pre_backtest_data_validation", True):
                    validate_signals_dataframe(signals_df)

                validate_no_nan(signals_df, context=f"optimize-{tf_name}", config=cfg)

                trades, _ = BacktestService(strategy).run(
                    data, cfg, signals=signals_df, signals_validated=True
                )
                metrics = self.analyzer.analyze(trades, cfg.initial_capital)
                metrics.update(base)
                rows.append(metrics)

                trades_df = self.analyzer.trades_to_dataframe(trades)
                trades_df.insert(0, "timeframe", tf_name)
                trades_df = trades_df.drop_duplicates()
                trades_by_tf[tf_name] = trades_df
                all_trades_frames.append(trades_df)

                if export_dir and export_trades:
                    _export_trades = trades_df
                    if bool(getattr(cfg, "column_export_strip_prefix", True)):
                        _export_trades = strip_component_prefixes(_export_trades)
                    write_csv_with_metadata(
                        os.path.join(export_dir, f"trades_{tf_name}.csv"),
                        _export_trades, add_metadata=True,
                    )

            except Exception as exc:
                rows.append({
                    "timeframe": tf_name,
                    "candles": 0,
                    "buy_signals": 0,
                    "sell_signals": 0,
                    "total_signals": 0,
                    "total_trades": 0,
                    "winning_trades": 0,
                    "losing_trades": 0,
                    "win_rate_pct": 0.0,
                    "total_pnl": 0.0,
                    "profit_factor": 0.0,
                    "error": str(exc),
                })

        summary_df = pd.DataFrame(rows)
        if not summary_df.empty:
            min_trades = getattr(config, "min_trades_for_ranking", 5)
            if mode == "signals":
                summary_df["rankable"] = summary_df["total_signals"].fillna(0) >= min_trades
                summary_df = summary_df.sort_values(["rankable", "total_signals"], ascending=[False, False]).reset_index(drop=True)
            else:
                summary_df["rankable"] = summary_df["total_trades"].fillna(0) >= min_trades
                summary_df["_neg_pnl"] = summary_df["total_pnl"].apply(lambda x: x < 0 if pd.notna(x) else True)
                summary_df = summary_df.sort_values(["rankable", "_neg_pnl", "win_rate_pct", "total_pnl"], ascending=[False, True, False, False]).reset_index(drop=True)
                summary_df = summary_df.drop(columns=["_neg_pnl"])

        if mode == "signals" or not all_trades_frames:
            top10 = pd.DataFrame()
        else:
            all_trades = pd.concat(all_trades_frames, ignore_index=True)
            exit_str = all_trades["exit_time"].astype(str).fillna("")
            closed_mask = all_trades["exit_time"].notna() & (exit_str != "") & (exit_str.str.lower() != "nan")
            closed = all_trades[closed_mask].copy()
            if not closed.empty:
                closed["pnl"] = pd.to_numeric(closed["pnl"], errors="coerce").fillna(0.0)
                top10 = closed.sort_values("pnl", ascending=False).head(10).reset_index(drop=True)
            else:
                top10 = closed

        return summary_df, top10, trades_by_tf

    def best(self, summary_df: pd.DataFrame, config):
        if summary_df is None or summary_df.empty:
            return None

        # Exclude timeframes that were skipped by _preset_ok_for_tf (tight-TP filter)
        usable = summary_df[~summary_df["error"].astype(str).str.contains("skipped", na=False)]
        if usable.empty:
            usable = summary_df

        # If high-winrate mode is enabled, try to pick a timeframe meeting target win rate first.
        if getattr(config, "high_winrate_mode", False):
            target = float(getattr(config, "target_win_rate_pct", 80.0) or 80.0)
            if "win_rate_pct" in usable.columns:
                eligible = usable[usable["win_rate_pct"] >= target]
                if not eligible.empty:
                    return eligible.sort_values(["win_rate_pct", "total_trades"], ascending=[False, False]).iloc[0].to_dict()

        rankable = usable[usable.get("rankable", False) == True]
        if rankable.empty:
            rankable = usable
        if rankable.empty:
            return None
        return rankable.iloc[0].to_dict()
