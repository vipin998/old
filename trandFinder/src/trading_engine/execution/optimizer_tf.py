"""OptimizerTfMixin - the per-timeframe backtest loop of the optimizer.

Extracted verbatim from optimizer.py ``optimize``. The helper closures
move along with the loop; outer-scope values arrive as parameters.
"""
from __future__ import annotations

import logging
import os
import traceback as _traceback
from dataclasses import replace
from typing import Dict, List

import pandas as pd

from trading_engine.models import TaskStatus, TimeFrame
from .backtester import BacktestService
from .backtest_helpers import _tf_min_bars, _timeframe_minutes
from ..strategies.warmup_planner import check_warmup
from ..utils.columns import strip_component_prefixes
from ..utils.guards import defensive_copy, identify_forming_bars, validate_no_nan, validate_signals_dataframe
from ..utils.timezone import IST
from ..storage.session import (
    ExportWriteError,
    get_session_id,
    publish_export_manifest,
    write_csv_with_metadata,
)

_log = logging.getLogger(__name__)


def _new_traceback_id() -> str:
    return os.urandom(4).hex()


def _classify_tf_exception(exc) -> tuple:
    """Return (TaskStatus, error_code) for a timeframe failure."""
    text = str(exc)
    if "[NAN-GUARD] Insufficient data" in text or "insufficient data for warmup" in text:
        return TaskStatus.INSUFFICIENT_DATA, "INSUFFICIENT_DATA"
    if isinstance(exc, ExportWriteError):
        return TaskStatus.EXPORT_FAILED, "EXPORT_FAILED"
    if isinstance(exc, ValueError) and any(
        token in text.lower()
        for token in ("invalid trail", "trailing", "config validation", "config invalid")
    ):
        return TaskStatus.CONFIG_INVALID, "CONFIG_INVALID"
    return TaskStatus.COMPUTE_FAILED, "COMPUTE_FAILED"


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


def _replay_session_now(frames, config):
    """Replay-mode session clock derived from the frozen 1m base frame.

    ``identify_forming_bars`` compares bars against the wall clock; on a
    HISTORICAL replay the replayed session's date never matches the wall
    clock, so forming buckets were never flagged (e.g. the 4h bucket
    forming at 09:16 produced entries). Returns the last closed 1m bar
    + 1 minute when the run is HISTORICAL and a non-empty 1min base frame
    exists; otherwise None (callers keep the wall clock).
    """
    if str(getattr(config, "data_mode", "") or "").upper() != "HISTORICAL":
        return None
    base = (frames or {}).get("1min")
    if base is None or getattr(base, "empty", True):
        return None
    if "datetime" not in base.columns:
        return None
    try:
        last = pd.to_datetime(base["datetime"]).max()
    except Exception:
        return None
    if pd.isna(last):
        return None
    if getattr(last, "tzinfo", None) is None:
        last = last.tz_localize(IST)
    else:
        last = last.tz_convert(IST)
    return last + pd.Timedelta(minutes=1)


class OptimizerTfMixin:
    def _run_optimizer_tfs(self, timeframes, frames, config, mode, export_dir,
                           export_signals, export_trades, htf_by_target,
                           htf_secondary, minutes_1m, minutes_1h, minutes_1d,
                           *, snapshot=None, feature_cache=None, perf=None,
                           export_mode=None):
        _INTRADAY_TFS = {"1min", "2min", "3min", "5min", "10min", "15min", "30min"}
        _TF_ORDER = ["1min", "2min", "3min", "5min", "10min",
                     "15min", "30min", "1h", "4h", "1d"]

        if snapshot is not None:
            # Shared per-scan snapshot: every frame/merge/anchor comes from
            # the frozen revision (one resample + one merge per scan).
            minutes_1m = snapshot.minutes_1m
            minutes_1h = snapshot.minutes_1h
            minutes_1d = snapshot.minutes_1d

        def _source_minutes(tf_name):
            if tf_name in _INTRADAY_TFS:
                return minutes_1m
            if tf_name in ("1h", "4h"):
                return minutes_1h
            if tf_name == "1d":
                return minutes_1d
            return 0

        _min_bars_fn = None
        try:
            _min_bars_fn = getattr(
                self.strategy_factory.create(getattr(config, "strategy_type", None)),
                "min_bars_required", None,
            )
        except Exception as exc:
            _log.debug("[tf] strategy min_bars_required unavailable: %s", exc)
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
                if snapshot is not None:
                    frame = snapshot.frames.get(lower)
                else:
                    frame = frames.get(lower)
                if frame is None or frame.empty:
                    continue
                lower_min = _timeframe_minutes(replace(config, timeframe=TimeFrame(lower)))
                lower_min_bars = _effective_min_bars(TimeFrame(lower), lower_min)
                if _source_minutes(lower) < lower_min * lower_min_bars:
                    continue
                return lower
            return None

        def _task_meta(*, status=TaskStatus.OK,
                       valid_bars=0, required_bars=0,
                       closed_trades=None, error_code="",
                       traceback_id=""):
            return {
                "preset_id": str(
                    getattr(config, "preset_key", "")
                    or getattr(config, "preset_id", "")
                    or ""
                ),
                "status": status.value if isinstance(status, TaskStatus) else str(status),
                "valid_bar_count": int(valid_bars or 0),
                "required_bar_count": int(required_bars or 0),
                "closed_trade_count": closed_trades,
                "error_code": str(error_code or ""),
                "traceback_id": str(traceback_id or ""),
            }

        def _skipped_row(tf_name, reason, *, status=TaskStatus.INSUFFICIENT_DATA,
                         valid_bars=0, required_bars=0, error_code=""):
            row = {
                "timeframe": tf_name,
                "candles": 0, "buy_signals": 0, "sell_signals": 0,
                "total_signals": 0, "total_trades": 0,
                "winning_trades": 0, "losing_trades": 0,
                "win_rate_pct": 0.0, "total_pnl": 0.0,
                "profit_factor": 0.0,
                "error": f"skipped: {reason}",
            }
            row.update(_task_meta(
                status=status, valid_bars=valid_bars,
                required_bars=required_bars, closed_trades=None,
                error_code=error_code or (
                    status.value if isinstance(status, TaskStatus) else str(status)
                ),
            ))
            return row

        warmup_skip_counts = {}
        warmup_skip_tasks = 0

        def _record_warmup_skip(tf_name, available, required):
            nonlocal warmup_skip_tasks
            warmup_skip_tasks += 1
            key = (str(tf_name), int(available), int(required))
            warmup_skip_counts[key] = warmup_skip_counts.get(key, 0) + 1
            if perf is not None:
                try:
                    perf.add_counter("warmup_skips", 1)
                except Exception:
                    pass

        # Per-timeframe preset suitability: sub-10min TFs need wide TP/SL ratio
        #   to overcome noise. High-WR / tight-TP presets get skipped on these TFs.
        LOW_TF = {"1min", "2min", "3min", "5min", "10min"}
        # Configurable floor (relaxGate.md): high-WR presets whose TP/SL sits
        # just under 1.5 after the live stop floor (e.g. 7 -> 1.43, 16 -> 1.25)
        # were skipped on every sub-10min TF, leaving only starved slow TFs.
        min_tp_sl = float(
            getattr(config, "tf_suitability_min_tp_sl_ratio", 1.5) or 1.5
        )

        def _preset_ok_for_tf(tf_name):
            if tf_name in LOW_TF:
                if getattr(config, "use_atr", False):
                    sl = max(float(getattr(config, "atr_sl_mult", 1.0)), 0.1)
                    tp = float(getattr(config, "atr_tp_mult", 1.0))
                    ok = (tp / sl) >= min_tp_sl
                    _log.debug(
                        "[tf] preset suitability | tf=%s atr tp/sl=%.2f ok=%s",
                        tf_name, tp / sl, ok,
                    )
                    return ok
                else:
                    rr = float(getattr(config, "risk_reward_ratio", 1.0))
                    ok = rr >= min_tp_sl
                    _log.debug(
                        "[tf] preset suitability | tf=%s rr=%.2f ok=%s",
                        tf_name, rr, ok,
                    )
                    return ok
            return True

        rows: List[Dict] = []
        trades_by_tf: Dict[str, pd.DataFrame] = {}
        all_trades_frames: List[pd.DataFrame] = []
        preset_id = str(
            getattr(config, "preset_key", "")
            or getattr(config, "preset_id", "")
            or ""
        )
        _manifest_required: List[str] = []
        _manifest_optional: List[str] = []
        _manifest_expected: Dict[str, int] = {}
        _manifest_meta: Dict[str, Dict] = {}
        _manifest_seen = set()

        def _register_export(tf_name, kind, path, expected_rows, *,
                             required=True):
            key = os.path.basename(path)
            if key in _manifest_seen:
                return
            _manifest_seen.add(key)
            meta = {
                "preset_id": preset_id,
                "timeframe": tf_name,
            }
            if expected_rows is not None:
                meta["expected_rows"] = int(expected_rows)
            if required:
                _manifest_required.append(path)
                if expected_rows is not None:
                    _manifest_expected[key] = int(expected_rows)
                _manifest_meta[key] = meta
            else:
                _manifest_optional.append(path)
                _manifest_meta[key] = meta

        _log.debug("[tf] optimize: %d timeframe(s) | frames=%s",
                             len(timeframes), sorted((snapshot.frames if snapshot is not None else frames).keys()))

        for tf in timeframes:
            tf_name = tf.value
            _warmup_floor = 0
            _warmup_valid = 0
            _log.debug("[tf] %s: start", tf_name)
            try:
                if not _preset_ok_for_tf(tf_name):
                    _log.debug("[tf] %s: skipped (low TF with tight TP)", tf_name)
                    rows.append(_skipped_row(
                        tf_name, "low TF with tight TP",
                        status=TaskStatus.CONFIG_INVALID,
                        error_code="TF_SUITABILITY",
                    ))
                    continue

                # Pre-flight TF suitability: skip (or fall back) when the date
                # range cannot produce a meaningful number of bars at this
                # resolution (e.g. a 60-min range resampled to 4h is empty).
                if snapshot is not None:
                    frame = snapshot.frames.get(tf_name)
                else:
                    frame = frames.get(tf_name)
                _tf_min = _timeframe_minutes(replace(config, timeframe=tf))
                _min_bars = _effective_min_bars(tf, _tf_min)
                _src_min = _source_minutes(tf_name)

                # Warm-up preflight: count valid, completed bars available as
                # of the replay cursor (NaN/gapped/forming bars excluded).
                # The strategy's indicator warm-up minimum (the NAN-GUARD
                # threshold in generate_signals) applies even when
                # tf_skip_on_insufficient_data is False. A frame that cannot
                # seed its indicators is recorded as an INSUFFICIENT_DATA skip,
                # never a FAILED traceback per scan.
                _warmup_floor = _strategy_min_bars(tf)
                _warmup_valid = 0
                _cursor = _replay_session_now(
                    snapshot.frames if snapshot is not None else frames,
                    config,
                )
                if _warmup_floor > 0:
                    _wr = check_warmup(
                        frame, _warmup_floor, now=_cursor,
                        timeframe=getattr(tf, "value", tf),
                    )
                    _warmup_valid = int(_wr.available)
                    if not _wr.ok:
                        _record_warmup_skip(tf_name, _wr.available, _wr.required)
                        rows.append(_skipped_row(
                            tf_name,
                            f"insufficient data for warmup: {_wr.available} bars < "
                            f"{_wr.required} required",
                            status=TaskStatus.INSUFFICIENT_DATA,
                            valid_bars=_wr.available,
                            required_bars=_wr.required,
                            error_code="INSUFFICIENT_DATA",
                        ))
                        continue
                else:
                    # Still record the available valid-bar count even when the
                    # strategy declares no warmup floor.
                    try:
                        if frame is not None and not frame.empty:
                            _probe = check_warmup(
                                frame, 1, now=_cursor,
                                timeframe=getattr(tf, "value", tf),
                            )
                            _warmup_valid = int(_probe.available)
                    except Exception:
                        _warmup_valid = 0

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
                        _log.info(
                            "[tf] %s unavailable -> fallback %s",
                            tf_name, fallback,
                        )
                        print(f"  [TF-FALLBACK] {tf_name} not available for this range, "
                              f"using {fallback} instead.")
                        if snapshot is not None:
                            data = snapshot.get_frame(fallback, config)
                        else:
                            data = defensive_copy(frames[fallback], config)
                        cfg = replace(config, timeframe=TimeFrame(fallback))
                    else:
                        print(f"  [TF-SKIP] Skipping {tf_name} TF: date range has {_src_min} minutes, "
                              f"requires at least {_tf_min * _min_bars} minutes "
                              f"({_min_bars} bars x {_tf_min} min).")
                        _log.info(
                            "[optimizer] TF-SKIP %s: date range %d minutes < %d required",
                            tf_name, _src_min, _tf_min * _min_bars,
                        )
                        rows.append(_skipped_row(
                            tf_name,
                            f"insufficient data: {_src_min} minutes < "
                            f"{_tf_min * _min_bars} required",
                            status=TaskStatus.INSUFFICIENT_DATA,
                            valid_bars=_warmup_valid,
                            required_bars=_warmup_floor or _min_bars,
                            error_code="INSUFFICIENT_DATA",
                        ))
                        continue
                else:
                    if snapshot is not None:
                        data = snapshot.get_frame(tf_name, config)
                    else:
                        data = defensive_copy(frame, config)
                    cfg = replace(config, timeframe=tf)

                strategy = self.strategy_factory.create(cfg.strategy_type)

                # Merge the primary anchor-trend into this timeframe's data
                if snapshot is not None:
                    # Snapshot path: precomputed, revision-cached merged frame
                    # (post primary+secondary anchor merge, pre HTF lag).
                    data = snapshot.get_merged_frame(tf_name, cfg)
                else:
                    anchor = htf_by_target.get(tf_name)
                    if anchor is not None:
                        data = data.sort_values("datetime").reset_index(drop=True)
                        merge_dir = str(getattr(cfg, "mtf_merge_asof_direction", "backward") or "backward")
                        _log.debug(
                            "[tf] %s: merging primary anchor | anchor_rows=%d direction=%s",
                            tf_name, len(anchor), merge_dir,
                        )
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
                        _log.debug(
                            "[tf] %s: applying HTF lag | lag=%d cols=%s",
                            tf_name, lag, htf_cols,
                        )
                        for col in htf_cols:
                            data[col] = data[col].shift(lag)
                        if "htf_trend" in data.columns:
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
                    # Session-aware now: HISTORICAL replays flag forming bars
                    # against the replayed session clock (last closed 1m bar
                    # + 1 minute), never the real wall clock whose date never
                    # matches the replayed session.
                    replay_now = _replay_session_now(
                        snapshot.frames if snapshot is not None else frames, cfg
                    )
                    if perf is not None and perf.enabled:
                        with perf.stage(f"tf:{tf_name}:forming"):
                            data = identify_forming_bars(
                                data, interval, config=cfg, now=replay_now)
                    else:
                        data = identify_forming_bars(
                            data, interval, config=cfg, now=replay_now)
                    forming = int(data["forming_bar"].sum()) if "forming_bar" in data.columns else -1
                    _log.debug(
                        "[tf] %s: forming-bar exclusion | interval=%d forming=%s",
                        tf_name, interval, forming,
                    )

                if feature_cache is not None:
                    from .feature_cache import feature_cache_scope

                    with feature_cache_scope(feature_cache):
                        if perf is not None and perf.enabled:
                            with perf.stage(f"tf:{tf_name}:signals"):
                                signals_df = strategy.generate_signals(data, cfg)
                        else:
                            signals_df = strategy.generate_signals(data, cfg)
                else:
                    if perf is not None and perf.enabled:
                        with perf.stage(f"tf:{tf_name}:signals"):
                            signals_df = strategy.generate_signals(data, cfg)
                    else:
                        signals_df = strategy.generate_signals(data, cfg)
                buy_signals = int((signals_df["signal"] == 1).sum())
                sell_signals = int((signals_df["signal"] == -1).sum())
                total_signals = int((signals_df["signal"] != 0).sum())
                _log.debug(
                    "[tf] %s: signals | buy=%d sell=%d total=%d rows=%d",
                    tf_name, buy_signals, sell_signals, total_signals, len(signals_df),
                )

                if export_dir and export_signals:
                    _export_signals = signals_df
                    if bool(getattr(cfg, "column_export_strip_prefix", True)):
                        _export_signals = strip_component_prefixes(_export_signals)
                    _sig_path = os.path.join(export_dir, f"signals_{tf_name}.csv")
                    _sig_owner = f"{preset_id or 'preset'}:{tf_name}:signals"
                    _register_export(
                        tf_name, "signals", _sig_path, len(_export_signals),
                        required=True,
                    )
                    if perf is not None and perf.enabled:
                        with perf.stage(f"tf:{tf_name}:export"):
                            write_csv_with_metadata(
                                _sig_path, _export_signals, add_metadata=True,
                                owner_task=_sig_owner,
                            )
                    else:
                        write_csv_with_metadata(
                            _sig_path, _export_signals, add_metadata=True,
                            owner_task=_sig_owner,
                        )
                    if perf is not None:
                        perf.add_counter("export_files_written", 1)
                        perf.add_counter("export_bytes_written", len(_export_signals) * 64)

                base = {
                    "timeframe": tf_name,
                    "candles": int(len(data)),
                    "buy_signals": buy_signals,
                    "sell_signals": sell_signals,
                    "total_signals": total_signals,
                    "error": "",
                }
                base.update(_task_meta(
                    status=TaskStatus.OK,
                    valid_bars=_warmup_valid,
                    required_bars=_warmup_floor,
                    closed_trades=0,
                    error_code="",
                ))

                if mode == "signals":
                    base.update({"total_trades": 0, "winning_trades": 0, "losing_trades": 0, "win_rate_pct": 0.0, "total_pnl": 0.0, "profit_factor": 0.0})
                    rows.append(base)
                    continue

                if getattr(cfg, "pre_backtest_data_validation", True):
                    validate_signals_dataframe(signals_df)

                validate_no_nan(signals_df, context=f"optimize-{tf_name}", config=cfg)

                if perf is not None and perf.enabled:
                    with perf.stage(f"tf:{tf_name}:backtest"):
                        trades, _ = BacktestService(strategy).run(
                            data, cfg, signals=signals_df, signals_validated=True
                        )
                else:
                    trades, _ = BacktestService(strategy).run(
                        data, cfg, signals=signals_df, signals_validated=True
                    )
                metrics = self.analyzer.analyze(trades, cfg.initial_capital)
                metrics.update(base)
                metrics["closed_trade_count"] = int(
                    metrics.get("total_trades", 0) or 0
                )

                trades_df = self.analyzer.trades_to_dataframe(trades)
                trades_df.insert(0, "timeframe", tf_name)
                trades_df = trades_df.drop_duplicates()

                if export_dir and export_trades:
                    _export_trades = trades_df
                    if bool(getattr(cfg, "column_export_strip_prefix", True)):
                        _export_trades = strip_component_prefixes(_export_trades)
                    _trd_path = os.path.join(export_dir, f"trades_{tf_name}.csv")
                    _trd_owner = f"{preset_id or 'preset'}:{tf_name}:trades"
                    _register_export(
                        tf_name, "trades", _trd_path, len(_export_trades),
                        required=True,
                    )
                    write_csv_with_metadata(
                        _trd_path, _export_trades, add_metadata=True,
                        owner_task=_trd_owner,
                    )
                    if perf is not None:
                        perf.add_counter("export_files_written", 1)
                        perf.add_counter("export_bytes_written", len(_export_trades) * 64)

                # Only publish the successful row after every required export
                # for this timeframe has completed atomically.
                rows.append(metrics)
                trades_by_tf[tf_name] = trades_df
                all_trades_frames.append(trades_df)
                _log.debug(
                    "[tf] %s: done | candles=%d signals=%d(+%d/-%d) trades=%d",
                    tf_name, int(len(data)), total_signals, buy_signals,
                    sell_signals, len(trades_df),
                )

            except Exception as exc:
                _status, _code = _classify_tf_exception(exc)
                _tb_id = _new_traceback_id()
                if isinstance(exc, ExportWriteError):
                    # The required output path was registered before writing;
                    # ensure it forces the manifest FAILED.
                    _exp_path = getattr(exc, "path", "") or ""
                    if _exp_path and export_dir:
                        _kind = "signals" if "signals_" in os.path.basename(
                            _exp_path) else "trades"
                        if os.path.basename(_exp_path) not in _manifest_seen:
                            _register_export(
                                tf_name, _kind, _exp_path, 0, required=True,
                            )
                if _status == TaskStatus.INSUFFICIENT_DATA:
                    # Known data-sufficiency failure: one-line warning, never a
                    # repeated traceback per scan/preset.
                    _log.warning(
                        "[tf] %s: %s [%s] traceback_id=%s: %s",
                        tf_name, _status.value, _code, _tb_id, exc,
                    )
                else:
                    _log.error(
                        "[tf] %s: FAILED [%s] traceback_id=%s: %s",
                        tf_name, _status.value, _tb_id, exc, exc_info=True,
                    )
                _failed_row = {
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
                }
                _failed_row.update(_task_meta(
                    status=_status,
                    valid_bars=locals().get("_warmup_valid", 0),
                    required_bars=locals().get("_warmup_floor", 0),
                    closed_trades=None,
                    error_code=_code,
                    traceback_id=_tb_id,
                ))
                rows.append(_failed_row)

        # One aggregated warning per skipped timeframe (per-pattern counters),
        # never one line per task/preset (dedup also coalesces repeat scans).
        if warmup_skip_counts:
            _by_tf = {}
            for (tf_name, available, required), count in warmup_skip_counts.items():
                entry = _by_tf.setdefault(tf_name, {"tasks": 0, "counts": []})
                entry["tasks"] += count
                entry["counts"].append((available, required, count))
            for tf_name, entry in sorted(_by_tf.items()):
                detail = ", ".join(
                    f"{avail}/{req}x{cnt}" for avail, req, cnt in entry["counts"]
                )
                _log.warning(
                    "[tf] %s: warmup preflight skipped %d task(s) "
                    "(INSUFFICIENT_DATA; valid/required: %s)",
                    tf_name, entry["tasks"], detail,
                )
            if perf is not None:
                try:
                    perf.set_metric("warmup_skipped_tasks", warmup_skip_tasks)
                    perf.add_counter("warmup_skipped_tasks", warmup_skip_tasks)
                except Exception:
                    pass

        # Publish the export manifest after every required file has been
        # written. Files for skipped/failed timeframes are recorded explicitly
        # as NOT_GENERATED instead of being read as empty valid results.
        if export_dir:
            tf_names = [
                tf.value if hasattr(tf, "value") else str(tf)
                for tf in timeframes
            ]
            for tf_name in tf_names:
                for kind, wanted in (
                    ("signals", export_signals),
                    ("trades", export_trades and mode != "signals"),
                ):
                    if not wanted:
                        continue
                    path = os.path.join(export_dir, f"{kind}_{tf_name}.csv")
                    if os.path.basename(path) in _manifest_seen:
                        continue
                    _register_export(tf_name, kind, path, None, required=False)

            manifest = None
            manifest_error = ""
            try:
                manifest = publish_export_manifest(
                    export_dir,
                    scan_id=get_session_id(),
                    preset_id=preset_id,
                    timeframe=(
                        tf_names[0] if len(tf_names) == 1 else ",".join(tf_names)
                    ),
                    required_files=_manifest_required,
                    optional_files=_manifest_optional,
                    expected_rows=_manifest_expected,
                    file_meta=_manifest_meta,
                )
            except Exception as exc:  # manifest write failure is an export failure
                manifest_error = str(exc)
                _log.error(
                    "[export] manifest publish FAILED dir=%s preset=%s: %s",
                    export_dir, preset_id or "-", exc,
                )

            if manifest is not None and not manifest.get("ok", False):
                bad_tfs = {
                    str((_manifest_meta.get(name) or {}).get("timeframe", ""))
                    for name, entry in (manifest.get("files") or {}).items()
                    if entry.get("required") and entry.get("status") != "OK"
                }
                bad_tfs.discard("")
                reason = "; ".join(manifest.get("errors") or []) or "manifest mismatch"
                _log.error(
                    "[export] manifest FAILED dir=%s preset=%s errors=%s",
                    export_dir, preset_id or "-", reason,
                )
                for row in rows:
                    if row.get("status") != TaskStatus.OK.value:
                        continue
                    if bad_tfs and str(row.get("timeframe", "")) not in bad_tfs:
                        continue
                    row["status"] = TaskStatus.EXPORT_FAILED.value
                    row["error_code"] = "EXPORT_MANIFEST_FAILED"
                    row["error"] = f"export manifest failed: {reason}"
                    row["traceback_id"] = _new_traceback_id()
                    row["closed_trade_count"] = None
            elif manifest_error:
                for row in rows:
                    if row.get("status") != TaskStatus.OK.value:
                        continue
                    row["status"] = TaskStatus.EXPORT_FAILED.value
                    row["error_code"] = "EXPORT_MANIFEST_FAILED"
                    row["error"] = f"export manifest write failed: {manifest_error}"
                    row["traceback_id"] = _new_traceback_id()
                    row["closed_trade_count"] = None

        _log.debug(
            "[tf] sweep done | rows=%d timeframes_with_trades=%d",
            len(rows), len(trades_by_tf),
        )
        return rows, trades_by_tf, all_trades_frames
