import logging

import numpy as np
import pandas as pd

_regime_log = logging.getLogger(__name__)


_TF_MINUTES = {
    "1min": 1, "2min": 2, "3min": 3, "5min": 5, "10min": 10,
    "15min": 15, "30min": 30, "1h": 60, "4h": 240, "1d": 1440,
}

_REGIME_COLUMNS = [
    "regime_ema_fast", "regime_ema_slow", "regime_atr", "regime_adx",
    "regime_di_plus", "regime_di_minus", "regime_gap_atr",
    "regime_slope_atr", "regime_di_spread", "regime_atr_ratio",
    "regime", "regime_dir", "regime_valid",
    "market_state", "atr_percentile",
]


def _tf_to_minutes(value):
    if value is None:
        return 1
    text = value.value if hasattr(value, "value") else str(value)
    return _TF_MINUTES.get(text, 1)


def _parse_hhmm(value, default):
    try:
        return pd.Timestamp(str(value or default)).time()
    except Exception:
        return pd.Timestamp(default).time()


def _resample_ohlcv(df, minutes):
    frame = df.set_index("datetime")
    rule = f"{int(minutes)}min"
    agg = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
    }
    if "volume" in frame.columns:
        agg["volume"] = "sum"
    return (
        frame.resample(rule, closed="right", label="right")
        .agg(agg)
        .dropna(subset=["open", "high", "low", "close"])
        .reset_index()
    )


def _compute_adx(df, period=14):
    period = max(1, int(period))
    high = df["high"]
    low = df["low"]
    close = df["close"]

    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
        index=df.index,
        dtype=float,
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
        index=df.index,
        dtype=float,
    )

    true_range = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)

    alpha = 1.0 / period
    atr = true_range.ewm(alpha=alpha, adjust=False, min_periods=1).mean()
    atr_safe = atr.replace(0.0, np.nan)

    plus_di = 100.0 * plus_dm.ewm(
        alpha=alpha, adjust=False, min_periods=1
    ).mean() / atr_safe
    minus_di = 100.0 * minus_dm.ewm(
        alpha=alpha, adjust=False, min_periods=1
    ).mean() / atr_safe

    di_sum = (plus_di + minus_di).replace(0.0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / di_sum
    adx = dx.ewm(alpha=alpha, adjust=False, min_periods=1).mean()

    return adx, plus_di, minus_di, atr


def _classify_regime(frame, config):
    ema_fast_period = max(1, int(getattr(config, "regime_ema_fast", 5) or 5))
    ema_slow_period = max(1, int(getattr(config, "regime_ema_slow", 13) or 13))
    adx_period = max(1, int(getattr(config, "regime_adx_period", 14) or 14))

    ema_fast = frame["close"].ewm(span=ema_fast_period, adjust=False).mean()
    ema_slow = frame["close"].ewm(span=ema_slow_period, adjust=False).mean()
    adx, plus_di, minus_di, atr = _compute_adx(frame, adx_period)

    atr_safe = atr.replace(0.0, np.nan)
    gap_atr = (ema_fast - ema_slow) / atr_safe
    slope_atr = ema_fast.diff() / atr_safe
    di_sum = (plus_di + minus_di).replace(0.0, np.nan)
    di_spread = (plus_di - minus_di) / di_sum
    atr_ratio = atr / atr.rolling(20, min_periods=5).mean().replace(0.0, np.nan)

    adx_trend = float(getattr(config, "regime_adx_trend_min", 22.0) or 22.0)
    adx_chop = float(getattr(config, "regime_adx_chop_max", 18.0) or 18.0)
    gap_trend = float(getattr(config, "regime_gap_atr_trend", 0.20) or 0.20)
    gap_chop = float(getattr(config, "regime_gap_atr_chop", 0.15) or 0.15)
    di_min = float(getattr(config, "regime_di_spread_min", 0.05) or 0.05)

    trend_up = (
        (adx >= adx_trend)
        & (gap_atr >= gap_trend)
        & (di_spread >= di_min)
    )
    trend_down = (
        (adx >= adx_trend)
        & (gap_atr <= -gap_trend)
        & (di_spread <= -di_min)
    )
    range_market = (adx < adx_chop) & (gap_atr.abs() < gap_chop)

    regime = np.select(
        [trend_up.to_numpy(), trend_down.to_numpy(), range_market.to_numpy()],
        ["TREND_UP", "TREND_DOWN", "RANGE"],
        default="TRANSITION",
    )

    transition_dir = np.where(
        gap_atr.to_numpy() >= gap_trend,
        1,
        np.where(gap_atr.to_numpy() <= -gap_trend, -1, 0),
    )
    regime_dir = np.where(
        trend_up.to_numpy(),
        1,
        np.where(trend_down.to_numpy(), -1, transition_dir),
    )

    valid = (
        adx.notna()
        & gap_atr.notna()
        & di_spread.notna()
        & atr.notna()
        & pd.Series(
            np.arange(len(frame)) >= adx_period,
            index=frame.index,
            dtype=bool,
        )
    )

    out = frame[["datetime"]].copy()
    out["regime_ema_fast"] = ema_fast
    out["regime_ema_slow"] = ema_slow
    out["regime_atr"] = atr
    out["regime_adx"] = adx
    out["regime_di_plus"] = plus_di
    out["regime_di_minus"] = minus_di
    out["regime_gap_atr"] = gap_atr
    out["regime_slope_atr"] = slope_atr
    out["regime_di_spread"] = di_spread
    out["regime_atr_ratio"] = atr_ratio
    out["regime"] = regime
    out["regime_dir"] = regime_dir.astype(int)
    out["regime_valid"] = valid.fillna(False).astype(bool)

    # ---- Five-state market classification (SignalController design) ----
    # HIGH_VOLATILITY takes precedence; then the validated regime direction;
    # SIDEWAYS for the range state; everything else is TRANSITION (WAIT).
    # Leading NaNs of the rolling percentile are filled with 0.5 (neutral):
    # the NAN-GUARD rejects frames with >5% NaN in any column, and warmup
    # bars carry no volatility verdict anyway.
    _atr_pctl = atr.rolling(120, min_periods=30).rank(pct=True).fillna(0.5)
    _regime_arr = np.asarray(regime)
    _valid_arr = valid.fillna(False).to_numpy(dtype=bool)
    _market_state = np.select(
        [
            (_atr_pctl >= 0.8).to_numpy(),
            _valid_arr & (_regime_arr == "TREND_UP"),
            _valid_arr & (_regime_arr == "TREND_DOWN"),
            _regime_arr == "RANGE",
        ],
        ["HIGH_VOLATILITY", "STRONG_UPTREND", "STRONG_DOWNTREND", "SIDEWAYS"],
        default="TRANSITION",
    )
    out["market_state"] = _market_state
    out["atr_percentile"] = _atr_pctl
    return out


def _add_session_features(df, config):
    out = df.copy()
    dt = pd.to_datetime(out["datetime"])
    day = dt.dt.normalize()

    typical = (out["high"] + out["low"] + out["close"]) / 3.0
    out["session_mean"] = typical.groupby(day).transform(
        lambda series: series.expanding().mean()
    )

    orb_start = _parse_hhmm(getattr(config, "orb_start_time", "09:15"), "09:15")
    orb_end = _parse_hhmm(getattr(config, "orb_end_time", "09:30"), "09:30")
    times = dt.dt.time

    try:
        from trading_engine.utils.guards import get_boolean
        orb_asof = get_boolean(config, "orb_asof_enabled", True)
    except Exception:
        orb_asof = bool(getattr(config, "orb_asof_enabled", True))

    if not orb_asof:
        # Legacy branch: preserve the original pre-fix behaviour exactly.
        orb_mask = (times >= orb_start) & (times < orb_end)
        out["_session_day"] = day
        if orb_mask.any():
            orb = (
                out.loc[orb_mask]
                .groupby("_session_day")
                .agg(orb_high=("high", "max"), orb_low=("low", "min"))
            )
            out = out.merge(
                orb, left_on="_session_day", right_index=True, how="left"
            )
        else:
            out["orb_high"] = np.nan
            out["orb_low"] = np.nan
        out = out.drop(columns=["_session_day"])
        orb_range = (out["orb_high"] - out["orb_low"]).replace(0.0, np.nan)
        out["orb_position"] = (
            (out["close"] - out["orb_low"]) / orb_range
        ).clip(0.0, 1.0)
        return out

    # Right-labelled ORB buckets: a bucket labelled T covers (T-tf, T].
    # The ORB window [orb_start, orb_end) therefore contains the buckets
    # whose right labels satisfy (orb_start, orb_end].
    orb_bucket_mask = (times > orb_start) & (times <= orb_end)

    # Full-day ORB diagnostics (pre-as-of broadcast; useful for audit).
    out["orb_high_raw"] = out["high"].where(orb_bucket_mask).groupby(day).transform("max")
    out["orb_low_raw"] = out["low"].where(orb_bucket_mask).groupby(day).transform("min")

    # Expected bucket count for the configured base timeframe.
    base_minutes = _tf_to_minutes(getattr(config, "timeframe", None))
    try:
        _start_dt = pd.Timestamp.combine(pd.Timestamp("2000-01-01").date(), orb_start)
        _end_dt = pd.Timestamp.combine(pd.Timestamp("2000-01-01").date(), orb_end)
        window_minutes = int((_end_dt - _start_dt).total_seconds() // 60)
    except Exception:
        window_minutes = 0
    if window_minutes > 0 and base_minutes > 0:
        expected_buckets = max(1, int(np.ceil(window_minutes / base_minutes)))
    else:
        expected_buckets = 1

    bucket_counts = (
        pd.Series(orb_bucket_mask.astype(int), index=out.index)
        .groupby(day)
        .transform("sum")
    )
    out["orb_window_complete"] = (bucket_counts >= expected_buckets).fillna(False).astype(bool)

    # Availability: only after the bar labelled orb_end has closed, and only
    # when every expected ORB bucket was present that day.
    day_offset = pd.Timedelta(
        hours=orb_end.hour, minutes=orb_end.minute, seconds=orb_end.second
    )
    orb_end_ts = day + day_offset
    orb_available = (dt >= orb_end_ts) & out["orb_window_complete"]
    out["orb_available"] = orb_available.fillna(False).astype(bool)

    out["orb_high"] = out["orb_high_raw"].where(out["orb_available"], np.nan)
    out["orb_low"] = out["orb_low_raw"].where(out["orb_available"], np.nan)
    orb_range = (out["orb_high"] - out["orb_low"]).replace(0.0, np.nan)
    out["orb_position"] = (
        (out["close"] - out["orb_low"]) / orb_range
    ).clip(0.0, 1.0)

    return out


def _add_execution_features(df, config):
    period = max(1, int(getattr(config, "regime_exec_adx_period", 14) or 14))
    adx, plus_di, minus_di, atr = _compute_adx(df, period)
    di_sum = (plus_di + minus_di).replace(0.0, np.nan)

    if "ema_fast" in df.columns and "ema_slow" in df.columns:
        ema_fast = df["ema_fast"]
        ema_slow = df["ema_slow"]
    else:
        fast = max(1, int(getattr(config, "ema_fast_period", 9) or 9))
        slow = max(1, int(getattr(config, "ema_slow_period", 15) or 15))
        ema_fast = df["close"].ewm(span=fast, adjust=False).mean()
        ema_slow = df["close"].ewm(span=slow, adjust=False).mean()

    atr_safe = atr.replace(0.0, np.nan)
    exec_gap_atr = (ema_fast - ema_slow) / atr_safe

    df["exec_adx"] = adx
    df["exec_di_plus"] = plus_di
    df["exec_di_minus"] = minus_di
    df["exec_di_spread"] = (plus_di - minus_di) / di_sum
    df["exec_gap_atr"] = exec_gap_atr

    if "atr" in df.columns:
        base_atr = df["atr"].replace(0.0, np.nan)
    else:
        base_atr = atr_safe
    df["session_mean_dist_atr"] = (df["close"] - df["session_mean"]) / base_atr
    return df


def compute_regime_features(df, config):
    if df is None or df.empty or "datetime" not in df.columns:
        return df

    base_minutes = _tf_to_minutes(getattr(config, "timeframe", None))
    regime_minutes = _tf_to_minutes(getattr(config, "regime_tf", "5min"))
    _regime_log.debug("[regime] features on %d rows | base_tf=%smin regime_tf=%smin",
                      len(df), base_minutes, regime_minutes)

    out = df.copy()
    drop_cols = [
        c for c in _REGIME_COLUMNS
        + [
            "session_mean", "orb_high", "orb_low", "orb_position",
            "orb_high_raw", "orb_low_raw", "orb_available",
            "orb_window_complete",
            "session_mean_dist_atr", "exec_adx", "exec_di_plus",
            "exec_di_minus", "exec_di_spread", "exec_gap_atr",
        ]
        if c in out.columns
    ]
    if drop_cols:
        out = out.drop(columns=drop_cols)

    out = _add_session_features(out, config)
    out = _add_execution_features(out, config)

    if base_minutes >= regime_minutes:
        features = _classify_regime(out, config)
        for col in _REGIME_COLUMNS:
            out[col] = features[col].to_numpy()
        return out

    regime_frame = _resample_ohlcv(out, regime_minutes)
    if regime_frame.empty:
        out["regime"] = "TRANSITION"
        out["regime_dir"] = 0
        out["regime_valid"] = False
        return out

    features = _classify_regime(regime_frame, config)
    lag_bars = int(getattr(config, "regime_lag_bars", 0) or 0)
    feature_cols = [c for c in _REGIME_COLUMNS if c in features.columns]
    if lag_bars > 0:
        features[feature_cols] = features[feature_cols].shift(lag_bars)

    merge_left = out.drop(columns=feature_cols, errors="ignore").sort_values("datetime")
    merge_right = features.sort_values("datetime")
    merged = pd.merge_asof(
        merge_left,
        merge_right,
        on="datetime",
        direction=str(getattr(config, "mtf_merge_asof_direction", "backward") or "backward"),
    )

    merged["regime"] = merged["regime"].fillna("TRANSITION")
    merged["regime_dir"] = pd.to_numeric(
        merged["regime_dir"], errors="coerce"
    ).fillna(0).astype(int)
    merged["regime_valid"] = merged["regime_valid"].fillna(False).astype(bool)
    return merged
