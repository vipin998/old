import os
import os
import random
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED, TimeoutError
from datetime import date, datetime, timedelta, time as dt_time
from typing import Any, Dict, List, Tuple

import pandas as pd
from dhanhq import DhanContext, dhanhq

from src.config import Config
from src.models.backtest_config import BacktestConfig
from src.services.ist_timezone import (
    detect_epoch_type, IST, IST_TZ_NAME, ist_now, ist_today,
)
from .base_repository import MarketDataRepository
from .repository_cache import CacheEntry, RepositoryCache


class _RateLimiter:
    def __init__(self, min_interval_sec: float = 1.0):
        self.min_interval_sec = float(min_interval_sec)
        self._last_ts = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        now = time.time()
        with self._lock:
            elapsed = now - self._last_ts
            if elapsed < self.min_interval_sec:
                time.sleep(self.min_interval_sec - elapsed)
            self._last_ts = time.time()


def _daterange_chunks(from_date: str, to_date: str, chunk_days: int) -> List[Tuple[str, str]]:
    start = datetime.fromisoformat(from_date)
    end = datetime.fromisoformat(to_date)
    out = []
    cur = start
    while cur <= end:
        nxt = min(cur + timedelta(days=chunk_days), end)
        out.append((cur.date().isoformat(), nxt.date().isoformat()))
        cur = nxt + timedelta(days=1)
    return out


class NonRetryableDhanError(RuntimeError):
    """Dhan rejected the request in a way that retrying cannot fix.

    Examples: invalid/expired access token, or an account plan that does not
    include Data APIs (DH-902). These must surface immediately instead of
    burning through SDK retries and looking like a network timeout.
    """


class NoDataDhanError(NonRetryableDhanError):
    """Dhan has no data for the requested range (DH-907).

    This is not transient, so data fetchers catch it and treat the affected
    chunk as empty instead of retrying the same request with backoff.
    """


_OHLCV_COLUMNS = ["datetime", "open", "high", "low", "close", "volume"]

_NO_DATA_MARKERS = (
    "dh-907",
)

_NON_RETRYABLE_MARKERS = (
    "dh-902",
    "invalid_access",
    "data apis plan",
    "dh-901",
    "invalid authentication",
    "invalid token",
    "expired token",
)


def _is_non_retryable_sdk_error(message) -> bool:
    text = str(message or "").lower()
    return any(marker in text for marker in _NON_RETRYABLE_MARKERS)


def _is_no_data_sdk_error(message) -> bool:
    text = str(message or "").lower()
    return any(marker in text for marker in _NO_DATA_MARKERS)


def _count_weekdays(from_date: str, to_date: str) -> int:
    start = datetime.fromisoformat(from_date).date()
    end = datetime.fromisoformat(to_date).date()
    days = (end - start).days + 1
    if days <= 0:
        return 0
    full_weeks = days // 7
    count = full_weeks * 5
    rem = days % 7
    for i in range(rem):
        d = start + timedelta(days=full_weeks * 7 + i)
        if d.weekday() < 5:
            count += 1
    return count


def _calculate_expected_bars(
    from_date: str, to_date: str, interval: int | None = None, config=None
) -> int:
    from src.services import ist_timezone as ist

    holiday_check = bool(getattr(config, "holiday_check_enabled", True)) if config else True
    holidays_path = getattr(config, "nse_holidays_path", None) if config else None

    trading_days = None
    if holiday_check:
        trading_days = ist.trading_days_in_range(from_date, to_date, holidays_path)

    if interval is None or interval <= 0:
        return len(trading_days) if trading_days is not None else _count_weekdays(from_date, to_date)

    default_open = dt_time(9, 15)
    default_close = dt_time(15, 30)
    if config:
        try:
            default_open = datetime.strptime(
                getattr(config, "session_open_time", "09:15"), "%H:%M"
            ).time()
        except Exception:
            pass
        try:
            default_close = datetime.strptime(
                getattr(config, "session_close_time", "15:30"), "%H:%M"
            ).time()
        except Exception:
            pass

    if trading_days is not None:
        total_bars = 0
        for d in trading_days:
            sess = ist.get_special_session(d)
            if sess is not None:
                open_t, close_t, _ = sess
            else:
                open_t, close_t = default_open, default_close
            session_minutes = max(
                (close_t.hour * 60 + close_t.minute) - (open_t.hour * 60 + open_t.minute), 1
            )
            total_bars += session_minutes // interval
        return total_bars

    session_minutes = max(
        (default_close.hour * 60 + default_close.minute) - (default_open.hour * 60 + default_open.minute), 1
    )
    return (session_minutes // interval) * _count_weekdays(from_date, to_date)


def _chunk_trading_run(run_days, chunk_days):
    """Split a contiguous run of trading dates into calendar-day chunks."""
    chunks = []
    i = 0
    while i < len(run_days):
        start_day = run_days[i]
        limit = start_day + timedelta(days=chunk_days - 1)
        j = i
        while j < len(run_days) and run_days[j] <= limit:
            j += 1
        chunks.append((start_day.isoformat(), run_days[j - 1].isoformat()))
        i = j
    return chunks


def validate_fetched_data(
    df: pd.DataFrame,
    from_date: str,
    to_date: str,
    interval: int | None = None,
    config=None,
) -> pd.DataFrame:
    if config is not None and not bool(getattr(config, "data_integrity_check_enabled", True)):
        return df
    if df is None or df.empty:
        if df is None:
            return pd.DataFrame(columns=["datetime", "open", "high", "low", "close", "volume"])
        near_window = int(getattr(config, "date_empty_near_present_window_days",
                                   BacktestConfig.date_empty_near_present_window_days)) if config else BacktestConfig.date_empty_near_present_window_days
        today = datetime.now().date()
        try:
            end_dt = datetime.fromisoformat(to_date).date()
            if today - timedelta(days=near_window) <= end_dt <= today + timedelta(days=near_window):
                print(
                    f"  [DATE] No data available for {from_date} -> {to_date}. "
                    f"End date is within {near_window} days of today ({today.isoformat()}). "
                    f"These may be future dates or recent days not yet available."
                )
        except Exception:
            pass
        return df

    ohlc_enabled = bool(getattr(config, "data_ohlc_consistency_check", True)) if config is not None else True
    if ohlc_enabled and all(col in df.columns for col in ["low", "high", "open", "close"]):
        bad_ohlc = (
            (df["low"] > df["high"]) |
            (df["open"] > df["high"]) |
            (df["close"] < df["low"])
        )
        if bad_ohlc.any():
            n_dropped = bad_ohlc.sum()
            print(f"  [VALIDATE] Dropping {n_dropped} bar(s) with inconsistent OHLC "
                  f"(low>high, open>high, or close<low)")
            df = df[~bad_ohlc].reset_index(drop=True)
            if df.empty:
                return df

    dup_mask = df["datetime"].duplicated()
    if dup_mask.any():
        n_dup = dup_mask.sum()
        print(f"  [VALIDATE] Dropping {n_dup} duplicate timestamp(s), keeping first")
        df = df[~dup_mask].reset_index(drop=True)

    if not df["datetime"].is_monotonic_increasing:
        print("  [VALIDATE] Timestamps not monotonic, sorting")
        df = df.sort_values("datetime").reset_index(drop=True)

    spike_pct = float(getattr(config, "data_price_spike_pct", 5.0)) if config is not None else 5.0
    spike_threshold = spike_pct / 100.0

    df["spike_corrected"] = False
    df["is_event_gap"] = False

    if len(df) > 1:
        prev_close = df["close"].shift(1)
        valid_denom = prev_close.abs() > 1e-9
        spike_mask = pd.Series(False, index=df.index)
        if valid_denom.any():
            spike_up = (df.loc[valid_denom, "high"] - prev_close[valid_denom]).abs() / prev_close[valid_denom].abs() > spike_threshold
            spike_down = (df.loc[valid_denom, "low"] - prev_close[valid_denom]).abs() / prev_close[valid_denom].abs() > spike_threshold
            spike_mask.loc[valid_denom] = spike_up | spike_down

        if spike_mask.any():
            n_spikes = spike_mask.sum()
            print(f"  [VALIDATE] {n_spikes} price spike(s) detected "
                  f"(> {spike_pct}% from prev close); replacing with flat bar")
            for col in ["open", "high", "low", "close"]:
                df.loc[spike_mask, col] = prev_close.loc[spike_mask].values
            df.loc[spike_mask, "spike_corrected"] = True

        gap_mask = pd.Series(False, index=df.index)
        if valid_denom.any():
            gap = (df.loc[valid_denom, "open"] - prev_close[valid_denom]).abs() / prev_close[valid_denom].abs()
            gap_mask.loc[valid_denom] = gap > spike_threshold
        if gap_mask.any():
            n_gaps = gap_mask.sum()
            print(f"  [VALIDATE] {n_gaps} gap(s) detected between open and prev close "
                  f"> {spike_pct}%; flagged is_event_gap=True")
            df.loc[gap_mask, "is_event_gap"] = True

    zero_streak_max = int(getattr(config, "data_zero_volume_streak_max", 20)) if config is not None else 20
    if "volume" in df.columns and zero_streak_max > 0:
        zero = (df["volume"] == 0).astype(int)
        streak = zero.groupby((zero != zero.shift()).cumsum()).cumsum()
        max_streak = int(streak.max()) if not streak.empty else 0
        if max_streak > zero_streak_max:
            print(f"  [VALIDATE] {max_streak} consecutive zero-volume bars detected "
                   f"(max allowed: {zero_streak_max}) -- likely holiday or data gap; "
                  f"returning empty DataFrame")
            return pd.DataFrame(columns=df.columns)

    min_pct = float(getattr(config, "data_completeness_min_pct", 90.0)) if config is not None else 90.0
    expected = _calculate_expected_bars(from_date, to_date, interval, config)
    if expected > 0:
        actual = len(df)
        pct_complete = (actual / expected) * 100.0
        if pct_complete < min_pct:
            print(f"  [VALIDATE] Data completeness: {actual}/{expected} bars "
                  f"({pct_complete:.1f}%), below {min_pct}% threshold")

    df = _apply_volume_quality(df, config)
    return df


def _apply_volume_quality(df: pd.DataFrame, config=None) -> pd.DataFrame:
    """Distinguish volume=0 (anomaly) from volume=NaN (missing field).

    Adds a ``volume_quality`` column:
        1.0 = actual volume from API
        0.5 = filled from median (zero-volume anomaly)
        0.0 = filled from carry-forward (NaN/missing volume)

    volume=NaN is filled via carry-forward (quality 0). volume=0 is filled via
    the configured method (median by default, quality 0.5).
    """
    if df is None or df.empty:
        return df

    df = df.copy()

    if "volume" not in df.columns:
        df["volume"] = 1.0
        df["volume_quality"] = 0.0
        return df

    df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
    df["volume_quality"] = 1.0

    method = str(getattr(config, "volume_zero_fill_method", "median") or "median") if config is not None else "median"
    crosscheck_atr = bool(getattr(config, "volume_crosscheck_with_atr", True)) if config is not None else True

    # ---- NaN volume (missing field) -> carry-forward, quality = 0 ----
    nan_mask = df["volume"].isna()
    if nan_mask.any():
        df["volume"] = df["volume"].ffill()
        df.loc[nan_mask, "volume_quality"] = 0.0
        print(f"  [VOLUME] {int(nan_mask.sum())} NaN volume bar(s) filled via carry-forward")

    # Leading / all-NaN fallback: back-fill, then a configured default.
    if df["volume"].isna().any():
        df["volume"] = df["volume"].bfill()
        still_nan = df["volume"].isna()
        if still_nan.any():
            df.loc[still_nan, "volume"] = 1000.0
            df.loc[still_nan, "volume_quality"] = 0.0

    # ---- Zero volume (anomaly) -> fill per method, quality = 0.5 ----
    zero_mask = df["volume"] == 0
    if zero_mask.any():
        if method == "skip":
            df.loc[zero_mask, "volume_quality"] = 0.5
        else:
            nonzero = df["volume"].where(df["volume"] != 0)
            med_vol = nonzero.rolling(20, min_periods=1).median()

            if method == "carry_forward":
                fill = nonzero.ffill()
            else:
                fill = med_vol
                if crosscheck_atr:
                    rng = df["high"] - df["low"]
                    med_rng = rng.rolling(20, min_periods=1).median().replace(0, float("nan"))
                    ratio = (rng / med_rng).clip(0.25, 4.0).fillna(1.0)
                    fill = fill * ratio

            fill = fill.fillna(1000.0)
            df.loc[zero_mask, "volume"] = fill[zero_mask]
            df.loc[zero_mask, "volume_quality"] = 0.5
            for idx in df.index[zero_mask]:
                print(f"  [VOLUME] Zero volume at bar {idx}, filled with {df.loc[idx, 'volume']:.0f}")

    return df


class DhanRepository(MarketDataRepository):

    def __init__(self):
        cfg = Config.load()
        self.client_id = cfg.client_id
        self.access_token = cfg.access_token
        self.security_id = cfg.security_id
        self.exchange_segment = cfg.exchange_segment
        self.instrument_type = cfg.instrument_type

        ctx = DhanContext(self.client_id, self.access_token)
        self._dhan = dhanhq(ctx)

        self._limiter = _RateLimiter(float(os.getenv("DHAN_MIN_REQUEST_INTERVAL_SEC", "0.25")))

        self.max_retries = int(os.getenv("DHAN_MAX_RETRIES", "6"))
        self.base_backoff_sec = float(os.getenv("DHAN_BACKOFF_BASE_SEC", "1.0"))
        self.max_backoff_sec = float(os.getenv("DHAN_BACKOFF_MAX_SEC", "60"))
        self.max_concurrency = int(os.getenv("DHAN_MAX_CONCURRENCY", "4"))

        self.chunk_days_1m = int(os.getenv("DHAN_CHUNK_DAYS_1M", "7"))
        self.chunk_days_1h = int(os.getenv("DHAN_CHUNK_DAYS_1H", "60"))
        self.chunk_days_1d = int(os.getenv("DHAN_CHUNK_DAYS_1D", "365"))

        self._epoch_is_utc = True
        self._epoch_detected = False
        self._epoch_lock = threading.Lock()
        self._holidays_loaded = False

        # Date-aware cache (see repository_cache.py). Separate entry per trading
        # day so yesterday's bars are never served for today's request.
        self._cache = RepositoryCache()

    # ------------------------------------------------------------------
    # Cache helpers (date-aware, session-boundary aware)
    # ------------------------------------------------------------------
    def _cache_trading_date(self, from_date, to_date) -> date:
        """Return the trading date a single-day request refers to."""
        if from_date == to_date:
            try:
                return datetime.fromisoformat(str(from_date)).date()
            except (ValueError, TypeError):
                pass
        return ist_today()

    def _make_cache_key(self, interval, from_date, to_date, config=None) -> str:
        date_aware = bool(getattr(config, "cache_date_aware_keys", True))
        trading_date = self._cache_trading_date(from_date, to_date)
        return self._cache.make_key(self.security_id, interval, trading_date,
                                    date_aware=date_aware)

    def _purge_at_session_start(self, config=None) -> None:
        if not bool(getattr(config, "cache_purge_at_session_start", True)):
            return
        today = ist_today()
        if self._cache.purge_if_new_session(today):
            print(f"  [CACHE] New session ({today}) — purged repository cache.")

    def _get_from_cache(self, key, config=None):
        return self._cache.get(key, ist_now(), config)

    def _put_cache(self, key, df, trading_date, config=None) -> None:
        if df is None or getattr(df, "empty", True):
            return
        now = ist_now()
        entry = CacheEntry(
            df=df,
            created_at=now,
            expires_at=self._cache.entry_expires_at(now, config),
            trading_date=trading_date,
        )
        self._cache.put(key, entry)

    # ------------------------------------------------------------------
    # Trading-day chunk scheduling (holiday/weekend aware)
    # ------------------------------------------------------------------
    def _build_trading_chunks(self, from_date, to_date, chunk_days,
                              config=None, break_on_gap=True):
        """Split a date range into fetch chunks, skipping weekends/holidays.

        When ``break_on_gap`` is True, each contiguous run of trading days is a
        chunk (subdivided by ``chunk_days``). When False, leading/trailing
        non-trading days are trimmed and a single contiguous range is kept.
        Returns a list of (from_date, to_date) ISO-string tuples.
        """
        from src.services import ist_timezone as ist

        chunk_days = max(1, int(chunk_days))
        holiday_check = bool(getattr(config, "holiday_check_enabled", True)) if config else True

        if not holiday_check:
            return _daterange_chunks(str(from_date), str(to_date), chunk_days)

        start = datetime.fromisoformat(str(from_date)).date()
        end = datetime.fromisoformat(str(to_date)).date()
        holidays_path = getattr(config, "nse_holidays_path", None) if config else None
        trading_days = ist.trading_days_in_range(start, end, holidays_path)

        if not trading_days:
            return []

        if not break_on_gap:
            return _daterange_chunks(
                trading_days[0].isoformat(), trading_days[-1].isoformat(), chunk_days
            )

        chunks = []
        run = [trading_days[0]]
        for d in trading_days[1:]:
            if (d - run[-1]).days == 1:
                run.append(d)
            else:
                chunks.extend(_chunk_trading_run(run, chunk_days))
                run = [d]
        chunks.extend(_chunk_trading_run(run, chunk_days))
        return chunks

    @staticmethod
    def _empty_attempts(config=None):
        """Number of retries when a fetch returns no data."""
        if config is not None:
            val = getattr(config, "empty_response_max_retries", None)
            if val is not None:
                return int(val)
        return 2

    # ------------------------------------------------------------------
    # SDK call wrapper with retry + rate limiting
    # ------------------------------------------------------------------
    def _call_sdk(self, method_name: str, **kwargs) -> Any:
        method = getattr(self._dhan, method_name)

        last_error = None
        for attempt in range(self.max_retries + 1):
            self._limiter.wait()
            try:
                result = method(**kwargs)
                if result.get("status") == "failure":
                    remarks = result.get("remarks", "SDK call failed")
                    message = str(remarks)
                    if _is_no_data_sdk_error(message):
                        raise NoDataDhanError(
                            f"Dhan has no data for the request: {message}"
                        )
                    if _is_non_retryable_sdk_error(message):
                        raise NonRetryableDhanError(
                            f"Dhan API rejected the request: {message}"
                        )
                    raise RuntimeError(message)
                return result.get("data")
            except NonRetryableDhanError:
                raise
            except RuntimeError as e:
                last_error = e
                if attempt < self.max_retries:
                    sleep_s = min(self.base_backoff_sec * (2 ** attempt), self.max_backoff_sec)
                    sleep_s += random.uniform(0, 0.25)
                    time.sleep(sleep_s)
                    continue
                raise RuntimeError(
                    f"Dhan SDK call '{method_name}' failed after retries. Last error: {last_error}"
                ) from last_error
            except Exception as e:
                raise RuntimeError(
                    f"Dhan SDK call '{method_name}' raised unexpected {type(e).__name__}: {e}. "
                    f"This may indicate an expired or invalid access token, or a data format issue."
                ) from e

    # ------------------------------------------------------------------
    # Data fetching
    # ------------------------------------------------------------------
    def fetch_intraday(self, from_date: str, to_date: str, interval: int,
                       config=None) -> pd.DataFrame:
        interval = int(interval)
        single_day = (str(from_date) == str(to_date))
        if single_day:
            self._purge_at_session_start(config)
            key = self._make_cache_key(interval, from_date, to_date, config)
            cached = self._get_from_cache(key, config)
            if cached is not None:
                return cached
            df = self._fetch_with_retry(
                lambda: self._fetch_intraday_raw(from_date, to_date, interval, config),
                from_date, to_date, interval, config,
            )
            self._put_cache(key, df, self._cache_trading_date(from_date, to_date), config)
            return df
        return self._fetch_with_retry(
            lambda: self._fetch_intraday_raw(from_date, to_date, interval, config),
            from_date, to_date, interval, config,
        )

    def _fetch_intraday_raw(self, from_date: str, to_date: str, interval: int,
                            config=None) -> pd.DataFrame:
        interval = int(interval)
        chunk_days = self.chunk_days_1m if interval <= 5 else self.chunk_days_1h

        replay_enabled = bool(getattr(config, "replay_enabled", False)) if config is not None else False
        if replay_enabled:
            # Replay sessions only need a handful of days. Fetching them one
            # trading day at a time keeps every request small and means a single
            # slow day cannot drop the entire warm-up/replay range.
            replay_chunk_days = max(1, int(getattr(config, "replay_chunk_days", 1) or 1))
            chunk_days = min(chunk_days, replay_chunk_days)
            chunks = self._build_trading_chunks(
                from_date, to_date, chunk_days, config, break_on_gap=True
            )
        else:
            chunks = _daterange_chunks(from_date, to_date, chunk_days)

        def fetch(a: str, b: str) -> pd.DataFrame:
            try:
                raw = self._call_sdk(
                    "intraday_minute_data",
                    security_id=str(self.security_id),
                    exchange_segment=self.exchange_segment,
                    instrument_type=self.instrument_type,
                    from_date=a,
                    to_date=b,
                    interval=interval,
                    oi=False,
                )
            except NoDataDhanError:
                return pd.DataFrame(columns=_OHLCV_COLUMNS)
            return self._to_df(raw)

        ordered, missing = self._run_parallel(fetch, chunks, config=config)
        return self._assemble_chunks(ordered, missing, interval, config)

    def fetch_daily(self, from_date: str, to_date: str, config=None) -> pd.DataFrame:
        single_day = (str(from_date) == str(to_date))
        if single_day:
            self._purge_at_session_start(config)
            key = self._make_cache_key("1d", from_date, to_date, config)
            cached = self._get_from_cache(key, config)
            if cached is not None:
                return cached
            df = self._fetch_with_retry(
                lambda: self._fetch_daily_raw(from_date, to_date, config),
                from_date, to_date, None, config,
            )
            self._put_cache(key, df, self._cache_trading_date(from_date, to_date), config)
            return df
        return self._fetch_with_retry(
            lambda: self._fetch_daily_raw(from_date, to_date, config),
            from_date, to_date, None, config,
        )

    def _fetch_daily_raw(self, from_date: str, to_date: str, config=None) -> pd.DataFrame:
        requested_from = datetime.fromisoformat(str(from_date)).date()
        requested_to = datetime.fromisoformat(str(to_date)).date()
        if requested_to < requested_from:
            return pd.DataFrame(columns=_OHLCV_COLUMNS)

        # Dhan's daily endpoint uses a non-inclusive to_date and rejects dates
        # in the future. The bar for today itself cannot be requested yet (it
        # would need tomorrow as the exclusive end date), so callers must get
        # today's daily bar from intraday data instead.
        today = ist_today()
        if requested_from >= today:
            return pd.DataFrame(columns=_OHLCV_COLUMNS)

        # Dhan's daily endpoint drops the first and/or last date of short ranges
        # (it behaves like an exclusive range). Fetch one padding day on each
        # side, then filter back to the caller's requested window. This recovers
        # the previous session for a single-day request too.
        fetch_from = (requested_from - timedelta(days=1)).isoformat()
        fetch_to = min(requested_to + timedelta(days=1), today).isoformat()
        chunks = _daterange_chunks(fetch_from, fetch_to, self.chunk_days_1d)

        def fetch(a: str, b: str) -> pd.DataFrame:
            try:
                raw = self._call_sdk(
                    "historical_daily_data",
                    security_id=str(self.security_id),
                    exchange_segment=self.exchange_segment,
                    instrument_type=self.instrument_type,
                    from_date=a,
                    to_date=b,
                    expiry_code=0,
                    oi=False,
                )
            except NoDataDhanError:
                return pd.DataFrame(columns=_OHLCV_COLUMNS)
            return self._to_df(raw)

        ordered, missing = self._run_parallel(fetch, chunks, config=config)
        df = self._assemble_chunks(ordered, missing, None, config)
        if df is None or df.empty:
            return df

        dates = pd.to_datetime(df["datetime"]).dt.date
        return df[(dates >= requested_from) & (dates <= requested_to)].reset_index(drop=True)

    def _fetch_with_retry(self, raw_fn, from_date: str, to_date: str,
                          interval: int | None, config) -> pd.DataFrame:
        df = raw_fn()
        df = validate_fetched_data(df, from_date, to_date, interval, config)

        if config is None:
            return df

        min_pct = float(getattr(config, "data_completeness_min_pct", 90.0))
        expected = _calculate_expected_bars(from_date, to_date, interval, config)
        if expected <= 0 or len(df) == 0:
            return df

        actual = len(df)
        pct_complete = (actual / expected) * 100.0
        if pct_complete >= min_pct:
            return df

        if interval is None and (expected - actual) <= 1:
            # Daily data is small: one missing session is usually a genuine
            # gap or a just-closed session, not something a second identical
            # request will fix. Avoid the extra call (and its timeout risk).
            print("  [VALIDATE] Daily data has 1 missing session -- "
                  "proceeding without retry")
            return df

        print(f"  [VALIDATE] Retrying fetch (1 retry) for {from_date} -> {to_date} "
              f"(completeness {pct_complete:.1f}%)")
        df = raw_fn()
        df = validate_fetched_data(df, from_date, to_date, interval, config)
        if len(df) > 0:
            actual2 = len(df)
            pct2 = (actual2 / expected) * 100.0
            if pct2 < min_pct:
                print(f"  [VALIDATE] Retry also incomplete: {actual2}/{expected} bars "
                      f"({pct2:.1f}%) -- proceeding with available data")
            else:
                print(f"  [VALIDATE] Retry successful: {actual2}/{expected} bars "
                      f"({pct2:.1f}%)")

        return df

    def _run_parallel(self, func, chunks: List[Tuple[str, str]],
                      config=None) -> Tuple[OrderedDict, List[int]]:
        """Fetch chunks in parallel, reassembling by chunk index (not completion order).

        Returns:
            ordered: OrderedDict mapping chunk_idx -> DataFrame for chunks that
                     completed (empty DataFrames included). Ordered by chunk index.
            missing: list of chunk indices that failed or timed out.
        """
        timeout_sec = float(getattr(config, "chunk_fetch_timeout_sec", 30.0)) if config is not None else 30.0
        missing_policy = str(getattr(config, "chunk_missing_policy", "skip") or "skip") if config is not None else "skip"
        retry_limit = int(getattr(config, "chunk_retry_count", 1)) if config is not None else 1
        retry_limit = max(0, retry_limit)

        ordered: OrderedDict = OrderedDict()
        missing: List[int] = []

        if not chunks:
            return ordered, missing

        with ThreadPoolExecutor(max_workers=self.max_concurrency) as ex:
            # fut_map keys the running future to its chunk index so results can
            # be placed in the ordered dict regardless of completion order.
            fut_map = {}
            attempt = {}
            for i, (a, b) in enumerate(chunks):
                fut_map[ex.submit(func, a, b)] = i
                attempt[i] = 0

            pending = set(fut_map.keys())
            while pending:
                finished, pending = wait(pending, timeout=timeout_sec,
                                         return_when=FIRST_COMPLETED)

                for fut in finished:
                    i = fut_map[fut]
                    a, b = chunks[i]
                    try:
                        result = fut.result()
                    except NonRetryableDhanError:
                        raise
                    except Exception as e:
                        new_fut = self._handle_chunk_failure(
                            ex, func, chunks, i, a, b, timeout_sec,
                            missing_policy, retry_limit, attempt, missing, e,
                        )
                        if new_fut is not None:
                            fut_map[new_fut] = i
                            pending.add(new_fut)
                        continue

                    ordered[i] = result
                    if result is None or getattr(result, "empty", False):
                        print(f"  WARN: Chunk {i} {a} -> {b} returned no data (possibly empty)")

                if not finished and pending:
                    # Remaining chunks exceeded timeout_sec without completing.
                    timed_out = list(pending)
                    pending = set()
                    for fut in timed_out:
                        i = fut_map[fut]
                        a, b = chunks[i]
                        fut.cancel()
                        err = TimeoutError(f"timed out after {timeout_sec}s")
                        new_fut = self._handle_chunk_failure(
                            ex, func, chunks, i, a, b, timeout_sec,
                            missing_policy, retry_limit, attempt, missing, err,
                        )
                        if new_fut is not None:
                            fut_map[new_fut] = i
                            pending.add(new_fut)

        # Ensure deterministic key ordering before return.
        return OrderedDict(sorted(ordered.items())), missing

    def _handle_chunk_failure(self, ex, func, chunks, i: int, a: str, b: str,
                              timeout_sec: float, missing_policy: str,
                              retry_limit: int, attempt: dict,
                              missing: List[int], error: Exception):
        """Apply chunk_missing_policy to a failed/timed-out chunk.

        Returns a new future when the chunk is retried, otherwise None.
        """
        if isinstance(error, NonRetryableDhanError):
            raise error

        if missing_policy == "abort":
            raise RuntimeError(
                f"Chunk {i} {a} -> {b}: {type(error).__name__}: {error}"
            ) from error

        if missing_policy == "retry" and attempt.get(i, 0) < retry_limit:
            attempt[i] = attempt.get(i, 0) + 1
            print(f"  WARN: Chunk {i} {a} -> {b}: {type(error).__name__}: {error}; "
                  f"retrying ({attempt[i]}/{retry_limit})")
            return ex.submit(func, a, b)

        missing.append(i)
        print(f"  WARN: Chunk {i} {a} -> {b} failed ({type(error).__name__}: {error}); "
              f"proceeding without it")
        return None

    def _assemble_chunks(self, ordered: OrderedDict, missing: List[int],
                         interval: int | None, config=None) -> pd.DataFrame:
        cols = ["datetime", "open", "high", "low", "close", "volume"]
        sort_after_merge = bool(getattr(config, "chunk_sort_after_merge", True)) if config is not None else True
        overlap_dedup = bool(getattr(config, "chunk_overlap_dedup", True)) if config is not None else True

        empty_idx = [i for i in ordered if ordered[i] is None or ordered[i].empty]
        if empty_idx:
            print(f"  [CHUNK] {len(empty_idx)} chunk(s) returned no data: {empty_idx}")

        if missing:
            print(f"  [CHUNK] {len(missing)} chunk(s) failed/timed out: {missing}; "
                  f"proceeding with gaps in data")

        present = [i for i in sorted(ordered.keys())
                   if ordered[i] is not None and not ordered[i].empty]
        if not present:
            return pd.DataFrame(columns=cols)

        frames = [ordered[i] for i in present]

        # ---- Overlap detection & dedup at adjacent chunk boundaries ----
        overlap_count = 0
        if len(present) > 1:
            for n in range(len(present) - 1):
                left = frames[n]
                right = frames[n + 1]
                if left.empty or right.empty:
                    continue
                left_last = left["datetime"].max()
                overlap_count += int((right["datetime"] <= left_last).sum())

        df = pd.concat(frames, ignore_index=True)

        if overlap_dedup:
            before = len(df)
            df = df.drop_duplicates(subset=["datetime"], keep="first")
            if len(df) < before:
                print(f"  [CHUNK] Deduplicated {before - len(df)} duplicate timestamp(s) "
                      f"({overlap_count} at chunk boundaries); keeping first")
        elif overlap_count:
            print(f"  [CHUNK] {overlap_count} overlapping bar(s) at chunk boundaries "
                  f"(chunk_overlap_dedup=False; not deduplicated)")

        # ---- Sort after merge (cheap insurance against out-of-order assembly) ----
        if sort_after_merge:
            if not df["datetime"].is_monotonic_increasing:
                df = df.sort_values("datetime")
                print(f"  [CHUNK] Reordered {len(df)} bars after chunk merge.")
        elif not df["datetime"].is_monotonic_increasing:
            print(f"  [CHUNK] WARNING: merged data is not monotonically increasing and "
                  f"chunk_sort_after_merge=False; indicators/backtest may be corrupted")

        df = df.reset_index(drop=True)

        # ---- Chunk boundary validation (missing chunk / gap detection) ----
        self._validate_chunk_boundaries(ordered, present, missing, empty_idx, interval)

        return df

    def _validate_chunk_boundaries(self, ordered: OrderedDict, present: List[int],
                                   missing: List[int], empty_idx: List[int],
                                   interval: int | None):
        if len(present) < 2:
            return

        absent = set(missing) | set(empty_idx)
        for n in range(len(present) - 1):
            i_prev = present[n]
            i_next = present[n + 1]
            prev_frame = ordered[i_prev].sort_values("datetime")
            next_frame = ordered[i_next].sort_values("datetime")
            if prev_frame.empty or next_frame.empty:
                continue

            gap = next_frame["datetime"].iloc[0] - prev_frame["datetime"].iloc[-1]
            skipped = i_next - i_prev - 1
            if skipped > 0:
                known = sum(1 for k in range(i_prev + 1, i_next) if k in absent)
                detail = f"; {known} chunk(s) failed/empty" if known else ""
                print(f"  [CHUNK] Missing {skipped} chunk(s) between chunk {i_prev} "
                      f"and chunk {i_next}{detail}; time gap={gap}")
            else:
                # Contiguous chunks: sanity-check that the day-boundary gap is not
                # grossly larger than a weekend/holiday break (would indicate a chunk
                # that silently returned incomplete data at its edges).
                limit = pd.Timedelta(days=10)
                if gap > limit:
                    print(f"  [CHUNK] Unexpected large boundary gap between chunk "
                          f"{i_prev} and chunk {i_next}: {gap}")

    def _validate_fetch_dates(self, config):
        start_date = config.start_date
        end_date = config.end_date
        today = datetime.now().date()
        max_window = int(getattr(config, "date_max_future_window_days",
                                BacktestConfig.date_max_future_window_days))
        auto_trim = bool(getattr(config, "date_auto_trim_future",
                                 BacktestConfig.date_auto_trim_future))
        cutoff = today + timedelta(days=max_window)

        try:
            end_dt = datetime.fromisoformat(end_date).date()
        except (ValueError, TypeError):
            print(f"  [DATE] Invalid end_date '{end_date}'. Proceeding without date guard.")
            return end_date

        if end_dt <= cutoff:
            return end_date

        if auto_trim:
            trimmed = today - timedelta(days=1)
            trimmed_str = trimmed.isoformat()
            print(
                f"  [DATE] end_date '{end_date}' is {max_window}+ days in the future "
                f"(cutoff={cutoff.isoformat()}). Auto-trimmed to yesterday: '{trimmed_str}'."
            )
            return trimmed_str

        raise ValueError(
            f"End date '{end_date}' is in the future (cutoff: {cutoff.isoformat()}). "
            f"NIFTY data is not available for future dates. "
            f"Set date_auto_trim_future=True to auto-adjust, or use a past end_date."
        )

    def fetch_data(self, config):
        end_date = self._validate_fetch_dates(config)
        tf = config.timeframe.value
        if tf == "1d":
            return self.fetch_daily(config.start_date, end_date, config=config)
        if tf == "1h":
            return self.fetch_intraday(config.start_date, end_date, 60, config=config)
        if tf == "4h":
            base = self.fetch_intraday(config.start_date, end_date, 60, config=config)
            return self._resample(base, "4h")
        if tf.endswith("min"):
            mins = int(tf.replace("min", ""))
            if mins in (1, 5, 15, 25, 60):
                return self.fetch_intraday(config.start_date, end_date, mins, config=config)
            base = self.fetch_intraday(config.start_date, end_date, 1, config=config)
            return self._resample(base, f"{mins}min")
        raise ValueError(f"Unsupported timeframe: {tf}")

    # ------------------------------------------------------------------
    # Order management
    # ------------------------------------------------------------------
    def place_order(self, transaction_type: str, quantity: int, order_type: str,
                    price: float = None, trigger_price: float = None,
                    product_type: str = "INTRADAY", validity: str = "DAY") -> Dict[str, Any]:
        return self._call_sdk(
            "place_order",
            security_id=str(self.security_id),
            exchange_segment=self.exchange_segment,
            transaction_type=transaction_type,
            quantity=quantity,
            order_type=order_type,
            product_type=product_type,
            price=price or 0,
            trigger_price=trigger_price or 0,
            validity=validity,
        )

    def modify_order(self, order_id: str, quantity: int = None, price: float = None,
                     trigger_price: float = None, order_type: str = None) -> Dict[str, Any]:
        return self._call_sdk(
            "modify_order",
            order_id=order_id,
            order_type=order_type or "LIMIT",
            leg_name="ENTRY_LEG",
            quantity=quantity or 0,
            price=price or 0,
            trigger_price=trigger_price or 0,
            disclosed_quantity=0,
            validity="DAY",
        )

    def cancel_order(self, order_id: str) -> Dict[str, Any]:
        return self._call_sdk("cancel_order", order_id=order_id)

    def get_order_status(self, order_id: str) -> Dict[str, Any]:
        return self._call_sdk("get_order_by_id", order_id=order_id)

    def get_positions(self) -> list:
        return self._call_sdk("get_positions")

    def get_trade_history(self, from_date: str = None, to_date: str = None) -> list:
        if from_date and to_date:
            return self._call_sdk("get_trade_history", from_date=from_date, to_date=to_date)
        return self._call_sdk("get_trade_book")

    # ------------------------------------------------------------------
    # Data transformation
    # ------------------------------------------------------------------
    def _to_df(self, raw: Dict[str, Any]) -> pd.DataFrame:
        if raw is None or not isinstance(raw, dict):
            raise ValueError(f"Dhan response is None or not a dict (raw={type(raw).__name__}). "
                             f"Possible auth token expiry or API failure.")
        for k in ["open", "high", "low", "close", "volume", "timestamp"]:
            if k not in raw:
                raise ValueError(f"Dhan response missing {k}: {raw}")

        ts_series = pd.Series(raw["timestamp"])

        with self._epoch_lock:
            if not self._epoch_detected:
                self._epoch_is_utc = detect_epoch_type(ts_series, autodetect=True)
                self._epoch_detected = True
                epoch_type = "UTC" if self._epoch_is_utc else "IST"
                print(f"  [EPOCH] Detected {epoch_type} epoch timestamps from Dhan API")

        if self._epoch_is_utc:
            dt = pd.to_datetime(ts_series, unit="s", utc=True)
            dt = dt.dt.tz_convert(IST_TZ_NAME)
            dt = dt.dt.tz_convert(IST)
        else:
            dt = pd.to_datetime(ts_series, unit="s")
            dt = dt.dt.tz_localize(IST)

        df = pd.DataFrame({
            "datetime": dt,
            "open": raw["open"],
            "high": raw["high"],
            "low": raw["low"],
            "close": raw["close"],
            "volume": raw["volume"],
        })
        # Keep rows where only volume is missing so the volume-quality pass can
        # distinguish volume=NaN (missing field) from volume=0 (anomaly).
        df = df.dropna(subset=["datetime", "open", "high", "low", "close"])
        return df.sort_values("datetime").reset_index(drop=True)

    def _resample(self, df: pd.DataFrame, rule: str) -> pd.DataFrame:
        if df is None or df.empty:
            return df if df is not None else pd.DataFrame()
        if not pd.api.types.is_datetime64_any_dtype(df["datetime"]):
            df = df.copy()
            df["datetime"] = pd.to_datetime(df["datetime"])
        return (
            df.set_index("datetime")
            .resample(rule, closed="right", label="right")
            .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
            .dropna()
            .reset_index()
        )
