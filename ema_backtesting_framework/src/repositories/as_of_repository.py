"""Repository wrapper that exposes historical data only up to a simulated now.

Used by Live Scanner replay. The wrapped :class:`DhanRepository` is queried
once per range; every subsequent call is sliced at ``config.replay_now`` so the
optimizer never sees a bar that had not closed yet at that simulated time.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Dict, Optional, Tuple

import pandas as pd

from src.services.ist_timezone import IST, SESSION_CLOSE, get_special_session
from src.services.replay_clock import parse_clock_time


class AsOfHistoricalRepository:
    """Duck-types the DhanRepository methods used by TimeframeOptimizer."""

    def __init__(self, historical, config=None):
        self._historical = historical
        self._config = config
        self._intraday_cache: Dict[Tuple[str, str, int], pd.DataFrame] = {}
        self._daily_cache: Dict[Tuple[str, str], pd.DataFrame] = {}

    def configure(self, config) -> None:
        self._config = config

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def fetch_intraday(self, from_date: str, to_date: str, interval: int,
                       config=None) -> pd.DataFrame:
        cfg = config or self._config
        interval = int(interval)
        fetch_from = str(from_date)
        key = (fetch_from, str(to_date), 1)
        base = self._intraday_cache.get(key)
        if base is None:
            base = self._historical.fetch_intraday(fetch_from, to_date, 1, config=cfg)
            if base is None:
                base = pd.DataFrame()
            self._intraday_cache[key] = base.copy()

        sliced = self._slice_1m(base, cfg)
        if interval == 1 or sliced.empty:
            return sliced
        resampled = self._resample(sliced, f"{interval}min")
        as_of = self._as_of(cfg)
        if as_of is not None and not resampled.empty:
            # With label="right" the last bucket can be labelled in the future
            # while still incomplete. Never expose it: a right-labelled bucket
            # only completes one minute after its label (final 1m component).
            resampled = resampled[
                resampled["datetime"] + pd.Timedelta(minutes=1) <= as_of
            ]
        return resampled.reset_index(drop=True)

    def fetch_daily(self, from_date: str, to_date: str, config=None) -> pd.DataFrame:
        cfg = config or self._config
        end = self._daily_cutoff(to_date, cfg)
        if end is None or str(from_date) > str(end):
            return pd.DataFrame(columns=["datetime", "open", "high", "low", "close", "volume"])

        # 1d needs at least ~30 daily bars; the scanner's 5-day window is not
        # enough. Widen only the daily cache/fetch, never the 1m/2m... windows.
        start = self._tf_warmup_start(cfg, "1d")
        key = (start, str(end))
        cached = self._daily_cache.get(key)
        if cached is None:
            cached = self._historical.fetch_daily(start, end, config=cfg)
            if cached is None:
                cached = pd.DataFrame()
            self._daily_cache[key] = cached.copy()
        return cached.copy()

    def fetch_data(self, config):
        end_date = config.end_date
        tf = config.timeframe.value
        start_date = self._tf_warmup_start(config, tf)
        if tf == "1d":
            return self.fetch_daily(start_date, end_date, config=config)
        if tf == "1h":
            return self.fetch_intraday(start_date, end_date, 60, config=config)
        if tf == "4h":
            base = self.fetch_intraday(start_date, end_date, 60, config=config)
            resampled = self._resample(base, "4h")
            as_of = self._as_of(config)
            if as_of is not None and not resampled.empty:
                # Right-labelled 4h bucket completes one minute after its label.
                resampled = resampled[
                    resampled["datetime"] + pd.Timedelta(minutes=1) <= as_of
                ]
            return resampled.reset_index(drop=True)
        if tf.endswith("min"):
            mins = int(tf.replace("min", ""))
            return self.fetch_intraday(start_date, end_date, mins, config=config)
        raise ValueError(f"Unsupported timeframe: {tf}")

    def _tf_warmup_start(self, config, tf: str) -> str:
        """Give 1d enough history without widening the intraday fetch window.

        Scanner replay defaults to 5 days of warm-up, which is enough for
        1m-30m but leaves 1d below the backtester's minimum bar count. Widening
        the 1m window for 1h/4h would require 20+ REST chunks and hits Dhan's
        rate limits, so those timeframes keep the normal 5-day window.
        """
        base_start = date.fromisoformat(str(config.start_date))
        replay_date = self._replay_date(config) or base_start
        extra_days = {"1d": 60}.get(tf, 0)
        if extra_days:
            widened = replay_date - timedelta(days=extra_days)
            return min(base_start, widened).isoformat()
        return str(config.start_date)

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------
    def _replay_date(self, cfg) -> Optional[date]:
        raw = str(getattr(cfg, "replay_date", "") or "").strip() if cfg is not None else ""
        if not raw:
            return None
        try:
            return date.fromisoformat(raw)
        except (TypeError, ValueError):
            return None

    def _as_of(self, cfg) -> Optional[datetime]:
        if cfg is None:
            return None
        value = getattr(cfg, "replay_now", None)
        if value is None:
            return None
        ts = value if isinstance(value, datetime) else pd.Timestamp(value).to_pydatetime()
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=IST)
        return ts.astimezone(IST)

    def _slice_1m(self, df: pd.DataFrame, cfg) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame() if df is None else df.copy()
        out = df.copy()
        out["datetime"] = pd.to_datetime(out["datetime"])
        try:
            if out["datetime"].dt.tz is None:
                out["datetime"] = out["datetime"].dt.tz_localize(IST)
            else:
                out["datetime"] = out["datetime"].dt.tz_convert(IST)
        except (AttributeError, TypeError):
            out["datetime"] = out["datetime"].apply(
                lambda v: pd.Timestamp(v).tz_localize(IST)
                if pd.Timestamp(v).tzinfo is None
                else pd.Timestamp(v).tz_convert(IST)
            )

        as_of = self._as_of(cfg)
        if as_of is not None:
            bar_end = out["datetime"] + pd.Timedelta(minutes=1)
            out = out[bar_end <= as_of]
        return out.sort_values("datetime").reset_index(drop=True)

    def _daily_cutoff(self, to_date: str, cfg) -> Optional[str]:
        replay_date = self._replay_date(cfg)
        if replay_date is None:
            return str(to_date)
        as_of = self._as_of(cfg)
        close_t = SESSION_CLOSE
        special = get_special_session(replay_date)
        if special is not None:
            close_t = special[1]
        elif cfg is not None:
            close_t = parse_clock_time(
                getattr(cfg, "session_close_time", "15:30"), SESSION_CLOSE
            )
        close_dt = datetime.combine(replay_date, close_t).replace(tzinfo=IST)
        cutoff_date = replay_date if as_of is not None and as_of >= close_dt else replay_date - timedelta(days=1)
        requested = date.fromisoformat(str(to_date))
        return min(requested, cutoff_date).isoformat()

    def _resample(self, df: pd.DataFrame, rule: str) -> pd.DataFrame:
        if df is None or df.empty:
            return df if df is not None else pd.DataFrame()
        if not pd.api.types.is_datetime64_any_dtype(df["datetime"]):
            df = df.copy()
            df["datetime"] = pd.to_datetime(df["datetime"])
        return (
            df.set_index("datetime")
            .resample(rule, closed="right", label="right")
            .agg({"open": "first", "high": "max", "low": "min",
                  "close": "last", "volume": "sum"})
            .dropna()
            .reset_index()
        )
