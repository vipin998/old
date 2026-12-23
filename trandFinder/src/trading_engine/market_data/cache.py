"""Date-aware, thread-safe cache for market data.

Prevents the live engine from serving stale data from a previous trading day
by:

1. Including the trading date in cache keys (``security_id:tf:date``).
2. Purging all entries when a new trading session is detected.
3. Expiring each entry at ``session_end + 5 minutes``.
4. Enforcing a maximum age (default 5 minutes) on every read.
5. Rejecting entries whose bars do not belong to the requested trading date
   (contamination check).
"""

import pandas as pd
import threading
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from trading_engine.utils.timezone import parse_session_time


@dataclass
class CacheEntry:
    df: pd.DataFrame
    created_at: datetime
    expires_at: datetime
    trading_date: date


class RepositoryCache:
    """Thread-safe cache keyed by (security_id, timeframe, trading_date)."""

    def __init__(self):
        self._entries = {}
        self._lock = threading.Lock()
        self._last_session_date = None

    # ------------------------------------------------------------------
    # key generation
    # ------------------------------------------------------------------
    @staticmethod
    def make_key(security_id, interval, trading_date, date_aware=True) -> str:
        """Build a cache key. With date_aware, the trading date is part of the
        key so yesterday's entry can never be returned for today's request."""
        if date_aware:
            return f"{security_id}:{interval}:{trading_date}"
        return f"{security_id}:{interval}"

    # ------------------------------------------------------------------
    # session-boundary purge
    # ------------------------------------------------------------------
    def purge_if_new_session(self, trading_date: date, enabled: bool = True) -> bool:
        """Purge all entries when the trading date changes (new session).

        Returns True if a purge was performed.
        """
        if not enabled:
            return False
        with self._lock:
            if self._last_session_date is None:
                self._last_session_date = trading_date
                return False
            if trading_date != self._last_session_date:
                self._entries.clear()
                self._last_session_date = trading_date
                return True
        return False

    def purge(self) -> None:
        with self._lock:
            self._entries.clear()

    # ------------------------------------------------------------------
    # expiry
    # ------------------------------------------------------------------
    @staticmethod
    def entry_expires_at(now: datetime, config) -> datetime:
        """Return session_end + 5 minutes for the given ``now`` (IST-aware)."""
        close = parse_session_time(getattr(config, "session_close_time", "15:30"), "15:30")
        session_end = now.replace(hour=close.hour, minute=close.minute,
                                  second=0, microsecond=0)
        return session_end + timedelta(minutes=5)

    # ------------------------------------------------------------------
    # get / put
    # ------------------------------------------------------------------
    def get(self, key, now: datetime, config):
        """Return the cached DataFrame for ``key``, or None on miss/stale."""
        max_age_min = float(getattr(config, "cache_max_age_minutes", 5) or 5)
        check_contamination = bool(getattr(config, "cache_contamination_check", True))

        with self._lock:
            entry = self._entries.get(key)
        if entry is None:
            return None

        age_min = (now - entry.created_at).total_seconds() / 60.0
        if age_min >= max_age_min:
            self._remove(key)
            print(f"  [CACHE] Stale cache: data is {age_min:.1f} minutes old. Refetching.")
            return None

        if now > entry.expires_at:
            self._remove(key)
            print("  [CACHE] Cache entry expired (session end). Refetching.")
            return None

        if check_contamination and not self._is_clean(entry):
            self._remove(key)
            print("  [CACHE] Cache contaminated with non-current-date bars. Refetching.")
            return None

        return entry.df

    def put(self, key, entry: CacheEntry) -> None:
        with self._lock:
            self._entries[key] = entry

    def size(self) -> int:
        with self._lock:
            return len(self._entries)

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------
    def _remove(self, key) -> None:
        with self._lock:
            self._entries.pop(key, None)

    @staticmethod
    def _is_clean(entry: CacheEntry) -> bool:
        """True when every bar in the cached DataFrame belongs to the requested
        trading date (``entry.trading_date``)."""
        df = entry.df
        if df is None or getattr(df, "empty", True):
            return False
        if "datetime" not in getattr(df, "columns", []):
            return True  # cannot verify; allow
        dti = pd.to_datetime(df["datetime"], errors="coerce")
        return bool((dti.dt.date == entry.trading_date).all())
