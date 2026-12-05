"""
Unit tests for the date-aware repository cache.

Covers:
  - date-aware vs non-date-aware cache keys
  - session-boundary purge
  - max-age staleness
  - session-end expiry
  - contamination check (bars from a different trading date)
"""
import numpy as np
import os
import pandas as pd
import pytest
import sys
from datetime import date, datetime, timedelta
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.repositories.repository_cache import CacheEntry, RepositoryCache
from src.services.ist_timezone import ist_now

TZ = "Asia/Kolkata"


def _cfg(**overrides):
    defaults = {
        "cache_max_age_minutes": 5,
        "cache_contamination_check": True,
        "cache_purge_at_session_start": True,
        "cache_date_aware_keys": True,
        "session_close_time": "15:30",
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _df_for(days, tz=TZ):
    times = pd.date_range(f"{days[0]} 09:15", periods=len(days), freq="1D", tz=tz)
    return pd.DataFrame({
        "datetime": times,
        "open": [1.0] * len(days),
        "high": [1.5] * len(days),
        "low": [0.5] * len(days),
        "close": [1.0] * len(days),
        "volume": [1000] * len(days),
    })


class TestKeyGeneration:
    def test_date_aware_key(self):
        assert RepositoryCache.make_key("13", 1, date(2024, 1, 15)) == "13:1:2024-01-15"

    def test_non_date_aware_key(self):
        assert RepositoryCache.make_key("13", 1, date(2024, 1, 15), date_aware=False) == "13:1"

    def test_different_dates_different_keys(self):
        k1 = RepositoryCache.make_key("13", 5, date(2024, 1, 15))
        k2 = RepositoryCache.make_key("13", 5, date(2024, 1, 16))
        assert k1 != k2


class TestSessionPurge:
    def test_first_call_sets_baseline(self):
        c = RepositoryCache()
        assert c.purge_if_new_session(date(2024, 1, 15)) is False

    def test_new_session_purges(self):
        c = RepositoryCache()
        c.purge_if_new_session(date(2024, 1, 15))
        c.put("k", CacheEntry(_df_for(["2024-01-15"]), ist_now(),
                              ist_now() + timedelta(hours=1), date(2024, 1, 15)))
        assert c.size() == 1
        assert c.purge_if_new_session(date(2024, 1, 16)) is True
        assert c.size() == 0

    def test_same_session_no_purge(self):
        c = RepositoryCache()
        c.purge_if_new_session(date(2024, 1, 15))
        c.put("k", CacheEntry(_df_for(["2024-01-15"]), ist_now(),
                              ist_now() + timedelta(hours=1), date(2024, 1, 15)))
        assert c.purge_if_new_session(date(2024, 1, 15)) is False
        assert c.size() == 1

    def test_purge_disabled(self):
        c = RepositoryCache()
        c.purge_if_new_session(date(2024, 1, 15))
        c.put("k", CacheEntry(_df_for(["2024-01-15"]), ist_now(),
                              ist_now() + timedelta(hours=1), date(2024, 1, 15)))
        assert c.purge_if_new_session(date(2024, 1, 16), enabled=False) is False
        assert c.size() == 1


class TestMaxAge:
    def test_fresh_entry_returned(self):
        c = RepositoryCache()
        now = ist_now()
        df = _df_for(["2024-01-15"])
        c.put("k", CacheEntry(df, now, now + timedelta(hours=1), date(2024, 1, 15)))
        assert c.get("k", now + timedelta(minutes=1), _cfg()) is df

    def test_stale_entry_refetched(self, capsys):
        c = RepositoryCache()
        now = ist_now()
        df = _df_for(["2024-01-15"])
        c.put("k", CacheEntry(df, now - timedelta(minutes=10),
                              now + timedelta(hours=1), date(2024, 1, 15)))
        assert c.get("k", now, _cfg()) is None
        assert "Stale cache" in capsys.readouterr().out
        assert c.size() == 0


class TestExpiry:
    def test_expired_entry_refetched(self, capsys):
        c = RepositoryCache()
        now = ist_now()
        df = _df_for(["2024-01-15"])
        c.put("k", CacheEntry(df, now, now - timedelta(minutes=1), date(2024, 1, 15)))
        assert c.get("k", now, _cfg()) is None
        assert "expired" in capsys.readouterr().out

    def test_expires_at_session_end_plus_5(self):
        now = ist_now().replace(hour=10, minute=0, second=0, microsecond=0)
        cfg = _cfg(session_close_time="15:30")
        expires = RepositoryCache.entry_expires_at(now, cfg)
        assert expires.hour == 15
        assert expires.minute == 35


class TestContamination:
    def test_mixed_dates_rejected(self, capsys):
        c = RepositoryCache()
        now = ist_now()
        df = _df_for(["2024-01-14", "2024-01-15"])  # contains a non-target date
        c.put("k", CacheEntry(df, now, now + timedelta(hours=1), date(2024, 1, 15)))
        assert c.get("k", now, _cfg()) is None
        assert "contaminated" in capsys.readouterr().out

    def test_single_date_accepted(self):
        c = RepositoryCache()
        now = ist_now()
        df = _df_for(["2024-01-15"])
        c.put("k", CacheEntry(df, now, now + timedelta(hours=1), date(2024, 1, 15)))
        assert c.get("k", now, _cfg()) is df

    def test_contamination_check_disabled(self):
        c = RepositoryCache()
        now = ist_now()
        df = _df_for(["2024-01-14", "2024-01-15"])
        c.put("k", CacheEntry(df, now, now + timedelta(hours=1), date(2024, 1, 15)))
        assert c.get("k", now, _cfg(cache_contamination_check=False)) is df

    def test_empty_df_rejected(self):
        c = RepositoryCache()
        now = ist_now()
        c.put("k", CacheEntry(pd.DataFrame(columns=["datetime"]), now,
                              now + timedelta(hours=1), date(2024, 1, 15)))
        assert c.get("k", now, _cfg()) is None
