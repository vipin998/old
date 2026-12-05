"""Daily fetch window and DH-907 handling.

Dhan's daily endpoint is non-inclusive at the end and rejects dates in the
future. These tests pin the padding/clamping behaviour so a request for today
never sends tomorrow as ``to_date`` (the source of DH-907 warnings).
"""

import os
import sys
import threading
from datetime import date

import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.repositories import dhan_repository
from src.repositories.dhan_repository import DhanRepository, NoDataDhanError
from src.services.ist_timezone import IST


DATES = [str(d.date()) for d in pd.date_range("2026-11-18", "2026-11-23", freq="1D")]


def _raw_daily(dates):
    stamps = [
        int(pd.Timestamp(f"{d} 00:00", tz=IST).timestamp())
        for d in dates
    ]
    n = len(dates)
    return {
        "timestamp": stamps,
        "open": [100.0] * n,
        "high": [101.0] * n,
        "low": [99.0] * n,
        "close": [100.5] * n,
        "volume": [1000.0] * n,
    }


def _make_repo(calls):
    repo = object.__new__(DhanRepository)
    repo.security_id = "13"
    repo.exchange_segment = "NSE_EQ"
    repo.instrument_type = "INDEX"
    repo.chunk_days_1d = 365
    repo.max_concurrency = 1
    repo._epoch_is_utc = True
    repo._epoch_detected = True
    repo._epoch_lock = threading.Lock()

    def fake_call_sdk(method_name, **kwargs):
        calls.append((kwargs["from_date"], kwargs["to_date"]))
        # Dhan's daily to_date is non-inclusive.
        selected = [d for d in DATES if kwargs["from_date"] <= d < kwargs["to_date"]]
        return _raw_daily(selected)

    repo._call_sdk = fake_call_sdk
    return repo


@pytest.fixture(autouse=True)
def _fixed_today(monkeypatch):
    monkeypatch.setattr(dhan_repository, "ist_today", lambda: date(2026, 11, 23))


def test_request_ending_today_never_sends_tomorrow():
    calls = []
    repo = _make_repo(calls)

    df = repo._fetch_daily_raw("2026-11-20", "2026-11-23")

    assert calls == [("2026-11-19", "2026-11-23")]
    assert not df.empty
    assert df["datetime"].dt.date.max() == date(2026, 11, 22)


def test_single_day_before_today_is_padded_on_both_sides():
    calls = []
    repo = _make_repo(calls)

    df = repo._fetch_daily_raw("2026-11-20", "2026-11-20")

    assert calls == [("2026-11-19", "2026-11-21")]
    assert df["datetime"].dt.date.tolist() == [date(2026, 11, 20)]


def test_today_only_request_skips_api_and_returns_empty():
    calls = []
    repo = _make_repo(calls)

    df = repo._fetch_daily_raw("2026-11-23", "2026-11-23")

    assert calls == []
    assert df.empty


def test_future_request_skips_api_and_returns_empty():
    calls = []
    repo = _make_repo(calls)

    df = repo._fetch_daily_raw("2026-11-24", "2026-11-25")

    assert calls == []
    assert df.empty


def test_dh907_returns_empty_chunk_instead_of_retrying():
    repo = object.__new__(DhanRepository)
    repo.security_id = "13"
    repo.exchange_segment = "NSE_EQ"
    repo.instrument_type = "INDEX"
    repo.chunk_days_1d = 365
    repo.max_concurrency = 1
    repo._epoch_is_utc = True
    repo._epoch_detected = True
    repo._epoch_lock = threading.Lock()

    def no_data(method_name, **kwargs):
        raise NoDataDhanError("Dhan has no data for the request: DH-907")

    repo._call_sdk = no_data

    df = repo._fetch_daily_raw("2026-11-20", "2026-11-21")

    assert df.empty
    assert list(df.columns) == ["datetime", "open", "high", "low", "close", "volume"]


def test_call_sdk_does_not_retry_dh907():
    class FakeDhan:
        def __init__(self):
            self.calls = 0

        def historical_daily_data(self, **kwargs):
            self.calls += 1
            return {
                "status": "failure",
                "remarks": {
                    "error_code": "DH-907",
                    "error_type": "Data_Error",
                    "error_message": "no data present",
                },
            }

    class FakeLimiter:
        def wait(self):
            return None

    repo = object.__new__(DhanRepository)
    repo._dhan = FakeDhan()
    repo._limiter = FakeLimiter()
    repo.max_retries = 5
    repo.base_backoff_sec = 0.0
    repo.max_backoff_sec = 0.0

    with pytest.raises(NoDataDhanError):
        repo._call_sdk(
            "historical_daily_data",
            security_id="13",
            exchange_segment="NSE_EQ",
            instrument_type="INDEX",
            from_date="2026-11-20",
            to_date="2026-11-21",
            expiry_code=0,
            oi=False,
        )

    assert repo._dhan.calls == 1
