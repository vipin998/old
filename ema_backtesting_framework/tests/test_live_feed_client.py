"""Unit tests for live tick normalization (no network / WebSocket)."""

import os
import sys
from types import SimpleNamespace

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.repositories.live_feed_client import LiveFeedClient
from src.services.ist_timezone import IST


def _client(monkeypatch, feed_mode="quote", exchange_segment="IDX_I"):
    monkeypatch.setattr(
        "src.repositories.live_feed_client.Config.load",
        staticmethod(lambda: SimpleNamespace(
            client_id="123",
            access_token="token",
            security_id="13",
            exchange_segment=exchange_segment,
            instrument_type="INDEX",
        )),
    )
    return LiveFeedClient(SimpleNamespace(live_feed_feed_mode=feed_mode))


def test_quote_tick_normalization(monkeypatch):
    fixed_recv = pd.Timestamp("2026-11-10 09:15:10").tz_localize(IST)
    monkeypatch.setattr(
        "src.repositories.live_feed_client.ist_now", lambda: fixed_recv.to_pydatetime()
    )
    client = _client(monkeypatch)
    tick = client._normalize({
        "type": "Quote Data",
        "security_id": 13,
        "LTP": "22500.50",
        "LTQ": 75,
        "LTT": "09:15:05",
        "volume": 123456,
        "open": "22400.00",
        "high": "22550.00",
        "low": "22390.00",
        "close": "22410.00",
    })

    assert tick is not None
    assert tick.ltp == 22500.5
    assert tick.volume_cum == 123456
    assert tick.ltq == 75
    assert tick.packet_type == "Quote Data"
    assert tick.exchange_ts == pd.Timestamp("2026-11-10 09:15:05").tz_localize(IST)
    assert tick.recv_ts_ist == fixed_recv


def test_utc_exchange_ts_is_converted_to_ist(monkeypatch):
    """DhanHQ may render LTT in UTC (e.g. 04:07:01 for a 09:37 IST tick)."""
    fixed_recv = pd.Timestamp("2026-11-23 09:37:06").tz_localize(IST)
    monkeypatch.setattr(
        "src.repositories.live_feed_client.ist_now", lambda: fixed_recv.to_pydatetime()
    )
    client = _client(monkeypatch)
    tick = client._normalize({
        "type": "Quote Data",
        "security_id": 13,
        "LTP": "25644.20",
        "LTQ": 75,
        "LTT": "04:07:01",
        "volume": 0,
        "open": "25929.15",
        "high": "25992.60",
        "low": "25567.30",
        "close": "25800.60",
    })

    assert tick is not None
    assert tick.exchange_ts == pd.Timestamp("2026-11-23 09:37:01").tz_localize(IST)
    assert abs((tick.recv_ts_ist - tick.exchange_ts).total_seconds()) < 10


def test_parse_exchange_ts_prefers_nearest_interpretation():
    recv = pd.Timestamp("2026-11-23 09:37:06").tz_localize(IST)

    assert LiveFeedClient._parse_exchange_ts("04:07:01", recv) == (
        pd.Timestamp("2026-11-23 09:37:01").tz_localize(IST)
    )
    assert LiveFeedClient._parse_exchange_ts("09:37:01", recv) == (
        pd.Timestamp("2026-11-23 09:37:01").tz_localize(IST)
    )


def test_parse_exchange_ts_falls_back_when_ltt_is_stale():
    recv = pd.Timestamp("2026-11-23 09:37:06").tz_localize(IST)
    assert LiveFeedClient._parse_exchange_ts("23:59:59", recv) == recv
    assert LiveFeedClient._parse_exchange_ts("", recv) == recv


def test_ignores_other_security_and_status(monkeypatch):
    client = _client(monkeypatch)
    assert client._normalize("Markets Open") is None
    assert client._normalize({"type": "Quote Data", "security_id": 99, "LTP": "1"}) is None


def test_full_mode_downgrades_to_quote_for_index(monkeypatch):
    client = _client(monkeypatch, feed_mode="full")
    assert client.feed_mode == "quote"
    assert client.REQUEST_CODES[client.feed_mode] == 17


def test_full_mode_kept_for_equity(monkeypatch):
    client = _client(monkeypatch, feed_mode="full", exchange_segment="NSE_EQ")
    assert client.feed_mode == "full"
    assert client.REQUEST_CODES[client.feed_mode] == 21


def test_ticker_has_no_volume(monkeypatch):
    fixed_recv = pd.Timestamp("2026-11-10 09:16:00").tz_localize(IST)
    monkeypatch.setattr(
        "src.repositories.live_feed_client.ist_now", lambda: fixed_recv.to_pydatetime()
    )
    client = _client(monkeypatch)
    tick = client._normalize({
        "type": "Ticker Data",
        "security_id": 13,
        "LTP": "22501.00",
        "LTT": "09:16:00",
    })
    assert tick is not None
    assert tick.volume_cum is None
    assert tick.ltq is None
