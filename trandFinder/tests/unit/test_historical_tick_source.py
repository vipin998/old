"""Unit tests for HistoricalTickSource (transport swap for replay)."""

from __future__ import annotations

import pandas as pd
import pytest

from trading_engine.market_data.feed_client import LiveTick
from trading_engine.market_data.historical_tick_source import (
    HistoricalTickSource,
)


def _rows(start="2026-12-24 09:15:30+05:30", n=6, step_sec=10, price=100.0):
    out = []
    base = pd.Timestamp(start)
    for i in range(n):
        ts = (base + pd.Timedelta(seconds=step_sec * i)).isoformat()
        out.append({
            "recv_ts_ist": ts,
            "exchange_ts": ts,
            "ltp": price + i,
            "volume_cum": 0.0,
            "packet_type": "Quote Data",
        })
    return out


def _write_ticks(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False)


def test_drain_one_minute_chunks(tmp_path):
    p = tmp_path / "t.csv"
    # 09:15:30..09:17:20 -> minutes hold 3 / 6 / 3 ticks
    _write_ticks(p, _rows(n=12, step_sec=10))
    src = HistoricalTickSource(str(p), speed=0)
    assert src.speed == 0.0  # zero must not be swallowed (instant replay)
    src.start()
    first = src.drain()
    assert len(first) == 3          # 09:15:30..09:15:50
    assert src.running is True
    second = src.drain()
    assert len(second) == 6         # 09:16:00..09:16:50
    third = src.drain()
    assert len(third) == 3          # 09:17:00..09:17:20
    # next simulated minute has no ticks -> empty drain, still running
    assert src.drain() == []
    assert src.running is True


def test_exhausts_at_end_time(tmp_path):
    p = tmp_path / "t.csv"
    _write_ticks(p, _rows(n=3, step_sec=10))
    src = HistoricalTickSource(str(p), speed=0, end_time="09:16")
    src.start()
    drains = 0
    while src.running:
        src.drain()
        drains += 1
        assert drains < 100
    assert src.running is False
    assert src.fatal_error is None


def test_missing_columns_raises(tmp_path):
    p = tmp_path / "t.csv"
    pd.DataFrame([{"ltp": 1.0}]).to_csv(p, index=False)
    with pytest.raises(ValueError):
        HistoricalTickSource(str(p), speed=0)


def test_nan_ltp_skipped(tmp_path):
    rows = _rows(n=3, step_sec=10)
    rows[1]["ltp"] = float("nan")
    p = tmp_path / "t.csv"
    _write_ticks(p, rows)
    src = HistoricalTickSource(str(p), speed=0)
    src.start()
    ticks = src.drain()
    assert len(ticks) == 2
    assert all(t.ltp == t.ltp for t in ticks)


def test_out_of_order_re_sorted(tmp_path):
    rows = _rows(n=4, step_sec=10)
    shuffled = [rows[0], rows[2], rows[1], rows[3]]
    p = tmp_path / "t.csv"
    _write_ticks(p, shuffled)
    src = HistoricalTickSource(str(p), speed=0)
    src.start()
    ticks = src.drain()
    ltps = [t.ltp for t in ticks]
    assert ltps == sorted(ltps)


def test_tick_shape_matches_live_client():
    row = _rows(n=1, step_sec=10)[0]
    series = pd.Series({
        "recv_ts_ist": row["recv_ts_ist"],
        "exchange_ts": row["exchange_ts"],
        "volume_cum": 0.0,
        "packet_type": "Quote Data",
        "_ltp": 100.0,
    })
    tick = HistoricalTickSource._make_tick(
        series, pd.Timestamp(row["exchange_ts"]).to_pydatetime()
    )
    assert isinstance(tick, LiveTick)
    assert tick.ltp == 100.0
    assert tick.packet_type == "Quote Data"
    assert tick.ltq is None


def test_speed_positive_paces(tmp_path):
    """speed > 0 sleeps per simulated minute; the drain result is unchanged."""
    p = tmp_path / "t.csv"
    _write_ticks(p, _rows(n=3, step_sec=10))
    src = HistoricalTickSource(str(p), speed=600.0, end_time="09:16")
    src.start()
    ticks = src.drain()
    assert len(ticks) == 3


def test_raises_when_no_ticks_after_start(tmp_path):
    p = tmp_path / "t.csv"
    _write_ticks(p, _rows(n=3, step_sec=10))  # 09:15:30..
    with pytest.raises(ValueError, match="no ticks at/after"):
        HistoricalTickSource(str(p), speed=0, start_time="10:00")


def test_raises_when_window_is_before_all_ticks(tmp_path):
    p = tmp_path / "t.csv"
    _write_ticks(p, _rows(n=3, step_sec=10))  # 09:15:30..
    with pytest.raises(ValueError, match="no ticks inside the replay window"):
        HistoricalTickSource(str(p), speed=0, end_time="09:15")


def test_advances_injected_clock_with_simulated_time(tmp_path):
    """The replay clock must track simulated time, not stay frozen at the
    session start (frozen clocks made every per-scan preset_comparison file
    overwrite the previous one because all filenames shared one timestamp)."""
    from trading_engine.utils.clock import ReplayClock

    p = tmp_path / "t.csv"
    _write_ticks(p, _rows(n=6, step_sec=10))  # 09:15:30..09:16:20
    clock = ReplayClock("2026-12-24", start_time="09:15", speed=0.0)
    src = HistoricalTickSource(str(p), speed=0, clock=clock)
    assert clock.now() == pd.Timestamp("2026-12-24 09:15:00+05:30")
    src.start()

    first = src.drain()  # 09:15 minute -> clock reaches 09:16:00
    assert len(first) == 3
    assert clock.now() == pd.Timestamp("2026-12-24 09:16:00+05:30")

    second = src.drain()  # 09:16 minute -> clock reaches 09:17:00
    assert len(second) == 3
    assert clock.now() == pd.Timestamp("2026-12-24 09:17:00+05:30")

    # Empty minutes still advance the clock (simulated time keeps flowing).
    empty = src.drain()  # 09:17 has no ticks
    assert empty == []
    assert clock.now() == pd.Timestamp("2026-12-24 09:18:00+05:30")


def test_no_clock_stays_backward_compatible(tmp_path):
    """Sources built without a clock (tests, direct use) behave as before."""
    p = tmp_path / "t.csv"
    _write_ticks(p, _rows(n=3, step_sec=10))
    src = HistoricalTickSource(str(p), speed=0)
    src.start()
    assert len(src.drain()) == 3
