"""Integration: the historical tick source drives the SAME live flow
(driver -> builder -> store) and produces the same 1m bars the live feed
would. No strategy code is exercised here; this pins the transport swap."""

from __future__ import annotations

import pandas as pd
import pytest

from trading_engine.candles.builder import LiveBarBuilder
from trading_engine.candles.store import LiveBarStore
from trading_engine.market_data.historical_tick_source import HistoricalTickSource
from trading_engine.models.backtest_config import BacktestConfig
from trading_engine.monitoring.driver import LiveFeedDriver


def _cfg() -> BacktestConfig:
    return BacktestConfig(
        symbol="NIFTY",
        start_date="2026-12-14",
        end_date="2026-12-24",
        data_mode="HISTORICAL",
        replay_speed=0.0,
        live_feed_trigger_tf="1min",
        live_feed_persist_ticks=False,
        live_feed_persist_bars=False,
    )


def _write_ticks(path):
    """09:16:00..09:20:30, one tick every 30s, price falling 0.5/tick."""
    rows = []
    price = 25400.0
    for minute in range(9 * 60 + 16, 9 * 60 + 21):
        for sec in (0, 30):
            hh, mm = divmod(minute, 60)
            ts = f"2026-12-24 {hh:02d}:{mm:02d}:{sec:02d}+05:30"
            price -= 0.5
            rows.append({
                "recv_ts_ist": ts,
                "exchange_ts": ts,
                "ltp": price,
                "volume_cum": 0.0,
                "packet_type": "Quote Data",
            })
    pd.DataFrame(rows).to_csv(path, index=False)


def test_replay_ticks_build_same_bars_as_live(tmp_path):
    session_dir = tmp_path / "replay_20261224"
    session_dir.mkdir()
    ticks_path = tmp_path / "ticks.csv"
    _write_ticks(ticks_path)

    cfg = _cfg()
    store = LiveBarStore(str(session_dir), config=cfg, logger=None)
    source = HistoricalTickSource(str(ticks_path), speed=0, end_time="09:21")
    builder = LiveBarBuilder(cfg, store, reconcile_fn=None, logger=None)
    driver = LiveFeedDriver(source, builder, store, deadline=None, logger=None)

    driver.start()
    bars = []
    polls = 0
    while driver.running:
        bars.extend(driver.poll())
        polls += 1
        assert polls < 200
    driver.stop()
    bars.extend(store.live_bars_since(len(bars)))

    # 5 minutes of ticks -> 5 finalized 1m bars (09:16..09:20)
    assert store.live_bar_count() == 5
    times = sorted(pd.Timestamp(b["datetime"]) for b in bars)
    assert [t.minute for t in times] == [16, 17, 18, 19, 20]
    assert [t.hour for t in times] == [9] * 5

    # Bar close = last tick of its minute (price falls 0.5 per tick)
    by_minute = {pd.Timestamp(b["datetime"]).minute: float(b["close"]) for b in bars}
    assert by_minute[16] == pytest.approx(25399.0)
    assert by_minute[17] == pytest.approx(25398.0)
    assert by_minute[18] == pytest.approx(25397.0)
    assert by_minute[19] == pytest.approx(25396.0)
    assert by_minute[20] == pytest.approx(25395.0)
