"""Unit tests for session-aware forming-bar exclusion (replay mode).

Before the fix, replay runs used the REAL wall clock inside
identify_forming_bars: the wall-clock date never matches the replayed
session's bars, so ``is_today`` was always False and forming buckets
(e.g. the 4h bucket forming at 09:16) produced entries.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from trading_engine.execution.optimizer_tf import _replay_session_now
from trading_engine.models import BacktestConfig, TimeFrame
from trading_engine.utils.guards import identify_forming_bars
from trading_engine.utils.timezone import IST


def _cfg(**overrides) -> BacktestConfig:
    return BacktestConfig(
        symbol="NIFTY", start_date="2026-01-01", end_date="2026-12-31",
        timeframe=TimeFrame.M5, **overrides,
    )


def _four_h_frame() -> pd.DataFrame:
    idx = pd.to_datetime(["2026-12-24 08:00:00", "2026-12-24 12:00:00"]
                         ).tz_localize(IST)
    return pd.DataFrame({"datetime": idx, "close": [25100.0, 25200.0]})


def test_forming_4h_bucket_flagged_with_session_now():
    df = _four_h_frame()
    out = identify_forming_bars(
        df.copy(), 240, config=_cfg(live_mode=True),
        now=datetime(2026, 12, 24, 9, 16, tzinfo=IST))
    assert out["is_forming"].tolist() == [False, True]


def test_wall_clock_never_flags_replayed_bars():
    """The pre-fix behaviour: with the real wall clock the replayed bucket
    is never forming (its date differs from today)."""
    df = _four_h_frame()
    out = identify_forming_bars(df.copy(), 240, config=_cfg(live_mode=True))
    assert not bool(out["is_forming"].any())


def test_closed_bucket_not_flagged():
    df = _four_h_frame()
    out = identify_forming_bars(
        df.copy(), 240, config=_cfg(live_mode=True),
        now=datetime(2026, 12, 24, 12, 1, tzinfo=IST))  # bucket just closed
    assert out["is_forming"].tolist() == [False, False]


def test_closed_1min_bars_not_flagged_at_session_now():
    idx = pd.to_datetime(
        ["2026-12-24 09:15:00", "2026-12-24 09:16:00"]).tz_localize(IST)
    df = pd.DataFrame({"datetime": idx, "close": [25000.0, 25010.0]})
    out = identify_forming_bars(
        df.copy(), 1, config=_cfg(live_mode=True),
        now=datetime(2026, 12, 24, 9, 17, tzinfo=IST))  # 09:16 bar just closed
    assert not bool(out["is_forming"].any())


def test_replay_session_now_derived_from_1m_base():
    idx = pd.to_datetime(["2026-12-24 09:16:00"]).tz_localize(IST)
    frames = {"1min": pd.DataFrame({"datetime": idx, "close": [25000.0]})}
    cfg_hist = _cfg(data_mode="HISTORICAL")
    now = _replay_session_now(frames, cfg_hist)
    assert now == pd.Timestamp("2026-12-24 09:17:00", tz=IST)

    # Live / non-historical configs keep the wall clock (None).
    assert _replay_session_now(frames, _cfg(data_mode="LIVE")) is None
    assert _replay_session_now({"4h": frames["1min"]}, cfg_hist) is None
    assert _replay_session_now({}, cfg_hist) is None
