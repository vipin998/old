"""
Unit tests for partial-session detection and handling.

Covers:
  - mark_partial_sessions: late-open first day, early-close last day
  - partial_session_handling = trim (drop partial days)
  - partial_session_handling = include (keep + mark + suppress)
  - warm-up extension across a partial first day
  - session composition warning output
"""
import numpy as np
import os
import pandas as pd
import pytest
import sys
from dataclasses import replace
from datetime import date

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.services.ist_timezone import mark_partial_sessions, parse_session_time
from src.strategies.ema_strategy import EMAStrategy
from src.services.backtest_service import BacktestService
from src.models.backtest_config import BacktestConfig, TimeFrame

TZ = "Asia/Kolkata"


def _bars_for(day, start, end, freq="5min"):
    return pd.date_range(f"{day} {start}", f"{day} {end}", freq=freq, tz=TZ)


def _make_df(day_ranges):
    """Build OHLCV DataFrame from [(day, start_hhmm, end_hhmm), ...]."""
    parts = []
    for day, start, end in day_ranges:
        times = _bars_for(day, start, end)
        n = len(times)
        rng = np.random.default_rng(42)
        close = 22500 + np.cumsum(rng.normal(0, 5, n))
        parts.append(pd.DataFrame({
            "datetime": times,
            "open": close - 1.0,
            "high": close + 3.0,
            "low": close - 3.0,
            "close": close,
            "volume": np.full(n, 1000.0),
        }))
    return pd.concat(parts, ignore_index=True)


def _make_cfg(**overrides):
    cfg = BacktestConfig(
        symbol="NIFTY",
        start_date="2024-01-10",
        end_date="2024-01-12",
        timeframe=TimeFrame.M5,
    )
    if overrides:
        cfg = replace(cfg, **overrides)
    return cfg


# ----------------------------------------------------------------
# mark_partial_sessions
# ----------------------------------------------------------------

class TestMarkPartialSessions:
    def test_parse_session_time(self):
        assert parse_session_time("09:15") == parse_session_time("09:15", "09:15")
        assert parse_session_time("bogus", "09:15").strftime("%H:%M") == "09:15"

    def test_full_day_is_not_partial(self):
        df = _make_df([("2024-01-11", "09:15", "15:30")])
        out = mark_partial_sessions(df)
        assert not out["is_partial_session"].any()
        s = out.attrs["_partial_session_summary"]
        assert s["full_days"] == 1
        assert s["partial_first_day"] is False
        assert s["partial_last_day"] is False

    def test_partial_first_and_last_days(self):
        df = _make_df([
            ("2024-01-10", "11:00", "15:30"),   # late open -> partial first
            ("2024-01-11", "09:15", "15:30"),   # full
            ("2024-01-12", "09:15", "12:30"),   # early close -> partial last
        ])
        out = mark_partial_sessions(df)
        d = pd.to_datetime(out["datetime"]).dt.date
        partial = out["is_partial_session"]
        assert partial[d == date(2024, 1, 10)].all()
        assert partial[d == date(2024, 1, 12)].all()
        assert not partial[d == date(2024, 1, 11)].any()

        s = out.attrs["_partial_session_summary"]
        assert s["total_days"] == 3
        assert s["full_days"] == 1
        assert s["partial_days"] == 2
        assert s["partial_first_day"] is True
        assert s["partial_last_day"] is True
        assert s["partial_pct"] == pytest.approx(200 / 3, rel=1e-3)

    def test_missing_datetime_column(self):
        df = pd.DataFrame({"close": [1.0, 2.0]})
        out = mark_partial_sessions(df)
        assert "is_partial_session" in out.columns
        assert not out["is_partial_session"].any()
        assert out.attrs["_partial_session_summary"]["total_days"] == 0

    def test_single_day_early_close_is_last_only(self):
        # starts at the normal open, ends mid-day -> partial last day, not first
        df = _make_df([("2024-01-10", "09:15", "12:30")])
        out = mark_partial_sessions(df)
        s = out.attrs["_partial_session_summary"]
        assert s["partial_first_day"] is False
        assert s["partial_last_day"] is True
        assert out["is_partial_session"].all()

    def test_single_day_late_open_is_first_only(self):
        # starts mid-day, ends at the normal close -> partial first day, not last
        df = _make_df([("2024-01-10", "11:00", "15:30")])
        out = mark_partial_sessions(df)
        s = out.attrs["_partial_session_summary"]
        assert s["partial_first_day"] is True
        assert s["partial_last_day"] is False
        assert out["is_partial_session"].all()


# ----------------------------------------------------------------
# generate_signals handling modes
# ----------------------------------------------------------------

class TestPartialSessionHandling:
    def _three_days(self):
        return _make_df([
            ("2024-01-10", "11:00", "15:30"),
            ("2024-01-11", "09:15", "15:30"),
            ("2024-01-12", "09:15", "12:30"),
        ])

    def test_trim_drops_partial_days(self):
        df = self._three_days()
        cfg = _make_cfg(partial_session_handling="trim", indicator_dag_mode=False)
        out = EMAStrategy().generate_signals(df.copy(), cfg)
        dates = set(pd.to_datetime(out["datetime"]).dt.date.tolist())
        assert dates == {date(2024, 1, 11)}
        assert not out["is_partial_session"].any()
        assert out.attrs["_partial_session_summary"]["trimmed_bars"] > 0

    def test_include_keeps_and_marks(self):
        df = self._three_days()
        cfg = _make_cfg(partial_session_handling="include", indicator_dag_mode=False)
        out = EMAStrategy().generate_signals(df.copy(), cfg)
        d = pd.to_datetime(out["datetime"]).dt.date
        partial = out["is_partial_session"]
        assert partial[d == date(2024, 1, 10)].all()
        assert partial[d == date(2024, 1, 12)].all()
        assert not partial[d == date(2024, 1, 11)].any()
        # signals on partial bars are suppressed
        assert (out.loc[partial, "signal"] == 0).all()

    def test_include_extends_warmup_over_first_day(self):
        df = self._three_days()
        cfg = _make_cfg(partial_session_handling="include", indicator_dag_mode=False)
        out = EMAStrategy().generate_signals(df.copy(), cfg)
        d = pd.to_datetime(out["datetime"]).dt.date
        first_day = out[d == date(2024, 1, 10)]
        assert len(first_day) > 0
        assert first_day["is_warmup"].all()

    def test_warn_only_does_not_suppress(self):
        df = self._three_days()
        cfg = _make_cfg(partial_session_handling="warn_only", indicator_dag_mode=False)
        out = EMAStrategy().generate_signals(df.copy(), cfg)
        d = pd.to_datetime(out["datetime"]).dt.date
        partial = out["is_partial_session"]
        # marker column still present
        assert partial[d == date(2024, 1, 10)].all()
        assert partial[d == date(2024, 1, 12)].all()
        # no warm-up extension over the whole first day (warn_only is hands-off)
        first_day = out[d == date(2024, 1, 10)]
        assert not first_day["is_warmup"].all()

    def test_marker_column_can_be_disabled(self):
        df = self._three_days()
        cfg = _make_cfg(partial_session_handling="include",
                        partial_session_marker_column=False,
                        indicator_dag_mode=False)
        out = EMAStrategy().generate_signals(df.copy(), cfg)
        assert "is_partial_session" not in out.columns


# ----------------------------------------------------------------
# session composition warning
# ----------------------------------------------------------------

class TestSessionCompositionWarning:
    def test_warning_printed(self, capsys):
        service = BacktestService(None)
        summary = {
            "handling": "trim",
            "total_days": 10,
            "full_days": 8,
            "partial_first_day": True,
            "partial_last_day": True,
            "partial_days": 2,
            "partial_pct": 20.0,
            "trimmed_bars": 50,
        }
        cfg = _make_cfg()
        service._print_session_composition(summary, cfg, tradeable_bars=3200)
        out = capsys.readouterr().out
        assert "Session composition: 8 full days, 1 partial first day, 1 partial last day" in out
        assert "Total tradeable bars: 3200" in out
        assert "dropped 50 bar(s)" in out

    def test_significant_partial_warns(self, capsys):
        service = BacktestService(None)
        summary = {
            "handling": "include",
            "total_days": 5,
            "full_days": 3,
            "partial_first_day": True,
            "partial_last_day": True,
            "partial_days": 2,
            "partial_pct": 40.0,
            "trimmed_bars": 0,
        }
        cfg = _make_cfg()
        service._print_session_composition(summary, cfg, tradeable_bars=1000)
        out = capsys.readouterr().out
        assert "significant partial-day data" in out
