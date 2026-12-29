"""Unit tests for the warm-up REST backfill (tf_warmup_backfill_rest).

A TF that cannot reach the strategy's warm-up minimum from the current date
range (4h/1d on a 10-day warm-up) gets a wider Dhan REST window fetched
instead of a skip. Offline stubs (empty fetches) and failures leave the
frame untouched so the TF takes its one-line skip.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from trading_engine.execution import optimizer as opt_mod
from trading_engine.execution.optimizer import TimeframeOptimizer
from trading_engine.models import BacktestConfig, TimeFrame
from trading_engine.strategies.factory import StrategyFactory


def _frame_60(days: int = 30, seed: int = 3) -> pd.DataFrame:
    """Synthetic 60-min bars: 7 per trading day (~2 resampled 4h bars/day)."""
    rng = np.random.default_rng(seed)
    rows = []
    day0 = pd.Timestamp("2026-11-20 09:15:00", tz="Asia/Kolkata")
    for d in range(days):
        for h in range(7):
            ts = day0 + pd.Timedelta(days=d) + pd.Timedelta(hours=h)
            close = 25000 + rng.normal(0, 10)
            rows.append({
                "datetime": ts, "open": close + rng.normal(0, 2),
                "high": close + abs(rng.normal(0, 5)) + 1,
                "low": close - abs(rng.normal(0, 5)) - 1,
                "close": close, "volume": float(rng.integers(1e5, 1e6)),
            })
    return pd.DataFrame(rows)


def _frame_4h(n: int = 17) -> pd.DataFrame:
    idx = pd.date_range("2026-12-01 09:15:00", periods=n, freq="4h",
                        tz="Asia/Kolkata")
    return pd.DataFrame(
        {"datetime": idx, "open": [100.0] * n, "high": [101.0] * n,
         "low": [99.0] * n, "close": [100.5] * n, "volume": [1000.0] * n}
    )


def _frame_daily(n: int = 40) -> pd.DataFrame:
    idx = pd.date_range("2026-11-01 09:15:00", periods=n, freq="1D",
                        tz="Asia/Kolkata")
    return pd.DataFrame(
        {"datetime": idx, "open": [100.0] * n, "high": [101.0] * n,
         "low": [99.0] * n, "close": [100.5] * n, "volume": [1000.0] * n}
    )


class FakeHist:
    """Historical REST stand-in: returns seeded frames or empty (offline)."""

    def __init__(self, intraday_60=None, daily=None):
        self._intraday = intraday_60
        self._daily = daily
        self.fetch_calls = 0

    def fetch_intraday(self, from_date, to_date, interval, config=None):
        self.fetch_calls += 1
        if self._intraday is None:
            return pd.DataFrame()
        return self._intraday.copy()

    def fetch_daily(self, from_date, to_date, config=None):
        self.fetch_calls += 1
        if self._daily is None:
            return pd.DataFrame(
                columns=["datetime", "open", "high", "low", "close", "volume"])
        return self._daily.copy()


class FakeRepo:
    def __init__(self, hist: FakeHist):
        self._historical = hist


def _cfg(**overrides) -> BacktestConfig:
    return BacktestConfig(
        symbol="NIFTY", start_date="2026-11-24", end_date="2026-12-24",
        live_mode=True, timeframe=TimeFrame.M5,
        indicator_dag_mode=False, **overrides,
    )


def _optimizer(hist: FakeHist) -> TimeframeOptimizer:
    return TimeframeOptimizer(FakeRepo(hist), StrategyFactory())


def _clear_cache():
    opt_mod._EXT_FRAME_CACHE.clear()


def _frame_1m(n: int = 400, seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-12-01 09:15:00", periods=n, freq="1min",
                        tz="Asia/Kolkata")
    close = 25000 + np.cumsum(rng.normal(0, 2, n))
    return pd.DataFrame(
        {"datetime": idx, "open": close + rng.normal(0, 1, n),
         "high": close + 2, "low": close - 2, "close": close,
         "volume": rng.uniform(1e5, 1e6, n)}
    )


def test_backfill_extends_4h_frame_from_rest():
    _clear_cache()
    hist = FakeHist(intraday_60=_frame_60())
    opt = _optimizer(hist)
    frames = {"1min": _frame_1m(), "4h": _frame_4h()}
    opt._extend_deficient_tf_frames(
        frames, [TimeFrame.M1, TimeFrame.H4], _cfg())
    assert len(frames["4h"]) >= 30
    assert len(frames["1min"]) == 400          # untouched


def test_backfill_extends_1d_frame():
    _clear_cache()
    hist = FakeHist(daily=_frame_daily())
    opt = _optimizer(hist)
    frames = {"1d": _frame_daily(n=10)}
    opt._extend_deficient_tf_frames(frames, [TimeFrame.D1], _cfg())
    assert len(frames["1d"]) >= 30


def test_offline_empty_fetch_keeps_frame_and_skips():
    _clear_cache()
    hist = FakeHist()                          # offline stub: empty responses
    opt = _optimizer(hist)
    frames = {"4h": _frame_4h()}
    opt._extend_deficient_tf_frames(frames, [TimeFrame.H4], _cfg())
    assert len(frames["4h"]) == 17             # unchanged -> skip path

    # ...and the sweep records a one-line skip, not a FAILED traceback.
    rows, _, _ = opt._run_optimizer_tfs(
        [TimeFrame.H4], frames, _cfg(tf_skip_on_insufficient_data=False),
        mode="signals", export_dir=None, export_signals=False,
        export_trades=False, htf_by_target={}, htf_secondary={},
        minutes_1m=0, minutes_1h=400, minutes_1d=0,
    )
    assert rows[0]["error"].startswith("skipped: insufficient data for warmup")


def test_backfill_disabled_flag_skips_fetch():
    _clear_cache()
    hist = FakeHist(intraday_60=_frame_60())
    opt = _optimizer(hist)
    frames = {"4h": _frame_4h()}
    opt._extend_deficient_tf_frames(
        frames, [TimeFrame.H4], _cfg(tf_warmup_backfill_rest=False))
    assert len(frames["4h"]) == 17
    assert hist.fetch_calls == 0


def test_backfill_is_cached_across_optimizer_instances():
    _clear_cache()
    hist = FakeHist(intraday_60=_frame_60())
    cfg = _cfg()
    for _ in range(3):                         # new optimizer per scan
        opt = _optimizer(hist)
        frames = {"4h": _frame_4h()}
        opt._extend_deficient_tf_frames(frames, [TimeFrame.H4], cfg)
        assert len(frames["4h"]) >= 30
    assert hist.fetch_calls == 1               # one REST fetch, rest cached


def test_backfilled_4h_runs_instead_of_skipping():
    """End to end: after backfill the 4h TF clears the warm-up floor and
    produces a signals row instead of a skip row."""
    _clear_cache()
    hist = FakeHist(intraday_60=_frame_60())
    opt = _optimizer(hist)
    frames = {"4h": _frame_4h()}
    opt._extend_deficient_tf_frames(frames, [TimeFrame.H4], _cfg())
    assert len(frames["4h"]) >= 30
    rows, _, _ = opt._run_optimizer_tfs(
        [TimeFrame.H4], frames, _cfg(tf_skip_on_insufficient_data=False),
        mode="signals", export_dir=None, export_signals=False,
        export_trades=False, htf_by_target={}, htf_secondary={},
        minutes_1m=0, minutes_1h=400, minutes_1d=0,
    )
    assert rows[0]["error"] == ""
    assert rows[0]["candles"] == len(frames["4h"])
