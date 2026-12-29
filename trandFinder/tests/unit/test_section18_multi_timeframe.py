"""Section 18 unit tests: incremental 1/2/3/5-minute candles (18.3).

Verifies exact parity with the existing batch resampler
(``LiveFeedRepository._resample``: ``resample(rule, closed="right",
label="right")``), bucket completion at the right edge, duplicate/out-of-order
guards, warm-up seeding without live-emission counters, and the confirmed vs
provisional separation used by early entry.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trading_engine.candles.multi_timeframe import (
    MultiTimeframeAggregator,
    _parse_timeframes,
    bucket_label,
)
from trading_engine.utils.timezone import IST

IST_RANGE = pd.date_range(
    "2026-12-21 09:15", periods=376, freq="1min", tz="Asia/Kolkata"
)


def _session_bars(seed=7):
    rng = np.random.default_rng(seed)
    close = 25000 + np.cumsum(np.sin(np.arange(len(IST_RANGE)) * 0.13) * 4.0)
    close = np.round(close, 2)
    prev = np.concatenate([[close[0]], close[:-1]])
    open_ = prev
    high = np.maximum(open_, close) + 1.5
    low = np.minimum(open_, close) - 1.5
    volume = 1000 + (np.arange(len(IST_RANGE)) % 7) * 123.0
    return [
        {
            "datetime": ts,
            "open": float(o), "high": float(h), "low": float(l),
            "close": float(c), "volume": float(v), "volume_quality": 1.0,
        }
        for ts, o, h, l, c, v in zip(IST_RANGE, open_, high, low, close, volume)
    ]


def _pandas_resample(bars, tf: int) -> pd.DataFrame:
    df = pd.DataFrame(bars)
    df["datetime"] = pd.to_datetime(df["datetime"])
    return (
        df.set_index("datetime")
        .resample(f"{tf}min", closed="right", label="right")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last",
              "volume": "sum"})
        .dropna()
        .reset_index()
    )


class TestBucketLabel:
    @pytest.mark.parametrize("tf", [2, 3, 5])
    def test_label_matches_pandas_resample(self, tf):
        # Every minute of a full session: label must equal the pandas bucket.
        for ts in IST_RANGE[:120]:
            expected = pd.Series(
                [1.0], index=pd.DatetimeIndex([ts])
            ).resample(
                f"{tf}min", closed="right", label="right", origin="start_day"
            ).max().index[0]
            assert bucket_label(ts, tf) == expected, (ts, tf)

    def test_exact_multiple_maps_to_itself(self):
        ts = pd.Timestamp("2026-12-21 09:15").tz_localize(IST)
        assert bucket_label(ts, 3) == ts
        assert bucket_label(ts, 5) == ts

    def test_two_minute_rounding(self):
        ts = pd.Timestamp("2026-12-21 09:15").tz_localize(IST)
        assert bucket_label(ts, 2) == pd.Timestamp("2026-12-21 09:16").tz_localize(IST)


class TestAggregatorParity:
    @pytest.mark.parametrize("tf", [1, 2, 3, 5])
    def test_incremental_equals_batch_resample(self, tf):
        agg = MultiTimeframeAggregator((tf,))
        for bar in _session_bars():
            agg.update(bar)
        got = agg.finalized_bars(tf)
        ref = _pandas_resample(_session_bars(), tf)
        assert len(got) == len(ref), (tf, len(got), len(ref))
        for g, (_, row) in zip(got, ref.iterrows()):
            assert pd.Timestamp(g["datetime"]) == pd.Timestamp(row["datetime"])
            for col in ("open", "high", "low", "close", "volume"):
                assert abs(g[col] - float(row[col])) < 1e-9, (tf, col, g[col], row[col])

    def test_bucket_finalizes_at_right_edge_not_next_bucket(self):
        # 2min: bars at 09:15 and 09:16 both belong to the (09:14, 09:16]
        # bucket labelled 09:16; it must finalize when 09:16 arrives, not
        # when the 09:17 bar moves into the next bucket.
        agg = MultiTimeframeAggregator((2,))
        agg.update({"datetime": IST_RANGE[0], "open": 100, "high": 101,
                    "low": 99, "close": 100.5, "volume": 10, "volume_quality": 1.0})
        assert agg.finalized_bars(2) == []
        agg.update({"datetime": IST_RANGE[1], "open": 100.5, "high": 102,
                    "low": 100, "close": 101.5, "volume": 20, "volume_quality": 1.0})
        finalized = agg.finalized_bars(2)
        assert len(finalized) == 1
        bar = finalized[0]
        assert pd.Timestamp(bar["datetime"]).strftime("%H:%M") == "09:16"
        assert bar["open"] == 100 and bar["high"] == 102
        assert bar["low"] == 99 and bar["close"] == 101.5
        assert bar["volume"] == 30 and bar["bars"] == 2

    def test_duplicate_and_out_of_order_bars_ignored(self):
        agg = MultiTimeframeAggregator((1, 2))
        bar_a = {"datetime": IST_RANGE[0], "open": 100, "high": 101, "low": 99,
                 "close": 100.5, "volume": 10, "volume_quality": 1.0}
        bar_b = {"datetime": IST_RANGE[1], "open": 100.5, "high": 102, "low": 100,
                 "close": 101.5, "volume": 20, "volume_quality": 1.0}
        agg.update(bar_a)
        agg.update(bar_a)  # duplicate label
        agg.update(bar_b)
        agg.update(bar_a)  # out-of-order label
        assert len(agg.finalized_bars(1)) == 2
        assert len(agg.finalized_bars(2)) == 1

    def test_gap_between_bars_skips_empty_buckets(self):
        bars = _session_bars()
        dropped = bars[:6] + bars[9:]  # remove 09:20..09:22 (3 minutes)
        agg = MultiTimeframeAggregator((3,))
        for bar in dropped:
            agg.update(bar)
        ref = _pandas_resample(dropped, 3)
        got = agg.finalized_bars(3)
        assert len(got) == len(ref)
        for g, (_, row) in zip(got, ref.iterrows()):
            assert pd.Timestamp(g["datetime"]) == pd.Timestamp(row["datetime"])

    def test_weekday_gap_between_sessions(self):
        friday = pd.date_range("2026-12-18 09:15", periods=376, freq="1min",
                               tz="Asia/Kolkata")
        monday = pd.date_range("2026-12-21 09:15", periods=3, freq="1min",
                               tz="Asia/Kolkata")
        agg = MultiTimeframeAggregator((5,))
        for ts in friday[-2:]:  # last bars of Friday
            agg.update({"datetime": ts, "open": 1, "high": 1, "low": 1,
                        "close": 1, "volume": 1, "volume_quality": 1.0})
        for ts in monday[:2]:
            agg.update({"datetime": ts, "open": 2, "high": 2, "low": 2,
                        "close": 2, "volume": 1, "volume_quality": 1.0})
        finalized = agg.finalized_bars(5)
        # Friday 15:29 -> label 15:30; Monday 09:15 is an exact boundary and
        # belongs to the (09:10, 09:15] bucket labelled 09:15.
        assert [pd.Timestamp(b["datetime"]).strftime("%m-%d %H:%M")
                for b in finalized] == ["12-18 15:30", "12-21 09:15"]
        # The gap did not fold Monday bars into the Friday bucket.
        assert finalized[1]["open"] == 2 and finalized[1]["close"] == 2

    def test_single_bar_on_boundary_finalizes_immediately(self):
        agg = MultiTimeframeAggregator((3,))
        ts = pd.Timestamp("2026-12-21 09:15").tz_localize(IST)
        agg.update({"datetime": ts, "open": 1, "high": 1, "low": 1,
                    "close": 1, "volume": 1, "volume_quality": 1.0})
        assert len(agg.finalized_bars(3)) == 1


class TestSeedingAndReadiness:
    def _warmup(self, n=40):
        rng = np.random.default_rng(3)
        close = 25000 + np.cumsum(rng.normal(0, 2, n))
        idx = pd.date_range("2026-12-18 09:15", periods=n, freq="1min",
                            tz="Asia/Kolkata")
        return pd.DataFrame({
            "datetime": idx,
            "open": close, "high": close + 1, "low": close - 1,
            "close": close, "volume": 1000.0, "volume_quality": 1.0,
        })

    def test_seed_does_not_count_as_emitted(self):
        agg = MultiTimeframeAggregator((1, 2, 3, 5))
        agg.seed(self._warmup())
        assert agg.seeded_bars == 40
        assert all(v == 0 for v in agg.finalized_counts.values())
        # 1min warm-up bars ARE finalized (history continuity) but not emitted.
        assert len(agg.finalized_bars(1)) == 40

    def test_readiness_counts_finalized_only(self):
        agg = MultiTimeframeAggregator((1, 2, 3, 5))
        agg.seed(self._warmup(40))
        readiness = agg.readiness(30)
        assert readiness["1min"]["ready"] is True
        assert readiness["2min"]["ready"] is False  # 20 finalized
        assert readiness["5min"]["ready"] is False  # 8 finalized
        # forming bucket never satisfies readiness
        assert readiness["5min"]["forming"] == 1
        assert readiness["5min"]["finalized"] == 8

    def test_live_update_after_seed_not_duplicated(self):
        agg = MultiTimeframeAggregator((1,))
        warmup = self._warmup(40)
        agg.seed(warmup)
        n_before = len(agg.finalized_bars(1))
        # A live bar with a timestamp strictly after warm-up is folded once.
        ts = warmup["datetime"].iloc[-1] + pd.Timedelta(minutes=1)
        upd = agg.update({"datetime": ts, "open": 1, "high": 1, "low": 1,
                          "close": 1, "volume": 1, "volume_quality": 1.0})
        assert len(upd.finalized) == 1
        assert len(agg.finalized_bars(1)) == n_before + 1
        # Replaying a warm-up timestamp is ignored (duplicate).
        upd = agg.update({"datetime": warmup["datetime"].iloc[-1], "open": 9,
                          "high": 9, "low": 9, "close": 9, "volume": 1,
                          "volume_quality": 1.0})
        assert len(upd.finalized) == 0
        assert len(agg.finalized_bars(1)) == n_before + 1


class TestPreview:
    def test_preview_exposes_forming_without_commit(self):
        agg = MultiTimeframeAggregator((2,))
        agg.update({"datetime": IST_RANGE[0], "open": 100, "high": 101,
                    "low": 99, "close": 100.5, "volume": 10, "volume_quality": 1.0})
        forming = {"datetime": IST_RANGE[1], "open": 100.5, "high": 103,
                   "low": 100, "close": 102.5, "volume": 20, "volume_quality": 1.0}
        preview = agg.preview(forming)
        assert preview[2]["provisional"] is True
        assert preview[2]["high"] == 103
        assert preview[2]["bars"] == 2
        # Confirmed state untouched: the bucket is NOT finalized by preview.
        assert agg.finalized_bars(2) == []

    def test_parse_timeframes(self):
        assert _parse_timeframes("1,2,3,5") == (1, 2, 3, 5)
        assert _parse_timeframes("5,1,bad,3") == (1, 3, 5)
        assert _parse_timeframes(None) == (1, 2, 3, 5)
        assert _parse_timeframes([]) == (1, 2, 3, 5)
