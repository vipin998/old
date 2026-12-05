"""Unit tests for the historical replay feed."""

import os
import sys
from datetime import date

import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models import BacktestConfig
from src.repositories.replay_feed_client import HistoricalReplayFeed
from src.services.ist_timezone import IST


def _bars(day="2026-11-13", minutes=4):
    start = pd.Timestamp(f"{day} 09:15").tz_localize(IST)
    return pd.DataFrame([
        {
            "datetime": start + pd.Timedelta(minutes=m),
            "open": 100 + m, "high": 101 + m, "low": 99 + m,
            "close": 100.5 + m, "volume": 1000 + m,
        }
        for m in range(minutes)
    ])


def _config(**overrides):
    values = dict(
        symbol="NIFTY",
        start_date="2026-11-08",
        end_date="2026-11-13",
        replay_enabled=True,
        replay_date="2026-11-13",
        replay_mode="bars",
        live_feed_persist_ticks=False,
        live_feed_persist_bars=False,
    )
    values.update(overrides)
    return BacktestConfig(**values)


def _ts(day, hhmm):
    return pd.Timestamp(f"{day} {hhmm}").tz_localize(IST)


class TestHistoricalReplayFeed:
    def test_bars_only_emit_after_close(self):
        feed = HistoricalReplayFeed(_config(), bars=_bars())
        feed.start()
        assert feed.fatal_error is None
        assert feed.running is True
        assert feed.next_due_time() == _ts("2026-11-13", "09:16")

        assert feed.next_bars(_ts("2026-11-13", "09:15")) == []
        first = feed.next_bars(_ts("2026-11-13", "09:16"))
        assert len(first) == 1
        assert first[0]["datetime"] == _ts("2026-11-13", "09:15")

        rest = feed.next_bars(_ts("2026-11-13", "12:00"))
        assert len(rest) == 3
        assert feed.has_more() is False

    def test_empty_data_sets_fatal_error(self):
        feed = HistoricalReplayFeed(_config(), bars=pd.DataFrame())
        feed.start()
        assert feed.running is False
        assert "no 1m bars" in feed.fatal_error

    def test_tick_replay_without_recorded_data_sets_fatal_error(self):
        feed = HistoricalReplayFeed(_config(replay_mode="ticks"), bars=_bars())
        feed.start()
        assert feed.running is False
        assert "has no recorded data" in feed.fatal_error

    def test_tick_replay_builds_bars_from_ticks(self, tmp_path):
        ticks_path = tmp_path / "ticks_20261113.csv"
        ticks_path.write_text(
            "recv_ts_ist,exchange_ts,ltp,volume_cum,packet_type\n"
            "2026-11-13 09:15:00+05:30,2026-11-13 09:15:00+05:30,100.0,0.0,Quote Data\n"
            "2026-11-13 09:15:10+05:30,2026-11-13 09:15:10+05:30,101.0,0.0,Quote Data\n"
            "2026-11-13 09:15:40+05:30,2026-11-13 09:15:40+05:30,99.0,0.0,Quote Data\n"
            "2026-11-13 09:15:50+05:30,2026-11-13 09:15:50+05:30,100.5,0.0,Quote Data\n"
            "2026-11-13 09:16:05+05:30,2026-11-13 09:16:05+05:30,101.0,0.0,Quote Data\n"
            "2026-11-13 09:16:55+05:30,2026-11-13 09:16:55+05:30,102.0,0.0,Quote Data\n",
            encoding="utf-8",
        )
        feed = HistoricalReplayFeed(
            _config(
                replay_mode="ticks",
                replay_ticks_path=str(ticks_path),
                replay_bars_file=str(tmp_path / "no_bars.csv"),
            ),
            bars=None,
        )
        feed.start()
        assert feed.fatal_error is None
        assert feed.running is True

        # First tick-built bar only becomes visible after its minute closes.
        assert feed.next_bars(_ts("2026-11-13", "09:15")) == []
        bars = feed.next_bars(_ts("2026-11-13", "09:16"))
        assert len(bars) == 1
        first = bars[0]
        assert first["datetime"] == _ts("2026-11-13", "09:15")
        assert (first["open"], first["high"], first["low"], first["close"]) == (
            100.0, 101.0, 99.0, 100.5,
        )

        rest = feed.next_bars(_ts("2026-11-13", "12:00"))
        assert len(rest) == 1
        second = rest[0]
        assert second["datetime"] == _ts("2026-11-13", "09:16")
        assert (second["open"], second["high"], second["low"], second["close"]) == (
            101.0, 102.0, 101.0, 102.0,
        )
        assert feed.has_more() is False

    def test_tick_replay_skips_duplicate_ticks(self, tmp_path):
        ticks_path = tmp_path / "ticks_20261113.csv"
        ticks_path.write_text(
            "recv_ts_ist,exchange_ts,ltp,volume_cum,packet_type\n"
            "2026-11-13 09:15:00+05:30,2026-11-13 09:15:00+05:30,100.0,0.0,Quote Data\n"
            "2026-11-13 09:15:01+05:30,2026-11-13 09:15:00+05:30,100.0,0.0,Quote Data\n"
            "2026-11-13 09:15:05+05:30,2026-11-13 09:15:05+05:30,99.0,0.0,Quote Data\n"
            "2026-11-13 09:16:05+05:30,2026-11-13 09:16:05+05:30,101.0,0.0,Quote Data\n",
            encoding="utf-8",
        )
        feed = HistoricalReplayFeed(
            _config(
                replay_mode="ticks",
                replay_ticks_path=str(ticks_path),
                replay_bars_file=str(tmp_path / "no_bars.csv"),
            ),
            bars=None,
        )
        feed.start()
        assert feed.fatal_error is None
        bars = feed.next_bars(_ts("2026-11-13", "12:00"))
        assert len(bars) == 2
        assert (bars[0]["open"], bars[0]["high"], bars[0]["low"], bars[0]["close"]) == (
            100.0, 100.0, 99.0, 99.0,
        )
        assert (bars[1]["open"], bars[1]["high"], bars[1]["low"], bars[1]["close"]) == (
            101.0, 101.0, 101.0, 101.0,
        )

    def test_tick_replay_missing_file_sets_fatal_error(self, tmp_path):
        feed = HistoricalReplayFeed(
            _config(
                replay_mode="ticks",
                replay_ticks_path=str(tmp_path / "nope.csv"),
                replay_bars_file=str(tmp_path / "no_bars.csv"),
            ),
            bars=None,
        )
        feed.start()
        assert feed.running is False
        assert "has no recorded data" in feed.fatal_error

    def test_tick_replay_wrong_date_ticks_sets_fatal_error(self, tmp_path):
        """Ticks recorded on another day must never be replayed silently."""
        ticks_path = tmp_path / "ticks_20261203.csv"
        ticks_path.write_text(
            "recv_ts_ist,exchange_ts,ltp,volume_cum,packet_type\n"
            "2026-12-03 09:15:00+05:30,2026-12-03 09:15:00+05:30,100.0,0.0,Quote Data\n"
            "2026-12-03 09:15:40+05:30,2026-12-03 09:15:40+05:30,99.0,0.0,Quote Data\n",
            encoding="utf-8",
        )
        feed = HistoricalReplayFeed(
            _config(
                replay_mode="ticks",
                replay_ticks_path=str(ticks_path),
                replay_bars_file=str(tmp_path / "no_bars.csv"),
            ),
            bars=None,
        )
        feed.start()
        assert feed.running is False
        assert feed.fatal_error is not None
        assert "contains no bars for replay date 2026-11-13" in feed.fatal_error

    def test_tick_replay_recorded_bars_other_day_sets_fatal_error(self, tmp_path):
        """Recorded bars for a different day yield zero session bars loudly."""
        bars_path = tmp_path / "bars_1m.csv"
        bars_path.write_text(
            "datetime,open,high,low,close,volume,volume_quality\n"
            "2026-12-03 09:15:00+05:30,100.0,101.0,99.0,100.5,10.0,1.0\n",
            encoding="utf-8",
        )
        feed = HistoricalReplayFeed(
            _config(replay_mode="ticks", replay_bars_file=str(bars_path)),
            bars=None,
        )
        feed.start()
        assert feed.running is False
        assert "no 1m bars" in feed.fatal_error

    def test_tick_replay_uses_recorded_live_bars_when_present(self, tmp_path):
        bars_path = tmp_path / "bars_1m.csv"
        bars_path.write_text(
            "datetime,open,high,low,close,volume,volume_quality\n"
            "2026-11-13 09:15:00+05:30,100.0,101.0,99.0,100.5,10.0,1.0\n"
            "2026-11-13 09:16:00+05:30,100.5,102.0,100.0,101.5,20.0,1.0\n",
            encoding="utf-8",
        )
        feed = HistoricalReplayFeed(
            _config(replay_mode="ticks", replay_bars_file=str(bars_path)),
            bars=None,
        )
        feed.start()
        assert feed.fatal_error is None
        assert feed.running is True
        bars = feed.next_bars(_ts("2026-11-13", "12:00"))
        assert len(bars) == 2
        assert (bars[0]["open"], bars[0]["close"]) == (100.0, 100.5)
        assert (bars[1]["open"], bars[1]["close"]) == (100.5, 101.5)

    def test_status_reports_progress(self):
        feed = HistoricalReplayFeed(_config(), bars=_bars())
        feed.start()
        feed.next_bars(_ts("2026-11-13", "09:17"))
        status = feed.status()
        assert status["total_bars"] == 4
        assert status["emitted_bars"] == 2
        assert status["feed_mode"] == "replay"


class TestTicksCoverReplayDate:
    """Application._ticks_cover_replay_date guards wrong-date ticks files."""

    @staticmethod
    def _write_ticks(tmp_path, rows):
        path = tmp_path / "ticks.csv"
        path.write_text(
            "recv_ts_ist,exchange_ts,ltp,volume_cum,packet_type\n" + rows,
            encoding="utf-8",
        )
        return str(path)

    def test_true_when_ticks_match_replay_date(self, tmp_path):
        from src.application import Application
        path = self._write_ticks(
            tmp_path,
            "2026-11-13 09:15:00+05:30,2026-11-13 09:15:00+05:30,100.0,0.0,Quote Data\n",
        )
        assert Application._ticks_cover_replay_date(path, date(2026, 11, 13)) is True

    def test_false_when_ticks_are_another_day(self, tmp_path):
        from src.application import Application
        path = self._write_ticks(
            tmp_path,
            "2026-12-03 09:15:00+05:30,2026-12-03 09:15:00+05:30,100.0,0.0,Quote Data\n",
        )
        assert Application._ticks_cover_replay_date(path, date(2026, 11, 13)) is False

    def test_false_when_file_missing(self, tmp_path):
        from src.application import Application
        assert Application._ticks_cover_replay_date(
            str(tmp_path / "nope.csv"), date(2026, 11, 13)
        ) is False

    def test_false_when_column_missing(self, tmp_path):
        from src.application import Application
        path = tmp_path / "ticks.csv"
        path.write_text("ltp,volume_cum\n100.0,0.0\n", encoding="utf-8")
        assert Application._ticks_cover_replay_date(
            str(path), date(2026, 11, 13)
        ) is False
