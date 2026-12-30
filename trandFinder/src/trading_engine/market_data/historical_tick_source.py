"""HistoricalTickSource - feed the live pipeline with recorded ticks.

DATA_MODE=HISTORICAL stand-in for ``LiveFeedClient``: reads the recorded
``ticks_YYYYMMDD.csv`` (written by ``LiveBarStore`` during live sessions) and
exposes the same duck-typed interface ``LiveFeedDriver`` consumes
(``running / fatal_error / start / drain / stop / join``), pacing delivery so
bar-close triggers fire like a live session.

Transport only: everything downstream (driver, bar builder, bar store,
triggers, sweeps) is the live code, unchanged.
"""

from __future__ import annotations

import logging
import time as _time
from datetime import datetime, time, timedelta
from typing import List, Optional

import pandas as pd

from trading_engine.market_data.feed_client import LiveTick
from trading_engine.utils.timezone import IST, SESSION_CLOSE, SESSION_OPEN, get_special_session

_source_log = logging.getLogger(__name__)

REQUIRED_COLUMNS = ("exchange_ts", "ltp", "packet_type")


def _to_ist(value) -> Optional[datetime]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        ts = ts.tz_localize(IST)
    else:
        ts = ts.tz_convert(IST)
    return ts.to_pydatetime()


def _session_bounds(session_date) -> tuple:
    special = get_special_session(session_date)
    if special is not None:
        return special[0], special[1]
    return SESSION_OPEN, SESSION_CLOSE


class HistoricalTickSource:
    """Replay recorded ticks through the same client interface as the WS feed.

    ``drain()`` releases at most one simulated minute of ticks per call (and
    keeps releasing empty minutes after the last tick until ``end_time`` so
    the bar builder finalizes the session's final bar). At ``speed > 0`` each
    simulated minute sleeps ``60/speed`` seconds (60x -> 1 real second per
    simulated minute); ``speed <= 0`` is instant and bounded only by the live
    loop's own ``driver.pace()``.

    When a ``clock`` is supplied it is advanced in lockstep with the
    simulated time (each released tick, then each drained minute window) so
    the engine's clock-aware timestamps — session logs, per-scan
    ``preset_comparison_*.csv`` filenames, execution-state stamps — reflect
    the replayed session instead of staying frozen at the replay start.
    """

    def __init__(self, path: str, speed: float = 60.0, start_time=None,
                 end_time=None, logger=None, clock=None):
        self.path = path
        self.speed = float(speed if speed is not None else 60.0)
        self._logger = logger
        self._clock = clock

        df = pd.read_csv(path)
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(
                f"ticks file {path} missing required columns: {missing}"
            )
        if "recv_ts_ist" not in df.columns:
            df["recv_ts_ist"] = df["exchange_ts"]

        exchange = pd.to_datetime(df["exchange_ts"], errors="coerce")
        if exchange.dt.tz is None:
            exchange = exchange.dt.tz_localize(IST)
        else:
            exchange = exchange.dt.tz_convert(IST)
        ltp = pd.to_numeric(df["ltp"], errors="coerce")
        df = df.assign(_ts=exchange, _ltp=ltp)

        bad_nan = df["_ltp"].isna() | df["_ts"].isna()
        if int(bad_nan.sum()) > 0:
            self._log(
                f"[historical] skipping {int(bad_nan.sum())} tick(s) with "
                f"NaN ltp/timestamp out of {len(df)}"
            )
            df = df[~bad_nan]

        # Live delivery is chronological; replay the same way. Out-of-order
        # rows are a recording artifact - re-sort with a warning. The sort
        # MUST be stable: the recorded file is appended while a live session
        # still writes it, and an unstable sort would let rows sharing the
        # same exchange_ts permute relative to trailing (still-growing) file
        # content - making replays non-deterministic run-to-run (doc phase 1
        # requires deterministic replay parity).
        df = df.sort_values("_ts", kind="stable").reset_index(drop=True)
        if not df["_ts"].is_monotonic_increasing:
            self._log("[historical] tick timestamps re-sorted chronologically")

        session_date = df["_ts"].iloc[0].date() if not df.empty else datetime.now().date()
        open_t, close_t = _session_bounds(session_date)
        self.session_date = session_date

        start_ts = datetime.combine(
            session_date,
            self._parse_time(start_time, open_t),
        ).replace(tzinfo=IST)
        end_ts = datetime.combine(
            session_date,
            self._parse_time(end_time, close_t),
        ).replace(tzinfo=IST)

        # Slice the replay window UPFRONT (both bounds): everything outside
        # it can never be drained, and cutting it before the sort keeps the
        # loaded frame identical even when the source file is still being
        # appended by a concurrent live session.
        df = df[(df["_ts"] >= start_ts) & (df["_ts"] <= end_ts)].reset_index(drop=True)
        self._ticks = df
        if self._ticks.empty:
            raise ValueError(
                f"ticks file {path} has no ticks inside the replay window "
                f"[{start_ts:%H:%M:%S}, {end_ts:%H:%M:%S}]"
            )
        self._index = 0
        # Align the first drain window to the first tick's minute (exclusive
        # end boundary) so every drain releases exactly ONE complete minute
        # of ticks. Splitting a minute across drains would let the driver's
        # wall-clock flush_expired finalize a bucket before its minute's
        # ticks all arrived (live delivers a minute's ticks together).
        if not self._ticks.empty:
            first_minute = self._ticks["_ts"].iloc[0].floor("1min")
            self._sim_now = max(start_ts, first_minute)
        else:
            self._sim_now = start_ts
        self._end_ts = end_ts
        self._exhausted = self._ticks.empty
        self._fatal_error: Optional[str] = None
        self._started = False
        self._stopped = False
        self._drain_calls = 0
        self._delivered = 0
        self._skipped = int(bad_nan.sum())

        self._log(
            f"[historical] tick source ready | file={path} | ticks={len(self._ticks)} "
            f"(skipped={self._skipped}) | session={session_date} {start_ts:%H:%M}->"
            f"{end_ts:%H:%M} | speed={self.speed:g}x"
        )

    # ------------------------------------------------------------------
    # client interface (duck-typed, consumed by LiveFeedDriver)
    # ------------------------------------------------------------------
    @property
    def running(self) -> bool:
        return self._started and not self._stopped and not self._exhausted

    @property
    def fatal_error(self) -> Optional[str]:
        return self._fatal_error

    def start(self) -> None:
        self._started = True

    def stop(self) -> None:
        self._stopped = True

    def join(self, timeout: Optional[float] = None) -> None:
        return None

    def drain(self, max_items: Optional[int] = None) -> List[LiveTick]:
        if self._stopped or self._exhausted:
            return []

        window_end = self._sim_now + timedelta(minutes=1)
        out: List[LiveTick] = []
        while self._index < len(self._ticks):
            ts = self._ticks["_ts"].iloc[self._index]
            if ts >= window_end:  # exclusive: one complete minute per drain
                break
            row = self._ticks.iloc[self._index]
            self._index += 1
            out.append(self._make_tick(row, ts))
            self._advance_clock(ts)

        self._sim_now = window_end
        self._drain_calls += 1
        self._delivered += len(out)
        # Advance the clock to the end of the drained minute even when it had
        # no ticks, so "now" keeps up with simulated time (and per-scan
        # timestamped filenames stay unique per minute).
        self._advance_clock(self._sim_now)

        if self._sim_now >= self._end_ts:
            self._exhausted = True
        elif self.speed > 0:
            # One simulated minute per drain call: pace it at the configured
            # speed (60x -> 1 real second per simulated minute).
            _time.sleep(60.0 / self.speed)
        return out

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _parse_time(value, default: time) -> time:
        raw = str(value or "").strip()
        if not raw:
            return default
        for fmt in ("%H:%M", "%H:%M:%S"):
            try:
                return datetime.strptime(raw, fmt).time()
            except ValueError:
                continue
        return default

    @staticmethod
    def _make_tick(row, exchange_ts: datetime) -> LiveTick:
        recv = _to_ist(row.get("recv_ts_ist")) or exchange_ts
        return LiveTick(
            recv_ts_ist=pd.Timestamp(recv),
            exchange_ts=pd.Timestamp(exchange_ts),
            ltp=float(row["_ltp"]),
            ltq=None,
            open_day=None,
            high_day=None,
            low_day=None,
            close_prev=None,
            packet_type=str(row.get("packet_type") or "Quote Data"),
            exchange_ts_valid=True,
        )

    def _advance_clock(self, value) -> None:
        """Advance the injected replay clock (monotonic set_now, no-op on
        RealClock) to the simulated timestamp ``value``."""
        if self._clock is None:
            return
        try:
            self._clock.set_now(value)
        except Exception:  # clock quirks must never break tick delivery
            _source_log.warning("[historical] clock advance failed for %s", value)

    def _log(self, message: str) -> None:
        if self._logger is not None:
            try:
                self._logger(message)
                return
            except Exception:
                pass
        _source_log.info(message)
        print(f"  [HISTORICAL] {message}")
