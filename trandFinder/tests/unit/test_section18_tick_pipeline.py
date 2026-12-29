"""Section 18 unit tests: tick normalization, stream guard, feed health.

Covers 18.2 (real-time market data processing) and 18.9 (live data failure
handling): exchange-time resolution never fabricates event time, the strict
guard rejects unresolvable exchange timestamps, dedup/out-of-order handling is
deterministic, and the feed-health state machine blocks new signals only when
the feed is STALE/RECOVERING while always preserving positions.
"""

from __future__ import annotations

import pandas as pd
import pytest

from trading_engine.market_data.feed_client import LiveTick
from trading_engine.market_data.feed_health import FeedHealthMonitor, FeedState
from trading_engine.market_data.tick_normalizer import (
    TickNormalizer,
    TickStreamGuard,
    resolve_exchange_ts,
)
from trading_engine.utils.timezone import IST

IST_TS = lambda h, m, s=0: pd.Timestamp(f"2026-12-21 {h:02d}:{m:02d}:{s:02d}").tz_localize(IST)


# ---------------------------------------------------------------------------
# exchange-time resolution (never the local clock as event time)
# ---------------------------------------------------------------------------
class TestResolveExchangeTs:
    def test_time_only_ist_wins_when_closest(self):
        recv = IST_TS(9, 30, 30)
        ts, valid = resolve_exchange_ts("09:30:20", recv)
        assert valid and ts == IST_TS(9, 30, 20)

    def test_time_only_utc_when_ist_implausible(self):
        # recv 15:30:30 IST; LTT 09:30:20 as IST would be 6h10m old (outside
        # the 6h window) while the UTC reading is 15:00:20 IST.
        recv = IST_TS(15, 30, 30)
        ts, valid = resolve_exchange_ts("09:30:20", recv)
        assert valid and ts == IST_TS(15, 0, 20)

    def test_full_naive_iso(self):
        recv = IST_TS(9, 31, 5)
        ts, valid = resolve_exchange_ts("2026-12-21T09:31:00", recv)
        assert valid and ts == IST_TS(9, 31, 0)

    def test_iso_with_z_and_fraction(self):
        recv = IST_TS(15, 1, 5)
        ts, valid = resolve_exchange_ts("2026-12-21T09:31:00.500Z", recv)
        assert valid and ts == IST_TS(15, 1, 0) + pd.Timedelta(milliseconds=500)

    def test_unresolvable_falls_back_invalid(self):
        recv = IST_TS(9, 30, 0)
        ts, valid = resolve_exchange_ts("not-a-time", recv)
        assert not valid and ts == recv

    def test_empty_ltt_invalid(self):
        recv = IST_TS(9, 30, 0)
        ts, valid = resolve_exchange_ts("", recv)
        assert not valid and ts == recv


def _live_tick(valid=True, ts=None, ltp=100.0) -> LiveTick:
    return LiveTick(
        recv_ts_ist=ts or IST_TS(9, 30, 0),
        exchange_ts=ts or IST_TS(9, 30, 0),
        ltp=ltp, volume_cum=1000.0, ltq=10.0,
        open_day=None, high_day=None, low_day=None, close_prev=None,
        packet_type="Quote Data", exchange_ts_valid=valid,
    )


class TestTickNormalizer:
    def test_strict_rejects_missing_exchange_time(self):
        norm = TickNormalizer(strict_exchange_time=True)
        dec = norm.normalize({"ltp": 100.0, "LTT": None}, recv_ts=IST_TS(9, 30, 0))
        assert not dec.accepted and dec.reason == "exchange_ts_invalid"

    def test_non_strict_accepts_with_validity_flag(self):
        norm = TickNormalizer(strict_exchange_time=False)
        dec = norm.normalize({"ltp": 100.0, "LTT": None}, recv_ts=IST_TS(9, 30, 0))
        assert dec.accepted
        assert dec.tick.exchange_ts_valid is False
        assert dec.tick.exchange_ts == IST_TS(9, 30, 0)

    def test_live_tick_with_valid_exchange_ts(self):
        norm = TickNormalizer(strict_exchange_time=True)
        dec = norm.normalize(_live_tick(valid=True))
        assert dec.accepted and dec.tick.exchange_ts_valid

    def test_live_tick_invalid_exchange_ts_rejected(self):
        norm = TickNormalizer(strict_exchange_time=True)
        dec = norm.normalize(_live_tick(valid=False))
        assert not dec.accepted and dec.reason == "exchange_ts_invalid"

    def test_invalid_ltp_rejected(self):
        norm = TickNormalizer(strict_exchange_time=False)
        dec = norm.normalize(_live_tick(valid=True, ltp=0.0))
        assert not dec.accepted and dec.reason == "invalid_ltp"

    def test_dict_input_resolves_ltt(self):
        norm = TickNormalizer(strict_exchange_time=True)
        dec = norm.normalize(
            {"ltp": 100.0, "LTT": "09:30:10", "volume": 500.0},
            recv_ts=IST_TS(9, 30, 12),
        )
        assert dec.accepted
        assert dec.tick.exchange_ts == IST_TS(9, 30, 10)


class TestTickStreamGuard:
    def test_dedup_same_tick(self):
        guard = TickStreamGuard()
        tick = _live_tick()
        assert guard.observe(tick).accepted
        dec = guard.observe(tick)
        assert not dec.accepted and dec.reason == "duplicate"
        assert guard.duplicates == 1

    def test_out_of_order_rejected(self):
        guard = TickStreamGuard()
        assert guard.observe(_live_tick(ts=IST_TS(9, 31, 0))).accepted
        dec = guard.observe(_live_tick(ts=IST_TS(9, 30, 0), ltp=101.0))
        assert not dec.accepted and dec.reason == "out_of_order"
        assert guard.out_of_order == 1

    def test_equal_timestamp_new_price_accepted(self):
        guard = TickStreamGuard()
        assert guard.observe(_live_tick(ltp=100.0)).accepted
        assert guard.observe(_live_tick(ltp=100.5)).accepted  # same ts, new ltp
        assert guard.accepted == 2

    def test_rejected_counts_and_stats(self):
        guard = TickStreamGuard()
        guard.observe(_live_tick(valid=False))
        guard.observe(_live_tick(ltp=0.0))
        stats = guard.stats()
        assert stats["rejected"] == 2
        assert stats["invalid_exchange_time"] == 1
        assert stats["invalid_ltp"] == 1


# ---------------------------------------------------------------------------
# feed health state machine (18.9)
# ---------------------------------------------------------------------------
class FakeClock:
    def __init__(self, ts):
        self._ts = ts

    def now(self):
        return self._ts

    def advance(self, seconds: float):
        self._ts = self._ts + pd.Timedelta(seconds=seconds)


class TestFeedHealth:
    def _monitor(self, timeout=30.0):
        clock = FakeClock(IST_TS(9, 30, 0))
        return FeedHealthMonitor(stale_timeout_sec=timeout, clock=clock.now), clock

    def test_healthy_until_degraded_then_stale(self):
        m, clock = self._monitor()
        assert m.observe_tick(None, now=clock.now()) == FeedState.HEALTHY
        assert m.can_open_new_signals(clock.now()) is True
        clock.advance(20)  # 20s >= 50% of 30s
        assert m.evaluate(clock.now()) == FeedState.DEGRADED
        # DEGRADED only flags the feed: signals still allowed.
        assert m.can_open_new_signals(clock.now()) is True
        clock.advance(12)  # 32s >= timeout
        assert m.evaluate(clock.now()) == FeedState.STALE
        assert m.can_open_new_signals(clock.now()) is False

    def test_stale_preserves_positions_and_recovers(self):
        m, clock = self._monitor()
        m.observe_tick(None, now=clock.now())
        clock.advance(31)
        m.evaluate(clock.now())
        snap = m.snapshot(clock.now())
        assert snap.state == FeedState.STALE.value
        assert snap.positions_preserved is True
        assert snap.allow_new_signals is False
        # fresh tick -> RECOVERING (still blocked)
        m.observe_tick(None, now=clock.now())
        assert m.state == FeedState.RECOVERING
        assert m.can_open_new_signals(clock.now()) is False
        # reconciliation completes -> HEALTHY again
        assert m.resume(reconciled=True) is True
        assert m.state == FeedState.HEALTHY
        assert m.can_open_new_signals(clock.now()) is True
        assert m.resumed_episodes == 1
        assert m.stale_episodes == 1

    def test_resume_requires_recovering(self):
        m, clock = self._monitor()
        m.observe_tick(None, now=clock.now())
        assert m.resume(reconciled=True) is False  # HEALTHY, nothing to resume
        assert m.state == FeedState.HEALTHY

    def test_disconnect_enters_stale(self):
        m, clock = self._monitor()
        m.observe_tick(None, now=clock.now())
        m.on_disconnect(now=clock.now())
        assert m.state == FeedState.STALE
        assert m.reconnects == 1

    def test_invalid_tick_only_counts(self):
        m, clock = self._monitor()
        m.observe_tick(None, now=clock.now())
        m.observe_invalid()
        assert m.invalid_ticks == 1
        assert m.state == FeedState.HEALTHY
