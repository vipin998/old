"""Unit tests for the shared per-scan snapshot (75Seconds §4.2)."""

from __future__ import annotations

from dataclasses import replace

import pandas as pd
import pytest

from tests.conftest import FakeHistoricalRepository, read_csv_no_meta

from trading_engine.candles.store import LiveBarStore
from trading_engine.execution.scan_snapshot import (
    MtfVariantKey,
    SnapshotManager,
    anchor_variant_key,
    resample_ohlcv,
)
from trading_engine.market_data.live_repository import LiveFeedRepository
from trading_engine.models import BacktestConfig, TimeFrame
from trading_engine.utils.guards import isolate_ohlcv


@pytest.fixture
def snapshot_repo(tmp_path):
    from tests.conftest import FIXTURES

    cfg = BacktestConfig(
        symbol="NIFTY", start_date="2026-12-11", end_date="2026-12-21",
        selected_timeframes=list(TimeFrame.optimizer_set()),
    )
    warmup = read_csv_no_meta(FIXTURES / "warmup_1m.csv")
    bars = read_csv_no_meta(FIXTURES / "bars_1m.csv")
    store = LiveBarStore(str(tmp_path), config=cfg, logger=None)
    repo = LiveFeedRepository(
        historical_repo=FakeHistoricalRepository(warmup),
        bar_store=store, config=cfg,
    )
    repo.seed_warmup(warmup, persist=False)
    for row in bars.to_dict(orient="records"):
        store.append_bar(row)
    return cfg, repo, store, bars


def test_freeze_matches_legacy_frame_build(snapshot_repo):
    cfg, repo, _store, _bars = snapshot_repo
    snapshot = SnapshotManager().freeze(repo, cfg, live_mode=False)
    base_1m = repo.fetch_intraday("2026-12-11", "2026-12-21", 1, config=cfg)
    base_1h = repo.fetch_intraday("2026-12-11", "2026-12-21", 60, config=cfg)
    base_1d = repo.fetch_daily("2026-12-11", "2026-12-21", config=cfg)

    expect = {}
    for name, rule in [("1min", None), ("2min", "2min"), ("3min", "3min"),
                       ("5min", "5min"), ("10min", "10min"), ("15min", "15min"),
                       ("30min", "30min")]:
        expect[name] = isolate_ohlcv(base_1m, cfg) if rule is None else resample_ohlcv(base_1m, rule)
    expect["1h"] = isolate_ohlcv(base_1h, cfg)
    expect["4h"] = resample_ohlcv(base_1h, "4h")
    expect["1d"] = isolate_ohlcv(base_1d, cfg)
    assert set(snapshot.frames) == set(expect)
    for name in expect:
        pd.testing.assert_frame_equal(
            snapshot.frames[name].reset_index(drop=True),
            expect[name].reset_index(drop=True),
            check_exact=True,
        )
    assert snapshot.minutes_1m == len(base_1m)
    assert snapshot.minutes_1h == len(base_1h) * 60
    assert snapshot.minutes_1d == len(base_1d) * 1440
    assert snapshot.revision.mode == "LIVE"


def test_revision_changes_when_new_bar_arrives(snapshot_repo):
    cfg, repo, store, _bars = snapshot_repo
    first = SnapshotManager().freeze(repo, cfg, live_mode=False)
    store.append_bar({
        "datetime": "2026-12-21 15:31:00+05:30",
        "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 1.0,
    })
    second = SnapshotManager().freeze(repo, cfg, live_mode=False)
    assert first.rev_id != second.rev_id
    assert second.revision.live_bars == first.revision.live_bars + 1


def test_inflight_snapshot_isolated_from_new_bars(snapshot_repo):
    cfg, repo, store, _bars = snapshot_repo
    snapshot = SnapshotManager().freeze(repo, cfg, live_mode=False)
    frozen_len = len(snapshot.frames["1min"])
    store.append_bar({
        "datetime": "2026-12-21 15:32:00+05:30",
        "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 1.0,
    })
    assert len(snapshot.frames["1min"]) == frozen_len
    fresh = SnapshotManager().freeze(repo, cfg, live_mode=False)
    assert len(fresh.frames["1min"]) == frozen_len + 1


def test_frame_copies_are_mutation_isolated(snapshot_repo):
    cfg, repo, _store, _bars = snapshot_repo
    snapshot = SnapshotManager().freeze(repo, cfg, live_mode=False)
    a = snapshot.get_frame("1min", cfg)
    b = snapshot.get_frame("1min", cfg)
    a["close"] = -1.0
    assert b["close"].iloc[0] != -1.0
    assert snapshot.frames["1min"]["close"].iloc[0] != -1.0


def test_serialization_roundtrip_exact(snapshot_repo, tmp_path):
    cfg, repo, _store, _bars = snapshot_repo
    snapshot = SnapshotManager().freeze(repo, cfg, live_mode=False)
    path = tmp_path / "snap.pkl"
    snapshot.to_pickle(str(path))
    loaded = SnapshotManager().load_snapshot(str(path))
    loaded.assert_frames_equal(snapshot)
    assert loaded.rev_id == snapshot.rev_id
    assert loaded.minutes_1m == snapshot.minutes_1m


def test_anchor_variant_key_isolates_presets():
    from trading_engine.risk.presets import apply_preset_feature_overrides

    base = BacktestConfig(symbol="NIFTY", start_date="2026-12-01", end_date="2026-12-24")
    legacy = apply_preset_feature_overrides(base, "1", live=True)
    preset32 = apply_preset_feature_overrides(base, "32", live=True)
    key_legacy = anchor_variant_key(legacy)
    key_32 = anchor_variant_key(preset32)
    assert key_legacy != key_32
    assert key_legacy.anchor_1m_primary == "5min"  # live envelope
    assert key_32.anchor_1m_primary == "5min"
    assert key_32.anchor_1m_secondary == "15min"
    assert key_32.slope_mode == "atr"
    assert key_32.strength_mode == "rolling"
    assert key_legacy.slope_mode == "degrees"


def test_mtf_variant_key_is_hashable():
    key = MtfVariantKey("degrees", 0.10, "global", 12, "15min", "1h", "backward", True, 1)
    assert hash(key) == hash(key)
    assert {key: 1}[key] == 1
