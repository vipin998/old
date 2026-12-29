"""Unit tests for early-entry mode (EARLY_ENTRY_MODE env + parsing helpers).

Early-entry mode relaxes the TF minimum-bars gate with a time-based floor so
morning trends can be ranked/published shortly after the open. It is OFF by
default; enabling it changes ONLY ``tf_min_bars`` and
``tf_skip_on_insufficient_data``.
"""

from __future__ import annotations

import pytest

from trading_engine.market_data.live_repository import (
    EARLY_TF_MIN_BARS,
    _parse_tf_min_bars,
    apply_live_feed_env_overrides,
)
from trading_engine.models import BacktestConfig


def _cfg() -> BacktestConfig:
    return BacktestConfig(symbol="NIFTY", start_date="2026-01-01",
                          end_date="2026-01-31")


def test_off_by_default(monkeypatch) -> None:
    monkeypatch.delenv("EARLY_ENTRY_MODE", raising=False)
    monkeypatch.delenv("EARLY_TF_MIN_BARS", raising=False)
    out = apply_live_feed_env_overrides(_cfg())
    assert out.tf_min_bars == {"1": 100, "5": 30, "15": 15, "60": 5, "240": 3, "1D": 2}
    assert out.tf_skip_on_insufficient_data is True


def test_early_mode_relaxes_gates(monkeypatch) -> None:
    monkeypatch.setenv("EARLY_ENTRY_MODE", "1")
    monkeypatch.delenv("EARLY_TF_MIN_BARS", raising=False)
    out = apply_live_feed_env_overrides(_cfg())
    assert out.tf_min_bars == EARLY_TF_MIN_BARS
    assert out.tf_skip_on_insufficient_data is False


def test_early_mode_custom_floor(monkeypatch) -> None:
    monkeypatch.setenv("EARLY_ENTRY_MODE", "true")
    monkeypatch.setenv("EARLY_TF_MIN_BARS", "1=15,2=7,5=5,15=1")
    out = apply_live_feed_env_overrides(_cfg())
    assert out.tf_min_bars == {"1": 15, "2": 7, "5": 5, "15": 1}
    assert out.tf_skip_on_insufficient_data is False


def test_parse_helper_handles_bad_parts() -> None:
    assert _parse_tf_min_bars("") == {}
    assert _parse_tf_min_bars("1=30,5=6,banana,9=x") == {"1": 30, "5": 6}
    assert _parse_tf_min_bars("1D=2") == {"1D": 2}


@pytest.mark.parametrize("raw", ["1", "true", "yes", "Y", "on"])
def test_early_mode_truthy_values(monkeypatch, raw) -> None:
    monkeypatch.setenv("EARLY_ENTRY_MODE", raw)
    monkeypatch.delenv("EARLY_TF_MIN_BARS", raising=False)
    out = apply_live_feed_env_overrides(_cfg())
    assert out.tf_skip_on_insufficient_data is False


def test_forming_bar_preview_is_never_confirmed(monkeypatch) -> None:
    import pandas as pd

    import trading_engine.utils.timezone as tz
    from trading_engine.strategies.early_entry import EarlyEntryStateMachine
    from trading_engine.utils.guards import identify_forming_bars

    now = pd.Timestamp("2026-01-05 09:30:30").tz_localize("Asia/Kolkata")
    monkeypatch.setattr(tz, "ist_now", lambda: now)
    cfg = BacktestConfig(
        symbol="NIFTY",
        start_date="2026-01-05",
        end_date="2026-01-05",
        live_mode=True,
    )
    bars = pd.DataFrame(
        {"datetime": pd.to_datetime(["2026-01-05 09:30:00+05:30"])}
    )
    marked = identify_forming_bars(bars, 1, config=cfg)
    assert bool(marked.loc[0, "is_forming"]) is True

    # A provisional preview on the still-forming bar can only arm/trigger;
    # it never reaches CONFIRMED until a completed candle confirms it.
    machine = EarlyEntryStateMachine(
        symbol="NIFTY",
        timeframe="1min",
        allow_provisional=True,
        expiry_bars=3,
        enabled=True,
    )
    snap = {
        "datetime": now,
        "close": 95.0,
        "early_score": 0.30,
        "direction_bias": 1,
        "atr": 10.0,
        "prior_high": 100.0,
        "prior_low": 80.0,
        "ema_fast": 96.0,
        "ema_slow": 95.0,
        "regime": "TRANSITION",
        "ready_confirmed": True,
        "ready_early": True,
        "ready": True,
    }
    machine.on_update(snap, completed=True)  # READY
    preview = machine.on_update(dict(snap, close=101.0), completed=False)
    assert [e.state for e in preview] == ["TRIGGERED"]
    assert preview[0].provisional is True
    assert preview[0].completed_candle is False
    assert all(e.state != "CONFIRMED" for e in preview)
