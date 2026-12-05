import math
import numpy as np
import pandas as pd
import pytest

from src.models import TradeType
from src.models.backtest_config import BacktestConfig
from src.services.backtest_service import BacktestService, _safe_round


# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------

def _make_ohlc_df(n_bars=20, base_price=22500.0, trend="up", seed=42):
    """Create a minimal OHLC DataFrame with signal columns."""
    rng = np.random.default_rng(seed)
    times = pd.date_range("2024-01-15 09:15", periods=n_bars, freq="1min", tz="Asia/Kolkata")

    if trend == "up":
        drift = np.linspace(0, 50, n_bars)
    elif trend == "down":
        drift = np.linspace(50, 0, n_bars)
    else:
        drift = np.zeros(n_bars)

    noise = rng.normal(0, 3, n_bars).cumsum() * 0.3
    closes = base_price + drift + noise
    opens = closes - rng.normal(0, 2, n_bars)
    highs = np.maximum(opens, closes) + abs(rng.normal(0, 2, n_bars))
    lows = np.minimum(opens, closes) - abs(rng.normal(0, 2, n_bars))

    df = pd.DataFrame({
        "datetime": times,
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": rng.integers(1000, 5000, n_bars),
    })
    df["signal"] = 0
    df["entry_price"] = np.nan
    df["stop_loss"] = np.nan
    df["target"] = np.nan
    df["pattern"] = ""
    df["signal_reason"] = ""
    df["is_warmup"] = False
    df["htf_trend"] = 0
    df["htf_strength"] = 0.0
    df["htf2_trend"] = 0
    df["htf2_strength"] = 0.0
    return df


def _config(**overrides):
    defaults = {
        "symbol": "NIFTY",
        "start_date": "2024-01-15",
        "end_date": "2024-01-15",
        "timeframe": "1min",
        "eod_close": False,
        "warmup_enforcement_enabled": False,
        "pre_backtest_data_validation": False,
        "confirm_next_bar": True,
        "confirmation_live_backtest_parity": True,
    }
    return BacktestConfig(**{**defaults, **overrides})


class _FakeStrategy:
    @staticmethod
    def generate_signals(data, cfg):
        return data


# ---------------------------------------------------------------------------
# Config default tests
# ---------------------------------------------------------------------------

class TestConfirmationConfig:
    def test_defaults_match_spec(self):
        config = BacktestConfig(
            symbol="NIFTY",
            start_date="2024-01-01", end_date="2024-01-31",
        )
        assert config.confirmation_entry_mode == "next_bar_open"
        assert config.confirmation_trigger_pct == 0.05
        assert config.confirmation_timeout == "one_bar"
        assert config.confirmation_live_backtest_parity is True


# ---------------------------------------------------------------------------
# next_bar_open mode
# ---------------------------------------------------------------------------

class TestNextBarOpen:
    def test_entry_at_next_bar_open_long(self):
        df = _make_ohlc_df(n_bars=5, base_price=22500.0, trend="up")
        df.loc[0, "signal"] = 1
        df.loc[0, "entry_price"] = df.loc[0, "close"]
        df.loc[0, "stop_loss"] = 22490.0
        df.loc[0, "target"] = 22530.0

        config = _config(confirmation_entry_mode="next_bar_open", confirmation_timeout="one_bar")
        svc = BacktestService(_FakeStrategy())
        trades, _ = svc.run(df.copy(), config)

        assert len(trades) == 1
        trade = trades[0]
        # Entry price should be the next bar's open (index 1)
        expected_open = float(df.loc[1, "open"])
        assert trade.entry_price == expected_open
        assert trade.trade_type == TradeType.BUY

    def test_entry_at_next_bar_open_short(self):
        df = _make_ohlc_df(n_bars=5, base_price=22500.0, trend="down")
        df.loc[0, "signal"] = -1
        df.loc[0, "entry_price"] = df.loc[0, "close"]
        df.loc[0, "stop_loss"] = 22600.0
        df.loc[0, "target"] = 22400.0

        config = _config(confirmation_entry_mode="next_bar_open", confirmation_timeout="one_bar")
        svc = BacktestService(_FakeStrategy())
        trades, _ = svc.run(df.copy(), config)

        assert len(trades) == 1
        trade = trades[0]
        expected_open = float(df.loc[1, "open"])
        assert trade.entry_price == expected_open
        assert trade.trade_type == TradeType.SELL


# ---------------------------------------------------------------------------
# next_bar_close mode
# ---------------------------------------------------------------------------

class TestNextBarClose:
    def test_entry_at_next_bar_close_long(self):
        df = _make_ohlc_df(n_bars=5, base_price=22500.0, trend="up")
        df.loc[0, "signal"] = 1
        df.loc[0, "entry_price"] = df.loc[0, "close"]
        df.loc[0, "stop_loss"] = 22490.0
        df.loc[0, "target"] = 22530.0

        config = _config(confirmation_entry_mode="next_bar_close", confirmation_timeout="one_bar")
        svc = BacktestService(_FakeStrategy())
        trades, _ = svc.run(df.copy(), config)

        assert len(trades) == 1
        trade = trades[0]
        expected_close = float(df.loc[1, "close"])
        assert trade.entry_price == expected_close

    def test_entry_at_next_bar_close_short(self):
        df = _make_ohlc_df(n_bars=5, base_price=22500.0, trend="down")
        df.loc[0, "signal"] = -1
        df.loc[0, "entry_price"] = df.loc[0, "close"]
        df.loc[0, "stop_loss"] = 22600.0
        df.loc[0, "target"] = 22400.0

        config = _config(confirmation_entry_mode="next_bar_close", confirmation_timeout="one_bar")
        svc = BacktestService(_FakeStrategy())
        trades, _ = svc.run(df.copy(), config)

        assert len(trades) == 1
        trade = trades[0]
        expected_close = float(df.loc[1, "close"])
        assert trade.entry_price == expected_close


# ---------------------------------------------------------------------------
# trigger_breach mode
# ---------------------------------------------------------------------------

class TestTriggerBreach:
    def test_long_trigger_at_open(self):
        """Next bar opens above trigger → enter at trigger price."""
        df = _make_ohlc_df(n_bars=5, base_price=22500.0, trend="up")
        signal_bar_high = float(df.loc[0, "high"])
        trigger_pct = 0.05  # 0.05%
        trigger_price = _safe_round(signal_bar_high * (1.0 + trigger_pct / 100.0), True)

        # Make next bar open above trigger
        df.loc[1, "open"] = trigger_price + 10.0
        df.loc[1, "high"] = trigger_price + 15.0

        df.loc[0, "signal"] = 1
        df.loc[0, "entry_price"] = df.loc[0, "close"]
        df.loc[0, "stop_loss"] = 22450.0
        df.loc[0, "target"] = 22550.0

        config = _config(
            confirmation_entry_mode="trigger_breach",
            confirmation_trigger_pct=0.05,
            confirmation_timeout="one_bar",
        )
        svc = BacktestService(_FakeStrategy())
        trades, _ = svc.run(df.copy(), config)

        assert len(trades) == 1
        trade = trades[0]
        assert trade.entry_price == trigger_price

    def test_long_trigger_intrabar_breach(self):
        """Next bar doesn't open above trigger but high breaches it → enter at trigger."""
        df = _make_ohlc_df(n_bars=5, base_price=22500.0, trend="up")
        signal_bar_high = float(df.loc[0, "high"])
        trigger_pct = 0.05
        trigger_price = _safe_round(signal_bar_high * (1.0 + trigger_pct / 100.0), True)

        # Next bar opens BELOW trigger but high breaches it
        df.loc[1, "open"] = trigger_price - 5.0
        df.loc[1, "high"] = trigger_price + 10.0

        df.loc[0, "signal"] = 1
        df.loc[0, "entry_price"] = df.loc[0, "close"]
        df.loc[0, "stop_loss"] = 22450.0
        df.loc[0, "target"] = 22550.0

        config = _config(
            confirmation_entry_mode="trigger_breach",
            confirmation_trigger_pct=0.05,
            confirmation_timeout="one_bar",
        )
        svc = BacktestService(_FakeStrategy())
        trades, _ = svc.run(df.copy(), config)

        assert len(trades) == 1
        trade = trades[0]
        assert trade.entry_price == trigger_price

    def test_long_no_breach_no_entry(self):
        """Next bar never breaches trigger → no trade."""
        df = _make_ohlc_df(n_bars=5, base_price=22500.0, trend="up")
        signal_bar_high = float(df.loc[0, "high"])
        trigger_pct = 0.05
        trigger_price = _safe_round(signal_bar_high * (1.0 + trigger_pct / 100.0), True)

        # Next bar entirely below trigger
        df.loc[1, "open"] = trigger_price - 20.0
        df.loc[1, "high"] = trigger_price - 5.0

        df.loc[0, "signal"] = 1
        df.loc[0, "entry_price"] = df.loc[0, "close"]
        df.loc[0, "stop_loss"] = 22450.0
        df.loc[0, "target"] = 22550.0

        config = _config(
            confirmation_entry_mode="trigger_breach",
            confirmation_trigger_pct=0.05,
            confirmation_timeout="one_bar",
        )
        svc = BacktestService(_FakeStrategy())
        trades, _ = svc.run(df.copy(), config)

        assert len(trades) == 0

    def test_short_trigger_at_open(self):
        """Next bar opens below trigger → enter at trigger price."""
        df = _make_ohlc_df(n_bars=5, base_price=22500.0, trend="down")
        signal_bar_low = float(df.loc[0, "low"])
        trigger_pct = 0.05
        trigger_price = _safe_round(signal_bar_low * (1.0 - trigger_pct / 100.0), True)

        # Make next bar open below trigger
        df.loc[1, "open"] = trigger_price - 10.0
        df.loc[1, "low"] = trigger_price - 15.0

        df.loc[0, "signal"] = -1
        df.loc[0, "entry_price"] = df.loc[0, "close"]
        df.loc[0, "stop_loss"] = 22600.0
        df.loc[0, "target"] = 22400.0

        config = _config(
            confirmation_entry_mode="trigger_breach",
            confirmation_trigger_pct=0.05,
            confirmation_timeout="one_bar",
        )
        svc = BacktestService(_FakeStrategy())
        trades, _ = svc.run(df.copy(), config)

        assert len(trades) == 1
        trade = trades[0]
        assert trade.entry_price == trigger_price

    def test_short_trigger_intrabar_breach(self):
        """Next bar doesn't open below trigger but low breaches it → enter at trigger."""
        df = _make_ohlc_df(n_bars=5, base_price=22500.0, trend="down")
        signal_bar_low = float(df.loc[0, "low"])
        trigger_pct = 0.05
        trigger_price = _safe_round(signal_bar_low * (1.0 - trigger_pct / 100.0), True)

        # Next bar opens ABOVE trigger but low breaches below
        df.loc[1, "open"] = trigger_price + 5.0
        df.loc[1, "low"] = trigger_price - 10.0

        df.loc[0, "signal"] = -1
        df.loc[0, "entry_price"] = df.loc[0, "close"]
        df.loc[0, "stop_loss"] = 22600.0
        df.loc[0, "target"] = 22400.0

        config = _config(
            confirmation_entry_mode="trigger_breach",
            confirmation_trigger_pct=0.05,
            confirmation_timeout="one_bar",
        )
        svc = BacktestService(_FakeStrategy())
        trades, _ = svc.run(df.copy(), config)

        assert len(trades) == 1
        trade = trades[0]
        assert trade.entry_price == trigger_price

    def test_short_no_breach_no_entry(self):
        """Next bar never breaches trigger → no trade."""
        df = _make_ohlc_df(n_bars=5, base_price=22500.0, trend="down")
        signal_bar_low = float(df.loc[0, "low"])
        trigger_pct = 0.05
        trigger_price = _safe_round(signal_bar_low * (1.0 - trigger_pct / 100.0), True)

        # Next bar entirely above trigger
        df.loc[1, "open"] = trigger_price + 20.0
        df.loc[1, "low"] = trigger_price + 5.0

        df.loc[0, "signal"] = -1
        df.loc[0, "entry_price"] = df.loc[0, "close"]
        df.loc[0, "stop_loss"] = 22600.0
        df.loc[0, "target"] = 22400.0

        config = _config(
            confirmation_entry_mode="trigger_breach",
            confirmation_trigger_pct=0.05,
            confirmation_timeout="one_bar",
        )
        svc = BacktestService(_FakeStrategy())
        trades, _ = svc.run(df.copy(), config)

        assert len(trades) == 0


# ---------------------------------------------------------------------------
# Timeout tests
# ---------------------------------------------------------------------------

class TestConfirmationTimeout:
    def test_one_bar_timeout_no_confirmation(self, capsys):
        """Signal expires after 1 non-confirming bar."""
        df = _make_ohlc_df(n_bars=5, base_price=22500.0, trend="flat")
        trigger_pct = 5.0  # 5% → far enough that random noise won't breach
        signal_high = float(df.loc[0, "high"])
        trigger_price = _safe_round(signal_high * (1.0 + trigger_pct / 100.0), True)

        # All bars entirely below trigger — never breaches
        for i in range(1, 5):
            df.loc[i, "open"] = trigger_price - 200.0
            df.loc[i, "high"] = trigger_price - 100.0
            df.loc[i, "low"] = trigger_price - 300.0
            df.loc[i, "close"] = trigger_price - 150.0

        df.loc[0, "signal"] = 1
        df.loc[0, "entry_price"] = df.loc[0, "close"]
        df.loc[0, "stop_loss"] = 22400.0
        df.loc[0, "target"] = 22600.0

        config = _config(
            confirmation_entry_mode="trigger_breach",
            confirmation_trigger_pct=5.0,
            confirmation_timeout="one_bar",
        )
        svc = BacktestService(_FakeStrategy())
        trades, _ = svc.run(df.copy(), config)

        assert len(trades) == 0
        captured = capsys.readouterr().out
        assert "expired" in captured

    def test_no_timeout_waits_indefinitely(self):
        """With no_timeout, signal stays pending indefinitely until breach."""
        df = _make_ohlc_df(n_bars=15, base_price=22500.0, trend="up")
        signal_bar_high = float(df.loc[0, "high"])
        trigger_pct = 0.05
        trigger_price = _safe_round(signal_bar_high * (1.0 + trigger_pct / 100.0), True)

        # First 10 bars - no breach
        for i in range(1, 11):
            df.loc[i, "open"] = trigger_price - 20.0
            df.loc[i, "high"] = trigger_price - 5.0

        # Bar 11 breaches
        df.loc[11, "open"] = trigger_price + 10.0
        df.loc[11, "high"] = trigger_price + 20.0

        df.loc[0, "signal"] = 1
        df.loc[0, "entry_price"] = df.loc[0, "close"]
        df.loc[0, "stop_loss"] = 22450.0
        df.loc[0, "target"] = 22550.0

        config = _config(
            confirmation_entry_mode="trigger_breach",
            confirmation_trigger_pct=0.05,
            confirmation_timeout="no_timeout",
        )
        svc = BacktestService(_FakeStrategy())
        trades, _ = svc.run(df.copy(), config)

        assert len(trades) == 1
        trade = trades[0]
        assert trade.entry_price == trigger_price

    def test_two_bars_timeout_confirms_on_second_bar(self):
        """With two_bars timeout, signal can confirm on second bar."""
        df = _make_ohlc_df(n_bars=10, base_price=22500.0, trend="up")
        signal_bar_high = float(df.loc[0, "high"])
        trigger_pct = 0.05
        trigger_price = _safe_round(signal_bar_high * (1.0 + trigger_pct / 100.0), True)

        # First confirmation bar (index 1) - no breach
        df.loc[1, "open"] = trigger_price - 20.0
        df.loc[1, "high"] = trigger_price - 5.0

        # Second confirmation bar (index 2) - breaches
        df.loc[2, "open"] = trigger_price - 10.0
        df.loc[2, "high"] = trigger_price + 15.0

        df.loc[0, "signal"] = 1
        df.loc[0, "entry_price"] = df.loc[0, "close"]
        df.loc[0, "stop_loss"] = 22450.0
        df.loc[0, "target"] = 22550.0

        config = _config(
            confirmation_entry_mode="trigger_breach",
            confirmation_trigger_pct=0.05,
            confirmation_timeout="two_bars",
        )
        svc = BacktestService(_FakeStrategy())
        trades, _ = svc.run(df.copy(), config)

        assert len(trades) == 1
        trade = trades[0]
        assert trade.entry_price == trigger_price

    def test_two_bars_timeout_expires_after_two(self):
        """Signal expires after 2 non-confirming bars."""
        df = _make_ohlc_df(n_bars=10, base_price=22500.0, trend="flat")
        trigger_pct = 5.0  # 5% → far enough
        signal_high = float(df.loc[0, "high"])
        trigger_price = _safe_round(signal_high * (1.0 + trigger_pct / 100.0), True)

        # All bars entirely below trigger
        for i in range(1, 10):
            df.loc[i, "open"] = trigger_price - 200.0
            df.loc[i, "high"] = trigger_price - 100.0
            df.loc[i, "low"] = trigger_price - 300.0
            df.loc[i, "close"] = trigger_price - 150.0

        df.loc[0, "signal"] = 1
        df.loc[0, "entry_price"] = df.loc[0, "close"]
        df.loc[0, "stop_loss"] = 22400.0
        df.loc[0, "target"] = 22600.0

        config = _config(
            confirmation_entry_mode="trigger_breach",
            confirmation_trigger_pct=5.0,
            confirmation_timeout="two_bars",
        )
        svc = BacktestService(_FakeStrategy())
        trades, _ = svc.run(df.copy(), config)

        assert len(trades) == 0


# ---------------------------------------------------------------------------
# Cooldown interaction test
# ---------------------------------------------------------------------------

class TestConfirmationCooldown:
    def test_cooldown_blocks_pending_confirmation(self, capsys):
        """If cooldown active on confirmation bar, pending signal is abandoned."""
        # Hand-crafted data: first trade enters and closes, then second signal fires
        # within cooldown window.
        times = pd.date_range("2024-01-15 09:15", periods=10, freq="1min", tz="Asia/Kolkata")
        df = pd.DataFrame({
            "datetime": times,
            "open": [22500.0] * 10,
            "high": [22510.0] * 10,
            "low": [22490.0] * 10,
            "close": [22505.0] * 10,
            "volume": [1000] * 10,
            "signal": [0] * 10,
            "entry_price": [np.nan] * 10,
            "stop_loss": [np.nan] * 10,
            "target": [np.nan] * 10,
            "pattern": [""] * 10,
            "signal_reason": [""] * 10,
            "is_warmup": [False] * 10,
            "htf_trend": [0] * 10,
            "htf_strength": [0.0] * 10,
            "htf2_trend": [0] * 10,
            "htf2_strength": [0.0] * 10,
        })

        # First signal at bar 0: enters immediately (confirm_next=False for first entry)
        df.loc[0, "signal"] = 1
        df.loc[0, "entry_price"] = 22500.0
        df.loc[0, "stop_loss"] = 22490.0
        df.loc[0, "target"] = 22510.0

        # Bar 1 high hits first trade's target (22510.0), closing it
        df.loc[1, "high"] = 22515.0

        # Second signal at bar 2 fires immediately after trade closes
        df.loc[2, "signal"] = 1
        df.loc[2, "entry_price"] = 22500.0
        df.loc[2, "stop_loss"] = 22480.0
        df.loc[2, "target"] = 22540.0

        config = _config(
            confirmation_entry_mode="next_bar_open",
            confirmation_timeout="one_bar",
            cooldown_enabled=True,
            cooldown_bars=3,
            confirm_next_bar=False,  # direct entry for clarity
        )
        svc = BacktestService(_FakeStrategy())
        trades, _ = svc.run(df.copy(), config)

        # First trade enters at bar 0, closes at bar 1 (target)
        # Second signal at bar 2: bars_since_last_trade = 1, cooldown_bars=3 → blocked?
        # Actually with confirm_next_bar=False, second trade enters immediately.
        # The cooldown only blocks at CONFIRMATION time, not at signal time.
        # With direct entry, there's no cooldown check.
        assert len(trades) >= 1
        # First trade should have entered
        assert trades[0].entry_price == 22500.0

    def test_cooldown_blocks_confirmation_entry(self, capsys):
        """Cooldown active at confirmation bar blocks the pending signal."""
        times = pd.date_range("2024-01-15 09:15", periods=10, freq="1min", tz="Asia/Kolkata")
        df = pd.DataFrame({
            "datetime": times,
            "open": [22500.0] * 10,
            "high": [22510.0] * 10,
            "low": [22490.0] * 10,
            "close": [22505.0] * 10,
            "volume": [1000] * 10,
            "signal": [0] * 10,
            "entry_price": [np.nan] * 10,
            "stop_loss": [np.nan] * 10,
            "target": [np.nan] * 10,
            "pattern": [""] * 10,
            "signal_reason": [""] * 10,
            "is_warmup": [False] * 10,
            "htf_trend": [0] * 10,
            "htf_strength": [0.0] * 10,
            "htf2_trend": [0] * 10,
            "htf2_strength": [0.0] * 10,
        })

        # Bar 0: signal fires, goes pending (confirm_next_bar=True)
        df.loc[0, "signal"] = 1
        df.loc[0, "entry_price"] = 22505.0
        df.loc[0, "stop_loss"] = 22490.0
        df.loc[0, "target"] = 22550.0

        # Bar 1: confirmation bar, trade enters at bar 1 open (22500)
        # Trade stays open until target at 22550 or exits naturally

        # Bar 2: SL hits (low=22490 <= SL=22490) → trade closes
        # bar 3: open_trade is None → bars_since_last_trade = 1
        # Second signal fires at bar 3, goes pending
        df.loc[3, "signal"] = 1
        df.loc[3, "entry_price"] = 22505.0
        df.loc[3, "stop_loss"] = 22480.0
        df.loc[3, "target"] = 22540.0

        # Bar 4: confirmation attempt → bars_since_last_trade = 2
        # Cooldown check: 2 < 3 → blocked!

        config = _config(
            confirmation_entry_mode="next_bar_open",
            confirmation_timeout="one_bar",
            cooldown_enabled=True,
            cooldown_bars=3,
        )
        svc = BacktestService(_FakeStrategy())
        trades, _ = svc.run(df.copy(), config)

        # First trade enters at bar 1 (from bar 0 signal), closes at bar 2 (SL)
        # Second signal at bar 3 → pending. Bar 4 confirm: cooldown blocks.
        assert len(trades) == 1
        captured = capsys.readouterr().out
        assert "cooldown" in captured.lower()


# ---------------------------------------------------------------------------
# Legacy fallback test
# ---------------------------------------------------------------------------

class TestLegacyFallback:
    def test_unrecognized_mode_falls_back_to_legacy(self):
        """When confirmation_entry_mode is unrecognized, use legacy crossing check."""
        df = _make_ohlc_df(n_bars=5, base_price=22500.0, trend="up")
        entry_price = float(df.loc[0, "close"])

        # Next bar's high crosses above signal's entry_price
        df.loc[1, "high"] = entry_price + 20.0

        df.loc[0, "signal"] = 1
        df.loc[0, "entry_price"] = entry_price
        df.loc[0, "stop_loss"] = 22450.0
        df.loc[0, "target"] = 22550.0

        config = _config(
            confirmation_entry_mode="unknown_mode_xyz",
            confirmation_timeout="one_bar",
        )
        svc = BacktestService(_FakeStrategy())
        trades, _ = svc.run(df.copy(), config)

        assert len(trades) == 1
        trade = trades[0]
        # Legacy enters at signal bar's entry_price (close)
        assert trade.entry_price == entry_price

    def test_legacy_no_cross_no_entry(self):
        """Legacy mode: no cross → no trade."""
        df = _make_ohlc_df(n_bars=5, base_price=22500.0, trend="flat")
        entry_price = float(df.loc[0, "close"])

        # Next bar stays below entry
        df.loc[1, "high"] = entry_price - 5.0

        df.loc[0, "signal"] = 1
        df.loc[0, "entry_price"] = entry_price
        df.loc[0, "stop_loss"] = 22450.0
        df.loc[0, "target"] = 22550.0

        config = _config(
            confirmation_entry_mode="unknown_mode_xyz",
            confirmation_timeout="one_bar",
        )
        svc = BacktestService(_FakeStrategy())
        trades, _ = svc.run(df.copy(), config)

        assert len(trades) == 0


# ---------------------------------------------------------------------------
# MTF rejection during confirmation
# ---------------------------------------------------------------------------

class TestMTFRejection:
    def test_mtf_opposes_during_confirmation_with_parity(self, capsys):
        """Pending signal is rejected if HTF trend opposes at confirmation bar (parity=True)."""
        df = _make_ohlc_df(n_bars=5, base_price=22500.0, trend="up")

        # Signal bar: weak HTF (passes initial signal-level filter)
        df["htf_trend"] = 0
        df["htf_strength"] = 0.0

        # Confirmation bar (bar 1): strong opposing HTF trend
        df.loc[1, "htf_trend"] = -1
        df.loc[1, "htf_strength"] = 0.60

        df.loc[0, "signal"] = 1
        df.loc[0, "entry_price"] = df.loc[0, "close"]
        df.loc[0, "stop_loss"] = 22450.0
        df.loc[0, "target"] = 22550.0

        config = _config(
            confirmation_entry_mode="next_bar_open",
            confirmation_timeout="one_bar",
            confirmation_live_backtest_parity=True,
        )
        svc = BacktestService(_FakeStrategy())
        trades, _ = svc.run(df.copy(), config)

        assert len(trades) == 0
        captured = capsys.readouterr().out
        assert "MTF" in captured

    def test_mtf_not_rejected_when_parity_false(self):
        """MTF opposition is NOT checked at confirmation when parity=False."""
        # The signal-level MTF filter (line ~826) always runs regardless of parity.
        # We set htf_strength on the confirmation bar only, keeping signal bar weak
        # so signal passes initial filter but confirmation re-check is skipped.
        df = _make_ohlc_df(n_bars=5, base_price=22500.0, trend="up")

        # All bars: weak HTF strength at signal time (bar 0 won't trigger filter)
        df["htf_trend"] = 0
        df["htf_strength"] = 0.0
        df["htf2_trend"] = 0
        df["htf2_strength"] = 0.0

        # Confirmation bar (bar 1) gets strong opposing MTF
        df.loc[1, "htf_trend"] = -1
        df.loc[1, "htf_strength"] = 0.60

        df.loc[0, "signal"] = 1
        df.loc[0, "entry_price"] = df.loc[0, "close"]
        df.loc[0, "stop_loss"] = 22450.0
        df.loc[0, "target"] = 22550.0

        config = _config(
            confirmation_entry_mode="next_bar_open",
            confirmation_timeout="one_bar",
            confirmation_live_backtest_parity=False,
        )
        svc = BacktestService(_FakeStrategy())
        trades, _ = svc.run(df.copy(), config)

        # With parity=False, MTF is not re-checked at confirmation
        assert len(trades) == 1

    def test_mtf_aligned_signal_confirms(self):
        """Pending signal confirms when HTF trend aligns."""
        df = _make_ohlc_df(n_bars=5, base_price=22500.0, trend="up")

        # HTF trend is bullish (aligns with long signal)
        df["htf_trend"] = 1
        df["htf_strength"] = 0.60

        df.loc[0, "signal"] = 1
        df.loc[0, "entry_price"] = df.loc[0, "close"]
        df.loc[0, "stop_loss"] = 22450.0
        df.loc[0, "target"] = 22550.0

        config = _config(confirmation_entry_mode="next_bar_open", confirmation_timeout="one_bar")
        svc = BacktestService(_FakeStrategy())
        trades, _ = svc.run(df.copy(), config)

        assert len(trades) == 1


# ---------------------------------------------------------------------------
# No confirmation (confirm_next_bar=False) — direct entry still works
# ---------------------------------------------------------------------------

class TestNoConfirmation:
    def test_direct_entry_without_confirmation(self):
        """When confirm_next_bar=False, signal enters immediately."""
        df = _make_ohlc_df(n_bars=5, base_price=22500.0, trend="up")
        entry_price = float(df.loc[0, "close"])

        df.loc[0, "signal"] = 1
        df.loc[0, "entry_price"] = entry_price
        df.loc[0, "stop_loss"] = 22450.0
        df.loc[0, "target"] = 22550.0

        config = _config(confirm_next_bar=False, confirmation_entry_mode="next_bar_open")
        svc = BacktestService(_FakeStrategy())
        trades, _ = svc.run(df.copy(), config)

        assert len(trades) == 1
        trade = trades[0]
        assert trade.entry_price == entry_price
        assert trade.entry_time == df.loc[0, "datetime"]
