"""Tests for the regime engine + structural entry fixes (preset 32 stack).

Covers:
- regime columns present in signals when regime detection is enabled
- regime router blocking counter-regime entries
- chop veto suppressing entries in a RANGE / low-ADX regime
- trend-engine entries (regime flip) and trend SL/TP geometry
- fractal-swing breakout vs rolling breakout
- pullback requiring an established trend
- ATR trailing (breakeven + trail exit)
- preset 32 / 33 feature overrides
- end-to-end preset-32 backtest run
"""

import numpy as np
import pandas as pd

from src.models.backtest_config import BacktestConfig
from src.models.trade import Trade, TradeType
from src.services.backtest_service import BacktestService
from src.strategies.ema_strategy import EMAStrategy
from src.ui.input_handler import apply_preset_feature_overrides


def _make_bars(closes, start="2026-11-11 09:15", wick=0.5, continuous=False):
    """Build OHLCV bars.

    ``continuous=False`` makes tiny-bodied candles (open = close - 0.1) that
    never satisfy candle-pattern rules, so only alternative entry methods
    (breakout / pullback / pattern-free / trend engine) can produce signals.
    ``continuous=True`` uses open = previous close so engulfing / big-body
    patterns fire naturally on real moves.
    """
    closes = np.asarray(closes, dtype=float)
    times = pd.date_range(start, periods=len(closes), freq="1min", tz="Asia/Kolkata")
    if continuous:
        open_ = np.concatenate([[closes[0]], closes[:-1]])
    else:
        open_ = closes - 0.1
    return pd.DataFrame({
        "datetime": times,
        "open": open_,
        "high": np.maximum(open_, closes) + wick,
        "low": np.minimum(open_, closes) - wick,
        "close": closes,
        "volume": 1000.0,
    })


def _base_config(**overrides):
    values = dict(
        symbol="NIFTY",
        start_date="2026-11-11",
        end_date="2026-11-11",
        timeframe="1min",
        ema_fast_period=5,
        ema_slow_period=13,
        atr_period=5,
        atr_use_time_window=False,
        min_slope_degrees=20,
        partial_session_handling="warn_only",
        warmup_enforcement_enabled=False,
        allow_long=True,
        allow_short=True,
    )
    values.update(overrides)
    return BacktestConfig(**values)


# ---------------------------------------------------------------------------
# Regime wiring
# ---------------------------------------------------------------------------

def test_regime_columns_present_when_enabled():
    n = 400
    closes = 25000 + np.arange(n) * -0.5 + np.sin(np.arange(n) / 7.0) * 2.0
    data = _make_bars(closes)
    out = EMAStrategy().generate_signals(
        data, _base_config(regime_detection_enabled=True))

    for col in ("regime", "regime_dir", "regime_valid", "regime_adx",
                "regime_gap_atr", "exec_adx", "exec_gap_atr",
                "session_mean", "orb_high", "orb_low", "entry_engine"):
        assert col in out.columns, f"missing {col}"
    assert int(out["regime_valid"].sum()) > 0


def test_router_blocks_counter_regime_entries():
    # Steady downtrend with periodic sharp bullish bounces (continuous candles
    # so bullish engulfing/big-body patterns fire on the bounces): the base
    # engine fires BUY signals inside a valid TREND_DOWN regime; the router
    # must suppress them.
    closes = []
    base = 25000.0
    for i in range(400):
        if i % 40 in (20, 21, 22):
            base += 3.0
        base -= 0.6
        closes.append(base)
    data = _make_bars(closes, continuous=True)

    gates = dict(regime_detection_enabled=True,
                 require_ema_alignment=False,
                 avoid_sideways_market=False,
                 slope_acceleration_lookback=0,
                 min_slope_degrees=10)

    out_off = EMAStrategy().generate_signals(
        data, _base_config(**gates, regime_router_enabled=False))
    out_on = EMAStrategy().generate_signals(
        data, _base_config(**gates, regime_router_enabled=True))

    valid_dn = out_off["regime_valid"] & (out_off["regime_dir"] == -1)
    assert bool(valid_dn.any())
    # Without the router the bounces DO produce longs inside the downtrend.
    assert bool((out_off["signal"] == 1).loc[valid_dn].any())
    # With the router they are all suppressed.
    assert not bool((out_on["signal"] == 1).loc[valid_dn].any())


def test_chop_veto_never_blocks_trend_entries():
    # In a clean strong trend the execution ADX stays high, so no bar is chop
    # and the veto must not change anything — it must never over-block.
    n = 400
    closes = 25000 + np.arange(n) * 0.6
    data = _make_bars(closes)

    gates = dict(regime_detection_enabled=True,
                 allow_pattern_free_entry=True,
                 pattern_free_strength_mult=1.2,
                 pattern_free_max_extension_atr=0.0,
                 require_ema_alignment=False,
                 avoid_sideways_market=False,
                 slope_acceleration_lookback=0,
                 min_slope_degrees=10)

    out_on = EMAStrategy().generate_signals(
        data, _base_config(**gates, chop_veto_enabled=True,
                           trend_engine_enabled=False))
    out_off = EMAStrategy().generate_signals(
        data, _base_config(**gates, chop_veto_enabled=False,
                           trend_engine_enabled=False))

    assert (out_on["signal"] != 0).any()
    assert (out_on["signal"] == out_off["signal"]).all()


def test_chop_veto_is_pure_filter():
    # In a choppy market the veto may only remove signals (never add), and no
    # surviving signal may sit inside a chop bar (valid regime, low ADX, small
    # EMA gap).
    rng = np.random.default_rng(7)
    n = 400
    closes = 25000 + np.cumsum(rng.uniform(-0.8, 0.8, n))
    data = _make_bars(closes, wick=1.0)

    gates = dict(regime_detection_enabled=True,
                 allow_pattern_free_entry=True,
                 pattern_free_strength_mult=1.0,
                 pattern_free_max_extension_atr=0.0,
                 require_ema_alignment=False,
                 avoid_sideways_market=False,
                 slope_acceleration_lookback=0,
                 min_slope_degrees=10)

    out_on = EMAStrategy().generate_signals(
        data, _base_config(**gates, chop_veto_enabled=True,
                           trend_engine_enabled=False))
    out_off = EMAStrategy().generate_signals(
        data, _base_config(**gates, chop_veto_enabled=False,
                           trend_engine_enabled=False))

    valid = out_on["regime_valid"]
    chop = (
        valid
        & (out_on["exec_adx"] < 20.0)
        & (out_on["exec_gap_atr"].abs() < 0.30)
    )
    assert bool(chop.any())
    assert not bool((out_on["signal"] != 0).loc[chop].any())
    # Veto can only remove: every veto-on signal exists in the veto-off run.
    on_idx = set(out_on.index[(out_on["signal"] != 0)].tolist())
    off_idx = set(out_off.index[(out_off["signal"] != 0)].tolist())
    assert on_idx <= off_idx


def test_trend_engine_regime_flip_entry_fires_on_transition():
    # Flat phase then a steady decline: the 5m regime flips to TREND_DOWN and
    # the trend engine takes a "Regime Flip" SELL near the transition.
    flat = np.full(120, 25000.0)
    decline = 25000 - np.arange(280) * 0.5
    data = _make_bars(np.concatenate([flat, decline]))

    out = EMAStrategy().generate_signals(
        data, _base_config(regime_detection_enabled=True,
                           trend_engine_enabled=True))

    flips = out[(out["pattern"] == "Regime Flip") & (out["signal"] != 0)]
    assert not flips.empty
    assert (flips["signal"] == -1).all()
    assert flips["entry_engine"].eq("trend").all()

    # Must fire shortly after the transition (bar 120), not at the end.
    first_flip = int(flips.index.min())
    assert 110 < first_flip < 300

    # Trend SL/TP geometry: SELL -> SL above entry, target below entry.
    row = flips.iloc[0]
    assert row["stop_loss"] > row["entry_price"] > row["target"]


# ---------------------------------------------------------------------------
# Structural entries
# ---------------------------------------------------------------------------

def test_fractal_breakout_is_structural_not_rolling():
    # Spike -> pullback -> bounce -> chop -> final leg. The rolling 5-bar
    # breakout fires through the spike; the fractal breakout only fires in the
    # final leg when the confirmed spike-top swing high is actually taken out.
    closes = []
    closes += [25000.0] * 30
    closes += (25000 + np.arange(15) * 1.0).tolist()           # spike
    closes += (closes[-1] - np.arange(1, 21) * 0.6).tolist()   # pullback
    closes += (closes[-1] + np.arange(1, 6) * 0.8).tolist()    # bounce
    closes += (closes[-1] + np.sin(np.arange(20) / 3.0) * 1.0).tolist()  # chop
    closes += (closes[-1] + np.arange(1, 21) * 1.0).tolist()   # final leg
    data = _make_bars(closes, wick=1.0)

    gates = dict(allow_breakout_entry=True,
                 min_slope_degrees=10,
                 require_ema_alignment=False,
                 avoid_sideways_market=False,
                 slope_acceleration_lookback=0)

    out_r = EMAStrategy().generate_signals(
        data, _base_config(**gates, breakout_use_fractal_levels=False))
    out_f = EMAStrategy().generate_signals(
        data, _base_config(**gates, breakout_use_fractal_levels=True))

    br = out_r.index[(out_r["pattern"] == "Breakout") & (out_r["signal"] != 0)]
    bf = out_f.index[(out_f["pattern"] == "Breakout") & (out_f["signal"] != 0)]

    assert len(br) > 0
    assert 0 < len(bf) < len(br)
    # Fractal breakouts must not fire inside the spike/pullback/bounce/chop
    # (indices 30-89): the swing high there was never taken out.
    assert not bool((bf < 90).any())
    assert bool((bf >= 90).all())


def test_pullback_requires_established_trend():
    # Flat phase, then a two-bar rise whose second bar dips back to the fast
    # EMA with a deep wick (a premature pullback: the slope run behind it is
    # only 2 positive bars). The established-trend requirement must block it.
    n = 400
    closes = np.full(n, 25000.0)
    closes[201] = 25001.0
    closes[202] = 25002.0
    closes[203:] = 25002 + np.arange(n - 203) * 0.4
    data = _make_bars(closes, wick=1.0)

    gates = dict(allow_pullback_entry=True,
                 min_slope_degrees=10,
                 require_ema_alignment=False,
                 avoid_sideways_market=False,
                 slope_acceleration_lookback=0)

    out_on = EMAStrategy().generate_signals(
        data, _base_config(**gates,
                           pullback_require_established_trend=True,
                           pullback_min_trend_bars=3))
    out_off = EMAStrategy().generate_signals(
        data, _base_config(**gates,
                           pullback_require_established_trend=False))

    on_rows = out_on.index[(out_on["signal"] != 0)].tolist()
    off_rows = out_off.index[(out_off["signal"] != 0)].tolist()

    # The premature pullback at bar 202 fires without the requirement...
    assert 202 in off_rows
    # ...and is blocked with the requirement. The requirement is a pure
    # filter: every surviving signal must also exist in the un-filtered run.
    assert 202 not in on_rows
    assert set(on_rows) <= set(off_rows)


# ---------------------------------------------------------------------------
# ATR trailing
# ---------------------------------------------------------------------------

def _make_trade(direction=TradeType.BUY, entry=100.0, best=104.0):
    trade = Trade(
        entry_time=pd.Timestamp("2026-11-11 10:00", tz="Asia/Kolkata"),
        entry_price=entry, quantity=1, trade_type=direction,
    )
    trade.atr_trail_enabled = True
    trade.atr_trail_mult = 1.5
    trade.atr_breakeven_mult = 1.0
    if direction == TradeType.BUY:
        trade.highest_price_since_entry = best
    else:
        trade.lowest_price_since_entry = best
    return trade


def test_atr_trail_breakeven_and_exit_long():
    trade = _make_trade(TradeType.BUY, entry=100.0, best=104.0)
    now = pd.Timestamp("2026-11-11 10:05", tz="Asia/Kolkata")

    # best - entry = 4 >= 1.0 * ATR(2) -> breakeven; trail = 104 - 3 = 101;
    # low 101.0 crosses the trail -> exit at the trail price.
    hit = BacktestService._check_atr_trail(trade, low=101.0, high=104.0, now=now, atr=2.0)

    assert trade.atr_breakeven_done is True
    assert trade.stop_loss == 100.0
    assert hit is True
    assert trade.reason == "ATR trail"
    assert trade.exit_price == 101.0


def test_atr_trail_not_hit_keeps_position():
    trade = _make_trade(TradeType.BUY, entry=100.0, best=103.0)
    now = pd.Timestamp("2026-11-11 10:05", tz="Asia/Kolkata")

    # (103 - 100) = 3 >= 2 -> breakeven; trail = max(entry, 103 - 3) = 100.
    # low 101 > 100 -> no exit.
    hit = BacktestService._check_atr_trail(trade, low=101.0, high=103.0, now=now, atr=2.0)
    assert trade.atr_breakeven_done is True
    assert trade.stop_loss == 100.0
    assert hit is False
    assert trade.atr_trail_price == 100.0


def test_atr_trail_short_mirrors_long():
    trade = _make_trade(TradeType.SELL, entry=110.0, best=106.0)
    now = pd.Timestamp("2026-11-11 10:05", tz="Asia/Kolkata")

    # entry - best = 4 >= 2 -> breakeven; trail = min(entry, 106 + 3) = 109;
    # high 109 crosses the trail -> exit.
    hit = BacktestService._check_atr_trail(trade, low=106.0, high=109.0, now=now, atr=2.0)
    assert trade.atr_breakeven_done is True
    assert trade.stop_loss == 110.0
    assert hit is True
    assert trade.exit_price == 109.0


def test_scalp_engine_ignores_trend_trail_settings():
    cfg = _base_config(atr_trail_all_engines=False, trend_atr_trail_enabled=True,
                       trend_trail_atr_mult=1.8, trend_breakeven_atr=1.2)
    enabled, mult, be = BacktestService._atr_trail_settings(cfg, "scalp")
    assert enabled is False

    enabled, mult, be = BacktestService._atr_trail_settings(cfg, "trend")
    assert enabled is True
    assert mult == 1.8
    assert be == 1.2


# ---------------------------------------------------------------------------
# Preset overrides
# ---------------------------------------------------------------------------

def test_preset_32_overrides_enable_full_stack():
    cfg = _base_config(use_atr_sl_tp=True, atr_sl_mult=1.8, atr_tp_mult=5.0)
    out = apply_preset_feature_overrides(cfg, "32")

    assert out.regime_detection_enabled is True
    assert out.regime_router_enabled is True
    assert out.regime_scalp_only_in_range is True
    assert out.regime_require_valid_entry is True
    assert out.chop_veto_enabled is True
    assert out.trend_engine_enabled is True
    assert out.trend_sl_atr_mult == 1.8
    assert out.trend_tp_atr_mult == 5.0
    assert out.mtf_anchor_1m_primary == "5min"
    assert out.mtf_anchor_1m_secondary == "15min"
    assert out.mtf_strength_mode == "rolling"
    assert out.mtf_slope_mode == "atr"
    assert out.mtf_transition_pass_enabled is True
    assert out.breakout_use_fractal_levels is True
    assert out.pullback_require_established_trend is True
    assert out.max_same_direction_losses == 2


def test_preset_33_overrides_enable_atr_trailing():
    cfg = _base_config(use_atr_sl_tp=True, atr_sl_mult=1.8, atr_tp_mult=20.0)
    out = apply_preset_feature_overrides(cfg, "33")

    assert out.trend_engine_enabled is True
    assert out.atr_trail_all_engines is True
    assert out.atr_trail_mult_default == 1.5
    assert out.atr_breakeven_mult_default == 2.0
    assert out.trend_breakeven_atr == 2.0
    assert out.trend_tp_atr_mult == 20.0
    assert out.breakout_use_fractal_levels is True


def test_default_presets_keep_original_behavior():
    cfg = _base_config(use_atr_sl_tp=True, atr_sl_mult=1.0, atr_tp_mult=1.5)
    out = apply_preset_feature_overrides(cfg, "1", live=False)

    assert out.regime_detection_enabled is False
    assert out.trend_engine_enabled is True  # inert: regime detection off
    assert out.breakout_use_fractal_levels is False
    assert out.pullback_require_established_trend is False
    assert out.atr_sl_mult == 1.0
    assert out.atr_tp_mult == 1.5


# ---------------------------------------------------------------------------
# End-to-end
# ---------------------------------------------------------------------------

def test_preset_32_backtest_end_to_end():
    flat = np.full(120, 25000.0)
    decline = 25000 - np.arange(280) * 0.5
    data = _make_bars(np.concatenate([flat, decline]))

    cfg = _base_config(use_atr_sl_tp=True, atr_sl_mult=1.8, atr_tp_mult=5.0,
                       cooldown_enabled=False)
    cfg = apply_preset_feature_overrides(cfg, "32")

    signals = EMAStrategy().generate_signals(data, cfg)
    assert (signals["signal"] != 0).any()

    trades, _ = BacktestService(EMAStrategy()).run(
        data, cfg, signals=signals, signals_validated=True)

    trend_trades = [t for t in trades if t.entry_engine == "trend"]
    assert trend_trades, "expected at least one trend-engine trade"
    # Every trade closes (SL / target / ATR trail / regime flip / EOD).
    assert all(t.exit_time is not None for t in trades)
    # Trend trades must use the wide trend stop geometry.
    for t in trend_trades:
        if t.trade_type == TradeType.SELL:
            assert t.stop_loss > t.entry_price
            assert t.target < t.entry_price
        else:
            assert t.stop_loss < t.entry_price
            assert t.target > t.entry_price
