import os
import sys
import tempfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd

from src.services.trade_executor import TradeExecutor
from src.models import BacktestConfig


class FakeRepo:
    pass


cfg = BacktestConfig(
    symbol="NIFTY",
    start_date="2026-01-01",
    end_date="2026-01-01",
    ride_trend_mode=True,
)
ex = TradeExecutor(
    FakeRepo(),
    state_dir=os.path.join(tempfile.gettempdir(), "exec_state_test"),
    config=cfg,
)
print("ride_mode:", ex._ride_mode)
assert ex._ride_mode is True

# Breakeven in ride mode (target=None) triggers off the trail threshold
pos = {"direction": "BUY", "entry_price": 100.0, "target": None, "stop_loss": 98.0}
ex._apply_breakeven(pos, close=100.6)
print("BUY breakeven after +0.6%:", pos.get("breakeven_triggered"), pos.get("breakeven_stop_price"))
assert pos.get("breakeven_triggered") is True

pos2 = {"direction": "BUY", "entry_price": 100.0, "target": None, "stop_loss": 98.0}
ex._apply_breakeven(pos2, close=100.1)
print("BUY breakeven NOT yet (only +0.1%):", pos2.get("breakeven_triggered", False))
assert pos2.get("breakeven_triggered", False) is False

# Trailing stop must be active in ride mode (forced on even if env disables it)
print("trailing_enabled:", ex._trailing_enabled, "| be_enabled:", ex._be_enabled)
assert ex._trailing_enabled is True and ex._be_enabled is True
pos_t = {
    "direction": "BUY",
    "entry_price": 100.0,
    "target": None,
    "stop_loss": 98.0,
    "highest_price_since_entry": 100.0,
    "trailing_stop_price": None,
}
# Bar 1: new high, low stays above the new trail -> no exit
exit_px = ex._apply_trailing_stop(pos_t, low=100.5, high=100.6, bar_time="2026-01-01 11:00:00")
print("trail stop after +0.6%% high, low=100.5:", pos_t.get("trailing_stop_price"), "exit:", exit_px)
assert pos_t.get("trailing_stop_price") is not None and exit_px is None
# Bar 2: price falls back through the trail -> exit at the trail
exit_px2 = ex._apply_trailing_stop(pos_t, low=100.40, high=100.5, bar_time="2026-01-01 11:01:00")
print("trail exit on pullback:", exit_px2)
assert exit_px2 is not None

pos3 = {"direction": "SELL", "entry_price": 100.0, "target": None, "stop_loss": 102.0}
ex._apply_breakeven(pos3, close=99.4)
print("SELL breakeven after +0.6%:", pos3.get("breakeven_triggered"), pos3.get("breakeven_stop_price"))
assert pos3.get("breakeven_triggered") is True

# New signal in ride mode -> order placed with target=None (no TP order)
winner = {
    "preset": "34",
    "label": "Ride The Trend",
    "best_tf": "1min",
    "smoothed_score": 1.0,
    "profit_factor": 1.0,
    "total_pnl": 10.0,
    "size_multiplier": 1.0,
    "export_dir": "x",
}
df = pd.DataFrame([
    {
        "signal": 1,
        "entry_price": 101.0,
        "stop_loss": 99.5,
        "target": 103.0,  # strategy still emits this, executor must drop it
        "pattern": "Breakout",
        "datetime": "2026-01-01 10:00:00",
        "high": 101.2,
        "low": 100.9,
        "open": 101.0,
        "close": 101.0,
    }
])
acts = ex._check_new_signals(winner, df)
print("orders placed:", len(acts))
assert len(acts) == 1
order = acts[0].get("order") if isinstance(acts[0], dict) else None
state_orders = ex._state.get("pending_orders", [])
print("pending_orders target:", [o.get("target") for o in state_orders])
assert state_orders and state_orders[0].get("target") is None

print("ALL LIVE RIDE-MODE CHECKS PASSED")
