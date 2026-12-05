"""Unit tests for the option hedge service (shared live/replay rules)."""

import json
import os
import sys
from datetime import date

import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models import BacktestConfig
from src.services.option_hedge_service import (
    HedgeState,
    OptionHedgeService,
    hedge_key,
    hedge_strike,
    nearest_strike,
    next_weekly_expiry,
    trading_symbol,
)


# ----------------------------------------------------------------------
# Strike math
# ----------------------------------------------------------------------
@pytest.mark.parametrize("price,expected", [
    (25230.45, 25250),
    (25225.0, 25250),   # round half up, not banker's rounding
    (25224.99, 25200),
    (25224.0, 25200),
    (25250.0, 25250),
    (0.0, 0),
])
def test_nearest_strike(price, expected):
    assert nearest_strike(price) == expected


def test_hedge_strike_rules():
    # Example from the spec: entry 25230.45 -> nearest 25250
    strike, opt = hedge_strike("SELL", 25230.45, 50)
    assert (strike, opt) == (25200, "PE")     # 50 BELOW -> PUT

    strike, opt = hedge_strike("BUY", 25230.45, 50)
    assert (strike, opt) == (25300, "CE")     # 50 ABOVE -> CALL

    strike, opt = hedge_strike("sell", 25000.0, 100)
    assert (strike, opt) == (24900, "PE")

    strike, opt = hedge_strike("BUY", 25000.0, 100)
    assert (strike, opt) == (25100, "CE")


# ----------------------------------------------------------------------
# Expiry math (NSE weekly = Tuesday, weekday index 1)
# ----------------------------------------------------------------------
def test_next_weekly_expiry_monday():
    # 2026-11-30 is a Monday -> next Tuesday 2026-12-01
    assert next_weekly_expiry(date(2026, 11, 30), weekday=1) == date(2026, 12, 1)


def test_next_weekly_expiry_on_tuesday_rolls_week():
    # 2026-12-01 IS a Tuesday -> next expiry is the following Tuesday
    assert next_weekly_expiry(date(2026, 12, 1), weekday=1) == date(2026, 12, 8)


def test_next_weekly_expiry_skips_missing_chain_dates():
    expiries = ["2026-12-08", "2026-12-15"]
    result = next_weekly_expiry(
        date(2026, 11, 30), weekday=1, available_expiries=expiries
    )
    assert result == date(2026, 12, 8)


def test_next_weekly_expiry_skips_holidays():
    holidays = [date(2026, 12, 1)]
    result = next_weekly_expiry(
        date(2026, 11, 30), weekday=1, holiday_dates=holidays
    )
    assert result == date(2026, 12, 8)


def test_trading_symbol_format():
    sym = trading_symbol("NIFTY", date(2026, 12, 1), 25200, "PE")
    assert sym == "NIFTY 01 DEC 2026 25200 PE"


# ----------------------------------------------------------------------
# State (dedupe + daily cap)
# ----------------------------------------------------------------------
def test_hedge_state_roundtrip(tmp_path):
    path = os.path.join(str(tmp_path), "hedge_state.json")
    state = HedgeState.load(path)
    assert not state.contains("a|b")
    state.record({
        "key": "a|b", "session_date": "2026-11-30",
        "trading_symbol": "NIFTY 01 DEC 2026 25200 PE",
        "mode": "paper", "order_id": "",
    })
    state.save()

    reloaded = HedgeState.load(path)
    assert reloaded.contains("a|b")
    assert reloaded.count_for(date(2026, 11, 30)) == 1
    assert reloaded.count_for(date(2026, 12, 1)) == 0


def test_hedge_key_stability():
    row = {"preset": "3", "timeframe": "1min", "entry_time": "2026-11-30 10:00",
           "trade_type": "BUY", "entry_price": 25867.85}
    assert hedge_key(row) == hedge_key(dict(row))


# ----------------------------------------------------------------------
# End-to-end service run (paper mode)
# ----------------------------------------------------------------------
def _open_df():
    return pd.DataFrame([
        {"preset": "3", "preset_label": "Conservative Scalping",
         "timeframe": "1min", "entry_time": "2026-11-30 10:00:00+05:30",
         "trade_type": "BUY", "entry_price": 25230.45, "quantity": 1,
         "current_price": "", "unrealized_pnl": "", "unrealized_pnl_pct": "",
         "pattern": ""},
        {"preset": "12", "preset_label": "Momentum Burst",
         "timeframe": "2min", "entry_time": "2026-11-30 10:06:00+05:30",
         "trade_type": "SELL", "entry_price": 25180.0, "quantity": 1,
         "current_price": "", "unrealized_pnl": "", "unrealized_pnl_pct": "",
         "pattern": ""},
    ])


def _config(**overrides):
    values = dict(
        symbol="NIFTY",
        start_date="2026-11-25",
        end_date="2026-11-30",
        option_hedge_enabled=True,
        option_hedge_paper=True,
        option_hedge_strike_offset_pts=50,
        option_hedge_lot_size=75,
        option_hedge_lots=1,
        option_hedge_expiry_weekday=1,
        option_hedge_max_per_day=4,
        # Hermetic tests: never build a real DhanRepository.
        option_hedge_premium_auto_repo=False,
    )
    values.update(overrides)
    return BacktestConfig(**values)


def test_run_paper_places_expected_orders(tmp_path):
    state_dir = os.path.join(str(tmp_path), "session")
    export_dir = os.path.join(str(tmp_path), "scan_1000")
    service = OptionHedgeService()

    orders = service.run(
        _open_df(), _config(), export_dir=export_dir,
        session_date=date(2026, 11, 30), state_dir=state_dir,
    )

    assert len(orders) == 2
    buy = next(o for o in orders if o["trade_type"] == "BUY")
    sell = next(o for o in orders if o["trade_type"] == "SELL")
    assert (buy["strike"], buy["option_type"]) == (25300, "CE")
    assert (sell["strike"], sell["option_type"]) == (25150, "PE")  # 25180 -> nearest 25200 - 50
    assert buy["expiry"] == "2026-12-01"
    assert all(o["mode"] == "paper" for o in orders)
    assert all(o["quantity"] == 75 for o in orders)

    csv_path = os.path.join(export_dir, "hedge_orders.csv")
    assert os.path.isfile(csv_path)
    written = pd.read_csv(csv_path)
    assert len(written) == 2
    # Hedge orders are always BUY by rule; the direction is explicit in the CSV.
    assert set(written["action"]) == {"BUY"}
    assert set(written["mode"]) == {"paper"}

    # Re-running the same positions must not place anything again (dedupe).
    again = service.run(
        _open_df(), _config(), export_dir=export_dir,
        session_date=date(2026, 11, 30), state_dir=state_dir,
    )
    assert again == []


def test_run_disabled_does_nothing(tmp_path):
    service = OptionHedgeService()
    orders = service.run(
        _open_df(), _config(option_hedge_enabled=False),
        export_dir=str(tmp_path), session_date=date(2026, 11, 30),
        state_dir=str(tmp_path),
    )
    assert orders == []
    assert not os.path.isfile(os.path.join(str(tmp_path), "hedge_orders.csv"))


def test_run_daily_cap(tmp_path):
    service = OptionHedgeService()
    orders = service.run(
        _open_df(), _config(option_hedge_max_per_day=1),
        export_dir=str(tmp_path), session_date=date(2026, 11, 30),
        state_dir=str(tmp_path),
    )
    assert len(orders) == 1


def test_run_skips_empty_frame(tmp_path):
    service = OptionHedgeService()
    empty = pd.DataFrame()
    orders = service.run(
        empty, _config(), export_dir=str(tmp_path),
        session_date=date(2026, 11, 30), state_dir=str(tmp_path),
    )
    assert orders == []


# ----------------------------------------------------------------------
# Option premium lifecycle (entry premium, mark-to-market, close, totals)
# ----------------------------------------------------------------------
class _FakeChainRepo:
    """Repo stub exposing fetch_option_chain with configurable premiums."""

    def __init__(self, premiums):
        # premiums: {(strike, "CE"/"PE"): ltp}
        self.premiums = dict(premiums)
        self.calls = 0

    def fetch_option_chain(self, expiry_date: str = ""):
        self.calls += 1
        return [
            {"strike_price": strike, "option_type": opt, "ltp": ltp,
             "trading_symbol": f"NIFTY {expiry_date} {strike} {opt}"}
            for (strike, opt), ltp in self.premiums.items()
        ]


def _premium_config(**overrides):
    return _config(option_hedge_premium_track=True, **overrides)


def test_run_records_entry_premium_from_chain(tmp_path):
    repo = _FakeChainRepo({(25300, "CE"): 145.5, (25150, "PE"): 168.0})
    service = OptionHedgeService()
    orders = service.run(
        _open_df(), _premium_config(), export_dir=str(tmp_path),
        session_date=date(2026, 11, 30), state_dir=str(tmp_path), repo=repo,
    )
    assert len(orders) == 2
    buy = next(o for o in orders if o["trade_type"] == "BUY")
    sell = next(o for o in orders if o["trade_type"] == "SELL")
    assert buy["entry_premium"] == 145.5
    assert buy["premium_source"] == "dhan_option_chain"
    assert sell["entry_premium"] == 168.0

    with open(os.path.join(str(tmp_path), "hedge_state.json")) as f:
        state = json.load(f)
    # Visible file carries ONLY the underlying position records + LTPs.
    assert set(state.keys()) == {"hedges"}
    entries = state["hedges"]
    assert len(entries) == 2
    for trimmed in entries.values():
        assert set(trimmed.keys()) == set(HedgeState.ENTRY_FIELDS) | {
            "LTPEntry", "LTPExit",
        }
    buy_key = next(k for k in entries if k.startswith("3|"))
    sell_key = next(k for k in entries if k.startswith("12|"))
    assert entries[buy_key]["direction"] == "BUY"
    assert entries[buy_key]["label"] == "Conservative Scalping"
    assert entries[buy_key]["best_tf"] == "1min"
    assert entries[buy_key]["quantity"] == 1.0
    assert entries[buy_key]["exit_time"] is None
    assert entries[buy_key]["LTPEntry"] == 145.5   # option LTP at entry
    assert entries[buy_key]["LTPExit"] is None     # still open
    assert entries[sell_key]["direction"] == "SELL"
    assert entries[sell_key]["label"] == "Momentum Burst"
    assert entries[sell_key]["LTPEntry"] == 168.0

    # Full lifecycle state lives in the hidden internal file.
    with open(os.path.join(str(tmp_path), "hedge_state_internal.json")) as f:
        internal = json.load(f)
    assert internal["totals"]["2026-11-30"]["placed"] == 2
    assert internal["totals"]["2026-11-30"]["premium_paid"] == round(
        (145.5 + 168.0) * 75, 2
    )


def test_hedge_mark_to_market_and_close_on_exit(tmp_path):
    repo = _FakeChainRepo({(25300, "CE"): 100.0})
    state_dir = str(tmp_path)
    export_dir = os.path.join(str(tmp_path), "scan_1")
    service = OptionHedgeService()
    open_df = _open_df()[_open_df()["trade_type"] == "BUY"]  # only the BUY row

    # 1) Place with entry premium 100.
    service.run(open_df, _premium_config(), export_dir=export_dir,
                session_date=date(2026, 11, 30), state_dir=state_dir, repo=repo)

    # 2) Premium moves to 110 while position still open -> MTM.
    repo.premiums[(25300, "CE")] = 110.0
    service.run(open_df, _premium_config(), export_dir=export_dir,
                session_date=date(2026, 11, 30), state_dir=state_dir, repo=repo)
    state = HedgeState.load(os.path.join(state_dir, "hedge_state.json"))
    entry = list(state.hedges().values())[0]
    assert entry["current_premium"] == 110.0
    assert entry["unrealized_pnl"] == round((110.0 - 100.0) * 75, 2)

    # 3) Underlying position exits; empty frame for grace+1 scans -> closed.
    grace = 2
    for _ in range(grace + 1):
        service.run(pd.DataFrame(), _premium_config(), export_dir=export_dir,
                    session_date=date(2026, 11, 30), state_dir=state_dir,
                    repo=repo)
    state = HedgeState.load(os.path.join(state_dir, "hedge_state.json"))
    entry = list(state.hedges().values())[0]
    assert entry["closed"] is True
    assert entry["exit_reason"] == "underlying_position_exited"
    assert entry["realized_pnl"] == round((110.0 - 100.0) * 75, 2)
    totals = state.data["totals"]["2026-11-30"]
    assert totals["closed"] == 1
    assert totals["open"] == 0
    assert totals["realized_pnl"] == entry["realized_pnl"]


def test_scope_prefixes_leave_other_presets_untouched(tmp_path):
    repo = _FakeChainRepo({(25300, "CE"): 100.0, (25150, "PE"): 168.0})
    state_dir = str(tmp_path)
    service = OptionHedgeService()

    # Place hedges for both presets (preset 3 BUY, preset 12 SELL).
    service.run(_open_df(), _premium_config(), export_dir=str(tmp_path),
                session_date=date(2026, 11, 30), state_dir=state_dir, repo=repo)

    # Preset 12's position exits; preset 3's stays open. Run scoped to "3|".
    open_preset3 = _open_df()[_open_df()["preset"] == "3"]
    grace = 2
    for _ in range(grace + 1):
        service.run(open_preset3, _premium_config(), export_dir=str(tmp_path),
                    session_date=date(2026, 11, 30), state_dir=state_dir,
                    repo=repo, scope_prefixes=["3|"])

    state = HedgeState.load(os.path.join(state_dir, "hedge_state.json"))
    by_preset = {}
    for key, entry in state.hedges().items():
        by_preset[key.split("|")[0]] = entry
    assert by_preset["3"]["closed"] is False
    # Preset 12's hedge is NOT closed because this scan was scoped to preset 3.
    assert by_preset["12"]["closed"] is False
    assert by_preset["12"]["missing_scans"] == 0


def test_hedge_state_records_entry_logic(tmp_path):
    state_dir = str(tmp_path)
    row = pd.DataFrame([{
        "preset": "1", "preset_label": "Balanced (recommended)",
        "timeframe": "2min", "entry_time": "2026-11-30 15:04:00",
        "trade_type": "BUY", "entry_price": 25950.95, "quantity": 1,
        "pattern": "Strong Trend", "stop_loss": 25920.0, "target": 26010.0,
    }])
    service = OptionHedgeService()
    service.run(row, _premium_config(), export_dir=str(tmp_path),
                session_date=date(2026, 11, 30), state_dir=state_dir,
                repo=_FakeChainRepo({}))

    state = HedgeState.load(os.path.join(state_dir, "hedge_state.json"))
    entry = list(state.hedges().values())[0]
    # Underlying position entry
    assert entry["trade_type"] == "BUY"
    assert entry["entry_price"] == 25950.95
    assert entry["entry_time"] == "2026-11-30 15:04:00"
    assert entry["pattern"] == "Strong Trend"
    assert entry["stop_loss"] == 25920.0
    assert entry["target"] == 26010.0
    # Hedge rule inputs
    assert entry["strike_offset_pts"] == 50
    assert entry["expiry_weekday"] == 1
    assert entry["lot_size"] == 75
    assert entry["lots"] == 1
    # Computed outputs
    assert entry["nearest_strike"] == 25950
    assert entry["strike"] == 26000
    assert entry["option_type"] == "CE"
    assert entry["expiry"] == "2026-12-01"
    assert entry["quantity"] == 75
    # Human-readable rule summary
    assert "nearest(25950.95)=25950 + 50 = 26000" in entry["entry_rule"]
    assert "expiry = next weekly (weekday 1) after 2026-11-30 -> 2026-12-01" in entry["entry_rule"]
    assert "qty 75 = lot 75 x 1" in entry["entry_rule"]


def test_hedge_closes_when_execution_position_closes(tmp_path):
    """A hedge must close the moment its underlying position moves from
    open_positions to closed_positions in execution_state (order id link)."""
    state_dir = str(tmp_path)
    exec_path = os.path.join(state_dir, "execution_state_2026-11-30.json")
    repo = _FakeChainRepo({(26000, "CE"): 150.0})
    open_df = pd.DataFrame([{
        "preset": "1", "preset_label": "Balanced (recommended)",
        "timeframe": "2min", "entry_time": "2026-11-30 15:04:00",
        "trade_type": "BUY", "entry_price": 25950.95, "quantity": 1,
    }])

    def write_exec(open_positions, closed_positions):
        with open(exec_path, "w") as f:
            json.dump({
                "open_positions": open_positions,
                "closed_positions": closed_positions,
            }, f)

    service = OptionHedgeService()

    # 1) Executor holds the position open -> hedge placed and linked by order id.
    write_exec([{
        "id": "paper_abcd_0001", "direction": "BUY", "entry_price": 25950.95,
        "signal_time": "2026-11-30 15:04:00",
        "fill_time": "2026-11-30 15:04:00", "quantity": 1,
    }], [])
    service.run(open_df, _premium_config(), export_dir=str(tmp_path),
                session_date=date(2026, 11, 30), state_dir=state_dir, repo=repo)
    state = HedgeState.load(os.path.join(state_dir, "hedge_state.json"))
    entry = list(state.hedges().values())[0]
    assert entry["underlying_order_id"] == "paper_abcd_0001"
    assert entry["closed"] is False

    # 2) Executor closes the position; the strategy frame still shows it open.
    repo.premiums[(26000, "CE")] = 162.5
    write_exec([], [{
        "id": "paper_abcd_0001", "direction": "BUY", "quantity": 325,
        "entry_price": 25950.95, "entry_time": "2026-11-30 15:04:00",
        "pattern": "Strong Trend", "label": "Ultra Tight Scalp",
        "best_tf": "2min", "exit_price": 25401.976707846105,
        "exit_time": "2026-11-30 15:12:00", "exit_reason": "Target",
        "realized_pnl": 16648.68,
    }])
    service.run(open_df, _premium_config(), export_dir=str(tmp_path),
                session_date=date(2026, 11, 30), state_dir=state_dir, repo=repo)

    state = HedgeState.load(os.path.join(state_dir, "hedge_state.json"))
    entry = list(state.hedges().values())[0]
    assert entry["closed"] is True
    assert entry["exit_reason"] == "underlying_position_exited"
    assert entry["exit_at"] == "2026-11-30 15:12:00"  # executor's exit time
    assert entry["realized_pnl"] == round((162.5 - 150.0) * 75, 2)
    # Full underlying position record copied with execution_state field names.
    up = entry["underlying_position"]
    assert up["direction"] == "BUY"
    assert up["quantity"] == 325
    assert up["entry_price"] == 25950.95
    assert up["entry_time"] == "2026-11-30 15:04:00"
    assert up["pattern"] == "Strong Trend"
    assert up["label"] == "Ultra Tight Scalp"
    assert up["best_tf"] == "2min"
    assert up["exit_price"] == 25401.976707846105
    assert up["exit_time"] == "2026-11-30 15:12:00"
    assert up["exit_reason"] == "Target"
    assert up["realized_pnl"] == 16648.68
    # Visible file exposes the option LTPs.
    with open(os.path.join(state_dir, "hedge_state.json")) as f:
        visible = json.load(f)["hedges"]
    trimmed = list(visible.values())[0]
    assert trimmed["LTPEntry"] == 150.0
    assert trimmed["LTPExit"] == 162.5


def test_hedge_stays_open_while_execution_position_open(tmp_path):
    """If the executor still holds the position, the hedge must not accumulate
    missing scans even when the strategy frame temporarily lacks it."""
    state_dir = str(tmp_path)
    exec_path = os.path.join(state_dir, "execution_state_2026-11-30.json")
    repo = _FakeChainRepo({(26000, "CE"): 150.0})
    open_df = pd.DataFrame([{
        "preset": "1", "preset_label": "Balanced (recommended)",
        "timeframe": "2min", "entry_time": "2026-11-30 15:04:00",
        "trade_type": "BUY", "entry_price": 25950.95, "quantity": 1,
    }])

    def write_exec(open_positions):
        with open(exec_path, "w") as f:
            json.dump({"open_positions": open_positions,
                       "closed_positions": []}, f)

    service = OptionHedgeService()
    write_exec([{
        "id": "paper_abcd_0001", "direction": "BUY", "entry_price": 25950.95,
        "signal_time": "2026-11-30 15:04:00",
        "fill_time": "2026-11-30 15:04:00", "quantity": 1,
    }])
    service.run(open_df, _premium_config(), export_dir=str(tmp_path),
                session_date=date(2026, 11, 30), state_dir=state_dir, repo=repo)

    # Position disappears from the strategy frame but stays open in the
    # executor -> no missing scans, no close.
    for _ in range(5):
        service.run(pd.DataFrame(), _premium_config(), export_dir=str(tmp_path),
                    session_date=date(2026, 11, 30), state_dir=state_dir,
                    repo=repo)

    state = HedgeState.load(os.path.join(state_dir, "hedge_state.json"))
    entry = list(state.hedges().values())[0]
    assert entry["closed"] is False
    assert entry["missing_scans"] == 0
    assert entry["current_premium"] == 150.0


def test_legacy_entry_without_fields_matches_execution_state(tmp_path):
    """Old-format hedge entries (no trade_type/entry_time/entry_price) must
    still match the execution state via their hedge key."""
    state_dir = str(tmp_path)
    legacy = {
        "hedges": {
            "1|2min|2026-11-30 15:04:00|BUY|25950.95": {
                "session_date": "2026-11-30", "action": "BUY",
                "option_type": "CE", "strike": 26000, "expiry": "2026-12-01",
                "trading_symbol": "NIFTY 01 DEC 2026 26000 CE",
                "placed_at": "2026-11-30T15:08:09", "mode": "paper",
                "order_id": "",
            }
        },
        "counts": {"2026-11-30": 1},
    }
    with open(os.path.join(state_dir, "hedge_state.json"), "w") as f:
        json.dump(legacy, f)
    with open(os.path.join(state_dir, "execution_state_2026-11-30.json"), "w") as f:
        json.dump({
            "open_positions": [],
            "closed_positions": [{
                "direction": "BUY", "entry_price": 25950.95,
                "entry_time": "2026-11-30 15:04:00",
                "exit_time": "2026-11-30 15:12:00", "exit_reason": "Target",
            }],
        }, f)

    service = OptionHedgeService()
    service.run(pd.DataFrame(), _premium_config(), export_dir=str(tmp_path),
                session_date=date(2026, 11, 30), state_dir=state_dir,
                repo=_FakeChainRepo({(26000, "CE"): 170.0}))

    state = HedgeState.load(os.path.join(state_dir, "hedge_state.json"))
    entry = list(state.hedges().values())[0]
    assert entry["closed"] is True
    assert entry["exit_reason"] == "underlying_position_exited"
    assert entry["exit_at"] == "2026-11-30 15:12:00"
    # Legacy entry upgraded from the hedge key.
    assert entry["trade_type"] == "BUY"
    assert entry["entry_price"] == 25950.95
    assert entry["entry_time"] == "2026-11-30 15:04:00"
    assert entry["underlying_position"]["direction"] == "BUY"
    assert entry["underlying_position"]["exit_reason"] == "Target"
    assert entry["underlying_position"]["exit_time"] == "2026-11-30 15:12:00"


def test_placement_depends_on_execution_open_positions(tmp_path):
    """Hedges are only placed for positions present in execution
    open_positions; without the file, placement falls back to the frame."""
    state_dir = str(tmp_path)
    exec_path = os.path.join(state_dir, "execution_state_2026-12-01.json")
    repo = _FakeChainRepo({})

    def write_exec(open_positions):
        with open(exec_path, "w") as f:
            json.dump({"open_positions": open_positions,
                       "closed_positions": []}, f)

    service = OptionHedgeService()
    open_df = pd.DataFrame([{
        "preset": "4", "preset_label": "Legacy RR=2", "timeframe": "5min",
        "entry_time": "2026-12-01 09:30:00", "trade_type": "BUY",
        "entry_price": 26076.3, "quantity": 1,
    }])

    # 1) Position IS in execution open_positions -> hedge placed.
    write_exec([{
        "direction": "BUY", "quantity": 1, "entry_price": 26076.3,
        "entry_time": "2026-12-01 09:30:00", "pattern": "Breakout",
        "label": "Legacy RR=2", "best_tf": "5min",
    }])
    orders = service.run(open_df, _premium_config(), export_dir=str(tmp_path),
                         session_date=date(2026, 12, 1), state_dir=state_dir,
                         repo=repo)
    assert len(orders) == 1

    # 2) Execution state holds a DIFFERENT preset's position -> no hedge.
    os.remove(os.path.join(state_dir, "hedge_state.json"))
    os.remove(os.path.join(state_dir, "hedge_state_internal.json"))
    write_exec([{
        "direction": "BUY", "quantity": 1, "entry_price": 26076.3,
        "entry_time": "2026-12-01 09:30:00", "pattern": "Breakout",
        "label": "Swing Catcher", "best_tf": "5min",
    }])
    orders = service.run(open_df, _premium_config(), export_dir=str(tmp_path),
                         session_date=date(2026, 12, 1), state_dir=state_dir,
                         repo=repo)
    assert orders == []

    # 3) No execution state file -> placement falls back to the open frame.
    os.remove(exec_path)
    orders = service.run(open_df, _premium_config(), export_dir=str(tmp_path),
                         session_date=date(2026, 12, 1), state_dir=state_dir,
                         repo=repo)
    assert len(orders) == 1


def test_backtest_exec_state_entry_time_keeps_hedge_open(tmp_path):
    """Execution files written by _write_backtest_execution_state carry only
    entry_time (no signal_time/fill_time): the matching hedge must stay open
    even when the strategy frame loses the position."""
    state_dir = str(tmp_path)
    exec_path = os.path.join(state_dir, "execution_state_2026-12-01.json")
    with open(exec_path, "w") as f:
        json.dump({"open_positions": [{
            "direction": "BUY", "quantity": 1, "entry_price": 26076.3,
            "entry_time": "2026-12-01 09:30:00", "pattern": "Breakout",
            "label": "Legacy RR=2", "best_tf": "5min",
            "stop_loss": None, "target": None, "unrealized_pnl": 0.0,
            "created_at": "2026-12-01 09:30:00",
        }], "closed_positions": []}, f)
    open_df = pd.DataFrame([{
        "preset": "4", "preset_label": "Legacy RR=2", "timeframe": "5min",
        "entry_time": "2026-12-01 09:30:00", "trade_type": "BUY",
        "entry_price": 26076.3, "quantity": 1,
    }])

    service = OptionHedgeService()
    repo = _FakeChainRepo({(26150, "CE"): 150.0})
    service.run(open_df, _premium_config(), export_dir=str(tmp_path),
                session_date=date(2026, 12, 1), state_dir=state_dir, repo=repo)

    for _ in range(5):
        service.run(pd.DataFrame(), _premium_config(), export_dir=str(tmp_path),
                    session_date=date(2026, 12, 1), state_dir=state_dir,
                    repo=repo)

    state = HedgeState.load(os.path.join(state_dir, "hedge_state.json"))
    entry = list(state.hedges().values())[0]
    assert entry["closed"] is False
    assert entry["missing_scans"] == 0
    assert entry["underlying_position"]["label"] == "Legacy RR=2"
    assert entry["current_premium"] == 150.0


def test_trimmed_state_file_synthesizes_internal(tmp_path):
    """A visible hedge_state.json with only the 11 fields must load into a
    working internal state (closed inferred from exit fields)."""
    path = os.path.join(str(tmp_path), "hedge_state.json")
    with open(path, "w") as f:
        json.dump({"hedges": {
            "4|5min|2026-12-01 09:30:00|BUY|26076.3": {
                "direction": "BUY", "quantity": 1, "entry_price": 26076.3,
                "entry_time": "2026-12-01 09:30:00", "pattern": "Breakout",
                "label": "Legacy RR=2", "best_tf": "5min",
                "exit_price": 26099.5, "exit_time": "2026-12-01 09:45:00",
                "exit_reason": "Target", "realized_pnl": 23.2,
                "LTPEntry": 145.0, "LTPExit": 158.5,
            },
            "7|1min|2026-12-01 12:12:00|BUY|25920.2": {
                "direction": "BUY", "quantity": 1, "entry_price": 25920.2,
                "entry_time": "2026-12-01 12:12:00", "pattern": "Strong Trend",
                "label": "Quick Profit Lock", "best_tf": "1min",
                "exit_price": None, "exit_time": None,
                "exit_reason": None, "realized_pnl": None,
            },
        }}, f)

    state = HedgeState.load(path)
    entries = list(state.hedges().values())
    closed_entry = next(e for e in entries if e["preset_label"] == "Legacy RR=2")
    open_entry = next(e for e in entries if e["preset_label"] == "Quick Profit Lock")
    assert closed_entry["closed"] is True
    assert closed_entry["trade_type"] == "BUY"
    assert closed_entry["entry_time"] == "2026-12-01 09:30:00"
    assert closed_entry["timeframe"] == "5min"
    assert closed_entry["underlying_position"]["exit_reason"] == "Target"
    assert closed_entry["entry_premium"] == 145.0  # from LTPEntry
    assert closed_entry["exit_premium"] == 158.5   # from LTPExit
    assert open_entry["closed"] is False
    assert open_entry["missing_scans"] == 0
    assert state.count_for(date(2026, 12, 1)) == 2  # derived from entry_time


def test_replay_uses_simulated_timestamps(tmp_path):
    """[1] Live feed backtest replay: placed_at must follow the simulated
    replay clock, not the wall clock."""
    state_dir = str(tmp_path)
    config = _premium_config(
        option_hedge_premium_auto_repo=True,
        replay_session_dir=state_dir,
        replay_now=pd.Timestamp("2026-11-30 15:04:00"),
        option_hedge_execution_close=False,
    )
    orders = OptionHedgeService().run(
        _open_df(), config, export_dir=str(tmp_path),
        session_date=date(2026, 11, 30), state_dir=state_dir,
        repo=_FakeChainRepo({(25300, "CE"): 145.5, (25150, "PE"): 168.0}),
    )
    assert len(orders) == 2
    assert orders[0]["placed_at"] == "2026-11-30T15:04:00"
    state = HedgeState.load(os.path.join(state_dir, "hedge_state.json"))
    entry = list(state.hedges().values())[0]
    assert entry["placed_at"] == "2026-11-30T15:04:00"
    assert entry["premium_at"] == "2026-11-30T15:04:00"


def test_replay_uses_rolling_provider_and_not_chain(tmp_path, monkeypatch):
    """In replay, premiums come from the historical rolling expired-options
    data - the live option chain must never be consulted."""
    import src.repositories as repositories

    class FakeRollingRepo:
        def __init__(self):
            self.chain_called = False

        def fetch_rolling_option(self, strike, option_type, from_date,
                                 to_date, interval=1, expiry_flag="WEEK",
                                 expiry_code=1):
            return [
                {"datetime": pd.Timestamp("2026-11-30 10:31:00"),
                 "close": 132.5, "spot": 25849.0, "strike": 25850.0},
                {"datetime": pd.Timestamp("2026-11-30 10:32:00"),
                 "close": 131.0, "spot": 25844.0, "strike": 25850.0},
            ]

        def fetch_option_chain(self, expiry_date=""):
            self.chain_called = True
            raise AssertionError("live chain must not be used in replay")

    fake = FakeRollingRepo()
    monkeypatch.setattr(repositories, "DhanRepository", lambda: fake)
    config = _premium_config(
        option_hedge_premium_auto_repo=True,
        replay_session_dir=str(tmp_path),
        replay_now=pd.Timestamp("2026-11-30 10:31:00"),
        option_hedge_execution_close=False,
    )
    open_df = _open_df()[_open_df()["trade_type"] == "BUY"]  # 25230.45 -> 25300 CE
    orders = OptionHedgeService().run(
        open_df, config, export_dir=str(tmp_path),
        session_date=date(2026, 11, 30), state_dir=str(tmp_path),
    )
    assert len(orders) == 1
    assert fake.chain_called is False
    assert orders[0]["entry_premium"] == 132.5
    assert orders[0]["premium_source"] == "dhan_rolling_option"
    with open(os.path.join(str(tmp_path), "hedge_state.json")) as f:
        visible = json.load(f)["hedges"]
    assert list(visible.values())[0]["LTPEntry"] == 132.5


def test_close_rows_written_to_orders_csv(tmp_path):
    repo = _FakeChainRepo({(25300, "CE"): 100.0})
    state_dir = str(tmp_path)
    export_dir = os.path.join(str(tmp_path), "scan_1")
    service = OptionHedgeService()
    open_df = _open_df()[_open_df()["trade_type"] == "BUY"]

    service.run(open_df, _premium_config(), export_dir=export_dir,
                session_date=date(2026, 11, 30), state_dir=state_dir, repo=repo)
    for _ in range(3):  # grace = 2 -> close on the 3rd missing scan
        service.run(pd.DataFrame(), _premium_config(), export_dir=export_dir,
                    session_date=date(2026, 11, 30), state_dir=state_dir,
                    repo=repo)

    written = pd.read_csv(os.path.join(export_dir, "hedge_orders.csv"))
    assert set(written["action"]) == {"BUY", "SELL"}
    closed_row = written[written["action"] == "SELL"].iloc[0]
    assert closed_row["status"] == "closed"
    assert "exit_premium=" in str(closed_row["note"])
    assert "pnl=" in str(closed_row["note"])
    assert "underlying_position_exited" in str(closed_row["note"])
