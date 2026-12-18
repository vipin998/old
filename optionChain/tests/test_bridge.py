"""Tests for the live order bridge (state machine, idempotency, safety)."""

import json
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from optionchain.bridge import LiveOrderBridge
from optionchain.config import BridgeConfig
from optionchain.dhan_client import DhanError
from optionchain.scrip_master import OptionContract

IST = ZoneInfo("Asia/Kolkata")

KEY_BUY = "2026-12-04 10:12:00|25661.95"


class FixedClock:
    def __init__(self, dt: datetime):
        self.dt = dt

    def __call__(self) -> datetime:
        return self.dt


class FakeScrip:
    """Deterministic resolver: strike = round(price/50)*50, lot 75."""

    def __init__(self, expiry=date(2026, 12, 10), lot_size=75):
        self.expiry = expiry
        self.lot_size = lot_size
        self.calls = []

    def pick_expiry(self, symbol, requested="weekly", max_days=8):
        return self.expiry

    def find_option(self, symbol, expiry, option_type, underlying_price,
                    tolerance=50.0, strike_offset=0.0):
        price = float(underlying_price)
        if option_type == "PE":
            price += float(strike_offset or 0.0)
        else:
            price -= float(strike_offset or 0.0)
        strike = round(price / 50.0) * 50
        self.calls.append((option_type, strike))
        return OptionContract(
            security_id=f"{option_type}-{int(strike)}",
            trading_symbol=f"NIFTY-{int(strike)}-{option_type}",
            strike=float(strike), option_type=option_type,
            lot_size=self.lot_size, expiry=expiry,
        )


class FailingScrip(FakeScrip):
    def __init__(self, failures=1, **kwargs):
        super().__init__(**kwargs)
        self.failures = failures

    def find_option(self, *args, **kwargs):
        if self.failures > 0:
            self.failures -= 1
            raise ValueError("scrip master unavailable")
        return super().find_option(*args, **kwargs)


class FakeDhanClient:
    def __init__(self):
        self.orders = []
        self.positions = []
        self.fail_entry = 0
        self.ltp = 48.65          # returned by fetch_ltp
        self.fail_ltp = False
        self.traded = {}          # orderId -> traded price

    def place_order(self, **kwargs):
        if kwargs.get("transaction_type") == "BUY" and self.fail_entry > 0:
            self.fail_entry -= 1
            raise DhanError("simulated entry failure")
        oid = str(len(self.orders) + 1)
        self.orders.append({"orderId": oid, "orderStatus": "TRADED", **kwargs})
        self.traded[oid] = 111.0 if kwargs.get("transaction_type") == "BUY" else 112.0
        qty = int(kwargs.get("quantity", 0))
        sid = str(kwargs.get("security_id"))
        if kwargs.get("transaction_type") == "BUY":
            self.positions.append(
                {"securityId": sid, "netQty": qty, "dayBuyQty": qty, "daySellQty": 0}
            )
        else:
            for p in self.positions:
                if str(p["securityId"]) == sid:
                    p["netQty"] = max(0, int(p["netQty"]) - qty)
                    p["daySellQty"] = int(p.get("daySellQty", 0)) + qty
        return {"orderId": oid, "orderStatus": "TRADED"}

    def get_positions(self):
        return list(self.positions)

    def fetch_ltp(self, security_id, exchange_segment="NSE_FNO"):
        if self.fail_ltp:
            raise DhanError("ltp unavailable")
        return self.ltp

    def get_order_traded_price(self, order_id):
        return self.traded.get(str(order_id))


def _pos(direction="BUY", qty=1, entry_time="2026-12-04 10:12:00",
         entry_price=25661.95, **extra):
    pos = {"direction": direction, "quantity": qty, "entry_time": entry_time,
           "entry_price": entry_price, "pattern": "Pullback", "label": "Quick Profit Lock"}
    pos.update(extra)
    return pos


def _write_state(path, open_positions=None, closed_positions=None, partial=False):
    data = {
        "executed_signals": [],
        "open_positions": open_positions or [],
        "closed_positions": closed_positions or [],
        "realized_pnl": 0.0, "win_count": 0, "loss_count": 0, "order_count": 0,
        "signal_info": {"preset": "10", "label": "Quick Profit Lock", "best_tf": "3min"},
    }
    if partial:
        data["partial"] = True
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def _cfg(tmp_path, **overrides):
    cfg = BridgeConfig()
    cfg.state_dir = str(tmp_path / "state")
    cfg.execution_state_path = str(tmp_path / "execution_state.json")
    cfg.dry_run = False
    cfg.poll_seconds = 0.1
    cfg.strike_offset = 0.0   # these tests assert the legacy nearest-strike behaviour
    cfg.max_entry_age_minutes = 0  # legacy tests use historical entry times
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


def _bridge(tmp_path, clock, client=None, scrip=None, **cfg_overrides):
    cfg = _cfg(tmp_path, **cfg_overrides)
    bridge = LiveOrderBridge(cfg, client=client, scrip=scrip or FakeScrip(), clock=clock)
    return cfg, bridge


def _saved(tmp_path):
    files = sorted((Path(tmp_path) / "state").glob("bridge_state_*.json"))
    assert files, "no bridge_state file written"
    return json.loads(files[-1].read_text())


def _buys(client):
    return [o for o in client.orders if o["transaction_type"] == "BUY"]


def _sells(client):
    return [o for o in client.orders if o["transaction_type"] == "SELL"]


# ---------------------------------------------------------------- entering


def test_enter_buys_call_once_and_is_idempotent(tmp_path):
    clock = FixedClock(datetime(2026, 12, 4, 10, 30, tzinfo=IST))
    client = FakeDhanClient()
    cfg, bridge = _bridge(tmp_path, clock, client=client)
    _write_state(cfg.execution_state_path, open_positions=[_pos("BUY")])

    report = bridge.tick()
    assert report["entered"] == [KEY_BUY]
    buys = _buys(client)
    assert len(buys) == 1
    assert buys[0]["quantity"] == 75            # 1 lot x lot size 75
    assert buys[0]["security_id"] == "CE-25650"  # 25661.95 -> nearest strike 25650
    assert buys[0]["exchange_segment"] == "NSE_FNO"
    assert buys[0]["product_type"] == "INTRADAY"

    # second tick must not duplicate the order
    report2 = bridge.tick()
    assert report2["entered"] == []
    assert len(_buys(client)) == 1

    saved = _saved(tmp_path)
    assert saved["positions"][KEY_BUY]["status"] == "OPEN"
    assert saved["positions"][KEY_BUY]["strike"] == 25650.0


def test_sell_direction_buys_put(tmp_path):
    clock = FixedClock(datetime(2026, 12, 4, 10, 30, tzinfo=IST))
    client = FakeDhanClient()
    cfg, bridge = _bridge(tmp_path, clock, client=client)
    _write_state(cfg.execution_state_path, open_positions=[_pos("SELL")])

    bridge.tick()
    buys = _buys(client)
    assert len(buys) == 1
    assert buys[0]["security_id"] == "PE-25650"
    saved = _saved(tmp_path)
    assert saved["positions"][KEY_BUY]["option_type"] == "PE"


def test_stale_entries_are_skipped_when_age_guard_on(tmp_path):
    """A newly promoted winner brings its whole-day open trades at once; with
    max_entry_age_minutes set, the bridge must not enter signals that fired
    long ago, while fresh entries still go through."""
    clock = FixedClock(datetime(2026, 12, 4, 10, 30, tzinfo=IST))
    client = FakeDhanClient()
    cfg, bridge = _bridge(tmp_path, clock, client=client,
                          max_entry_age_minutes=10)
    _write_state(cfg.execution_state_path, open_positions=[
        _pos("BUY", entry_time="2026-12-04 09:00:00", entry_price=25600.0),  # 90 min old
        _pos("SELL", entry_time="2026-12-04 10:25:00", entry_price=25650.0),  # 5 min old
    ])

    report = bridge.tick()
    assert report["entered"] == [
        "2026-12-04 10:25:00|25650.00"
    ]
    buys = _buys(client)
    assert len(buys) == 1
    # the stale position is not recorded anywhere in the bridge state
    assert all("09:00:00" not in k for k in _saved(tmp_path)["positions"])


def test_stale_entries_allowed_when_age_guard_off(tmp_path):
    """max_entry_age_minutes <= 0 disables the filter (legacy behaviour)."""
    clock = FixedClock(datetime(2026, 12, 4, 10, 30, tzinfo=IST))
    client = FakeDhanClient()
    cfg, bridge = _bridge(tmp_path, clock, client=client,
                          max_entry_age_minutes=0)
    _write_state(cfg.execution_state_path, open_positions=[
        _pos("BUY", entry_time="2026-12-04 09:00:00", entry_price=25600.0),
    ])

    report = bridge.tick()
    assert report["entered"] == ["2026-12-04 09:00:00|25600.00"]


def test_strike_offset_buys_itm_call(tmp_path):
    """BUY with strike_offset=120: strike target is 120 pts BELOW spot."""
    clock = FixedClock(datetime(2026, 12, 4, 10, 30, tzinfo=IST))
    client = FakeDhanClient()
    cfg, bridge = _bridge(tmp_path, clock, client=client, strike_offset=120.0)
    _write_state(cfg.execution_state_path, open_positions=[_pos("BUY")])

    bridge.tick()
    buys = _buys(client)
    assert len(buys) == 1
    # 25661.95 - 120 = 25541.95 -> nearest /50 strike = 25550 (ITM CE)
    assert buys[0]["security_id"] == "CE-25550"
    assert _saved(tmp_path)["positions"][KEY_BUY]["strike"] == 25550.0


def test_strike_offset_buys_itm_put(tmp_path):
    """SELL with strike_offset=120: strike target is 120 pts ABOVE spot."""
    clock = FixedClock(datetime(2026, 12, 4, 10, 30, tzinfo=IST))
    client = FakeDhanClient()
    cfg, bridge = _bridge(tmp_path, clock, client=client, strike_offset=120.0)
    _write_state(cfg.execution_state_path, open_positions=[_pos("SELL")])

    bridge.tick()
    buys = _buys(client)
    assert len(buys) == 1
    # 25661.95 + 120 = 25781.95 -> nearest /50 strike = 25800 (ITM PE)
    assert buys[0]["security_id"] == "PE-25800"


def test_quantity_is_in_lots_times_lot_size(tmp_path):
    clock = FixedClock(datetime(2026, 12, 4, 10, 30, tzinfo=IST))
    client = FakeDhanClient()
    cfg, bridge = _bridge(tmp_path, clock, client=client, scrip=FakeScrip(lot_size=75))
    _write_state(cfg.execution_state_path, open_positions=[_pos("BUY", qty=2)])

    bridge.tick()
    assert _buys(client)[0]["quantity"] == 150


def test_restart_does_not_duplicate_orders(tmp_path):
    clock = FixedClock(datetime(2026, 12, 4, 10, 30, tzinfo=IST))
    cfg, bridge = _bridge(tmp_path, clock, client=FakeDhanClient())
    _write_state(cfg.execution_state_path, open_positions=[_pos("BUY")])
    bridge.tick()

    # simulate a restart: new bridge + new client, same state dir
    client2 = FakeDhanClient()
    bridge2 = LiveOrderBridge(cfg, client=client2, scrip=FakeScrip(), clock=clock)
    report = bridge2.tick()
    assert report["entered"] == []
    assert _buys(client2) == []


def test_entry_order_failure_retries(tmp_path):
    clock = FixedClock(datetime(2026, 12, 4, 10, 30, tzinfo=IST))
    client = FakeDhanClient()
    client.fail_entry = 2
    cfg, bridge = _bridge(tmp_path, clock, client=client)
    _write_state(cfg.execution_state_path, open_positions=[_pos("BUY")])

    bridge.tick()
    assert _buys(client) == []
    assert _saved(tmp_path)["positions"][KEY_BUY]["status"] == "RETRY"

    bridge.tick()
    assert _buys(client) == []
    assert _saved(tmp_path)["positions"][KEY_BUY]["status"] == "RETRY"

    report = bridge.tick()
    assert report["entered"] == [KEY_BUY]
    assert len(_buys(client)) == 1
    assert _saved(tmp_path)["positions"][KEY_BUY]["status"] == "OPEN"


def test_contract_resolution_failure_retries(tmp_path):
    clock = FixedClock(datetime(2026, 12, 4, 10, 30, tzinfo=IST))
    client = FakeDhanClient()
    cfg, bridge = _bridge(tmp_path, clock, client=client, scrip=FailingScrip(failures=1))
    _write_state(cfg.execution_state_path, open_positions=[_pos("BUY")])

    report = bridge.tick()
    assert report["entered"] == []
    assert _buys(client) == []
    assert _saved(tmp_path)["positions"][KEY_BUY]["status"] == "RETRY"

    report2 = bridge.tick()
    assert report2["entered"] == [KEY_BUY]
    assert len(_buys(client)) == 1


# ----------------------------------------------------------------- exiting


def test_framework_close_triggers_sell(tmp_path):
    clock = FixedClock(datetime(2026, 12, 4, 10, 30, tzinfo=IST))
    client = FakeDhanClient()
    cfg, bridge = _bridge(tmp_path, clock, client=client)
    _write_state(cfg.execution_state_path, open_positions=[_pos("BUY")])
    bridge.tick()

    closed = _pos("BUY", exit_price=25791.99, exit_time="2026-12-04 10:48:00",
                  exit_reason="Target", realized_pnl=130.04)
    _write_state(cfg.execution_state_path, open_positions=[], closed_positions=[closed])

    report = bridge.tick()
    assert report["exited"] == [KEY_BUY]
    sells = _sells(client)
    assert len(sells) == 1
    assert sells[0]["quantity"] == 75
    assert sells[0]["security_id"] == "CE-25650"

    saved = _saved(tmp_path)
    entry = saved["positions"][KEY_BUY]
    assert entry["status"] == "EXITED"
    assert entry["exit_reason"] == "framework_closed"
    assert entry["framework_exit"]["realized_pnl"] == 130.04
    assert entry["framework_exit"]["exit_reason"] == "Target"

    # no duplicate sell on the next tick
    assert bridge.tick()["exited"] == []
    assert len(_sells(client)) == 1


def test_save_state_enriches_option_pnl_and_totals(tmp_path):
    """_save_state annotates each position with realized_option_pnl
    (ExitPr - EntryPr) under framework_exit and writes combined totals
    blocks (overall + per trading day). Positions without both premiums
    are left untouched."""
    clock = FixedClock(datetime(2026, 12, 4, 10, 30, tzinfo=IST))
    cfg, bridge = _bridge(tmp_path, clock, client=None)
    bridge.state["positions"] = {
        "2026-12-03 10:00:00|1": {
            "entry_time": "2026-12-03 10:00:00",
            "framework_exit": {"realized_pnl": -6.4},
            "OptionEntryPr": 148.8, "OptionExitPr": 123.15,
        },
        "2026-12-04 10:00:00|2": {
            "entry_time": "2026-12-04 10:00:00",
            "framework_exit": {"realized_pnl": 10.0},
            "OptionEntryPr": 50.0, "OptionExitPr": None,
        },
        "2026-12-04 11:00:00|3": {
            "entry_time": "2026-12-04 11:00:00",
            "framework_exit": {"realized_pnl": 5.0},
        },
    }
    bridge._save_state()

    saved = json.loads(bridge.state_path.read_text())
    assert saved["positions"]["2026-12-03 10:00:00|1"]["framework_exit"][
        "realized_option_pnl"] == -25.65
    assert "realized_option_pnl" not in saved["positions"]["2026-12-04 10:00:00|2"]["framework_exit"]
    assert "realized_option_pnl" not in saved["positions"]["2026-12-04 11:00:00|3"]["framework_exit"]
    assert saved["totals"] == {
        "total_realized_pnl": 8.6,
        "total_realized_option_pnl": -25.65,
    }
    assert saved["daily_totals"] == {
        "2026-12-03": {
            "total_realized_pnl": -6.4,
            "total_realized_option_pnl": -25.65,
        },
        "2026-12-04": {
            "total_realized_pnl": 15.0,
            "total_realized_option_pnl": 0.0,
        },
    }


def test_position_missing_from_both_lists_is_not_exited(tmp_path):
    clock = FixedClock(datetime(2026, 12, 4, 10, 30, tzinfo=IST))
    client = FakeDhanClient()
    cfg, bridge = _bridge(tmp_path, clock, client=client)
    _write_state(cfg.execution_state_path, open_positions=[_pos("BUY")])
    bridge.tick()

    _write_state(cfg.execution_state_path, open_positions=[], closed_positions=[])
    report = bridge.tick()
    assert report["exited"] == []
    assert _sells(client) == []
    assert _saved(tmp_path)["positions"][KEY_BUY]["status"] == "OPEN"


def test_partial_state_skips_entries_but_processes_exits(tmp_path):
    clock = FixedClock(datetime(2026, 12, 4, 10, 30, tzinfo=IST))
    client = FakeDhanClient()
    cfg, bridge = _bridge(tmp_path, clock, client=client)

    _write_state(cfg.execution_state_path, open_positions=[_pos("BUY")])
    bridge.tick()
    assert len(_buys(client)) == 1

    closed = _pos("BUY", exit_price=25791.99, exit_time="2026-12-04 10:48:00",
                  exit_reason="Target", realized_pnl=130.04)
    _write_state(
        cfg.execution_state_path,
        open_positions=[_pos("SELL", entry_time="2026-12-04 10:14:00",
                             entry_price=25680.0)],
        closed_positions=[closed],
        partial=True,
    )
    report = bridge.tick()

    # the new position from the partial write is NOT entered...
    assert report["entered"] == []
    assert len(_buys(client)) == 1
    # ...but the close IS processed (that's the whole point of early writes)
    assert report["exited"] == [KEY_BUY]
    assert len(_sells(client)) == 1


def test_phantom_position_retired_after_missing_ticks(tmp_path):
    clock = FixedClock(datetime(2026, 12, 4, 10, 30, tzinfo=IST))
    client = FakeDhanClient()
    cfg, bridge = _bridge(tmp_path, clock, client=client)
    _write_state(cfg.execution_state_path, open_positions=[_pos("BUY")])
    bridge.tick()
    assert len(_buys(client)) == 1

    # the position vanishes from both lists - a couple of ticks are tolerated
    _write_state(cfg.execution_state_path, open_positions=[], closed_positions=[])
    for _ in range(2):
        report = bridge.tick()
        assert report["exited"] == []
        assert _saved(tmp_path)["positions"][KEY_BUY]["status"] == "OPEN"

    # 3rd consecutive missing tick -> retired
    report = bridge.tick()
    assert report["exited"] == [KEY_BUY]
    entry = _saved(tmp_path)["positions"][KEY_BUY]
    assert entry["status"] == "EXITED"
    assert entry["exit_reason"] == "missing_from_framework"
    assert len(_sells(client)) == 1


def test_eod_square_off_exits_remaining_positions(tmp_path):
    clock = FixedClock(datetime(2026, 12, 4, 10, 30, tzinfo=IST))
    client = FakeDhanClient()
    cfg, bridge = _bridge(tmp_path, clock, client=client)
    _write_state(cfg.execution_state_path, open_positions=[_pos("BUY")])
    bridge.tick()

    clock.dt = datetime(2026, 12, 4, 15, 21, tzinfo=IST)
    _write_state(cfg.execution_state_path, open_positions=[], closed_positions=[])
    report = bridge.tick()
    assert report["exited"] == [KEY_BUY]
    assert _saved(tmp_path)["positions"][KEY_BUY]["exit_reason"] == "eod_square_off"


def test_no_sell_when_broker_position_is_gone(tmp_path):
    clock = FixedClock(datetime(2026, 12, 4, 10, 30, tzinfo=IST))
    client = FakeDhanClient()
    cfg, bridge = _bridge(tmp_path, clock, client=client)
    _write_state(cfg.execution_state_path, open_positions=[_pos("BUY")])
    bridge.tick()

    # broker already squared off (e.g. broker-side intraday auto square-off)
    client.positions = []
    closed = _pos("BUY", exit_price=25750.0, exit_time="2026-12-04 11:00:00",
                  exit_reason="Target", realized_pnl=88.0)
    _write_state(cfg.execution_state_path, open_positions=[], closed_positions=[closed])

    bridge.tick()
    assert _sells(client) == []  # never create a short
    entry = _saved(tmp_path)["positions"][KEY_BUY]
    assert entry["status"] == "EXITED"
    assert "no_open_position" in entry["exit_reason"]


# ---------------------------------------------------------------- dry run


def test_dry_run_places_no_orders_but_tracks_state(tmp_path):
    clock = FixedClock(datetime(2026, 12, 4, 10, 30, tzinfo=IST))
    client = FakeDhanClient()
    cfg, bridge = _bridge(tmp_path, clock, client=client, dry_run=True)
    _write_state(cfg.execution_state_path, open_positions=[_pos("BUY")])
    report = bridge.tick()
    assert report["entered"] == [KEY_BUY]
    assert client.orders == []
    entry = _saved(tmp_path)["positions"][KEY_BUY]
    assert entry["status"] == "OPEN"
    assert entry["entry_order_id"].startswith("DRY-")

    closed = _pos("BUY", exit_price=25750.0, exit_time="2026-12-04 11:00:00",
                  exit_reason="Target", realized_pnl=88.0)
    _write_state(cfg.execution_state_path, open_positions=[], closed_positions=[closed])
    bridge.tick()
    assert client.orders == []
    entry = _saved(tmp_path)["positions"][KEY_BUY]
    assert entry["status"] == "EXITED"
    assert entry["exit_reason"] == "framework_closed"


# ---------------------------------------------------------------- limits


def test_max_open_positions_caps_entries(tmp_path):
    clock = FixedClock(datetime(2026, 12, 4, 10, 30, tzinfo=IST))
    client = FakeDhanClient()
    cfg, bridge = _bridge(tmp_path, clock, client=client, max_open_positions=1)
    _write_state(cfg.execution_state_path, open_positions=[
        _pos("BUY", entry_time="2026-12-04 10:12:00"),
        _pos("BUY", entry_time="2026-12-04 10:33:00", entry_price=25681.75),
    ])
    report = bridge.tick()
    assert report["entered"] == ["2026-12-04 10:12:00|25661.95"]
    assert len(_buys(client)) == 1


def test_max_daily_orders_caps_placements(tmp_path):
    clock = FixedClock(datetime(2026, 12, 4, 10, 30, tzinfo=IST))
    client = FakeDhanClient()
    cfg, bridge = _bridge(tmp_path, clock, client=client, max_daily_orders=1)
    _write_state(cfg.execution_state_path, open_positions=[_pos("BUY")])
    bridge.tick()

    _write_state(cfg.execution_state_path, open_positions=[
        _pos("BUY", entry_time="2026-12-04 10:33:00", entry_price=25681.75),
    ])
    report = bridge.tick()
    assert report["entered"] == []
    assert len(_buys(client)) == 1


def test_missing_source_file_is_graceful(tmp_path):
    clock = FixedClock(datetime(2026, 12, 4, 10, 30, tzinfo=IST))
    client = FakeDhanClient()
    cfg, bridge = _bridge(tmp_path, clock, client=client)
    report = bridge.tick()
    assert report["entered"] == []
    assert report["warnings"]


# ------------------------------------------------------------- file watcher


def test_is_relevant_filtering(tmp_path):
    clock = FixedClock(datetime(2026, 12, 4, 10, 30, tzinfo=IST))
    cfg, bridge = _bridge(tmp_path, clock)
    # explicit file mode: only the exact file name matches
    cfg.execution_state_path = str(tmp_path / "execution_state_2026-12-04.json")
    assert bridge._is_relevant(
        str(tmp_path / "execution_state_2026-12-04.json"),
        "execution_state_2026-12-04.json",
    )
    assert not bridge._is_relevant(
        str(tmp_path / "execution_state_2026-12-05.json"),
        "execution_state_2026-12-04.json",
    )
    assert not bridge._is_relevant(str(tmp_path / "bars_1m.csv"),
                                   "execution_state_2026-12-04.json")

    # auto-detect mode: any execution_state_*.json anywhere under exports
    cfg.execution_state_path = ""
    assert bridge._is_relevant(
        str(tmp_path / "live_feed_20261204" / "execution_state_2026-12-04.json"),
        "execution_state_*.json",
    )
    assert bridge._is_relevant(str(tmp_path / "execution_state_2026-12-05.json"),
                               "execution_state_*.json")
    assert not bridge._is_relevant(str(tmp_path / "preset_comparison_1.csv"),
                                   "execution_state_*.json")


def test_watch_targets(tmp_path):
    clock = FixedClock(datetime(2026, 12, 4, 10, 30, tzinfo=IST))
    cfg, bridge = _bridge(tmp_path, clock)
    cfg.execution_state_path = str(tmp_path / "state.json")
    dirs, name = bridge._watch_targets()
    assert dirs == [str(tmp_path)]
    assert name == "state.json"

    cfg.execution_state_path = ""
    dirs, name = bridge._watch_targets()
    assert dirs == [cfg.exports_dir]
    assert name == "execution_state_*.json"


class CountingBridge(LiveOrderBridge):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ticks = 0

    def tick(self):
        self.ticks += 1
        return super().tick()


def test_watch_loop_reacts_only_to_relevant_events(tmp_path):
    from watchfiles import Change

    clock = FixedClock(datetime(2026, 12, 4, 10, 30, tzinfo=IST))
    cfg, bridge = _bridge(tmp_path, clock, client=FakeDhanClient())
    counting = CountingBridge(cfg, client=FakeDhanClient(), scrip=FakeScrip(), clock=clock)
    state_file = Path(cfg.execution_state_path)
    _write_state(state_file, open_positions=[])

    other = tmp_path / "live_feed_run.log"
    other.write_text("hello")

    def fake_watch(*paths, **kwargs):
        assert kwargs.get("recursive") is True
        yield [(Change.modified, str(state_file))]   # relevant -> tick
        yield [(Change.modified, str(other))]        # irrelevant -> ignored
        yield [(Change.added, str(state_file))]      # relevant -> tick
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        counting._watch_loop(watch_fn=fake_watch)

    assert counting.ticks == 3  # initial scan + 2 relevant events


def test_run_falls_back_to_polling_without_watchfiles(tmp_path, monkeypatch):
    clock = FixedClock(datetime(2026, 12, 4, 10, 30, tzinfo=IST))
    cfg, bridge = _bridge(tmp_path, clock)
    monkeypatch.setattr(LiveOrderBridge, "_watch_available", staticmethod(lambda: False))
    monkeypatch.setattr(bridge, "_poll_loop", lambda: (_ for _ in ()).throw(KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        bridge.run()


# ---------------------------------------------------------------- premiums


def test_dry_run_records_premiums_from_ltp(tmp_path):
    clock = FixedClock(datetime(2026, 12, 4, 10, 30, tzinfo=IST))
    client = FakeDhanClient()
    client.ltp = 48.65
    cfg, bridge = _bridge(tmp_path, clock, client=client, dry_run=True)
    _write_state(cfg.execution_state_path, open_positions=[_pos("BUY")])

    bridge.tick()
    entry = _saved(tmp_path)["positions"][KEY_BUY]
    assert entry["OptionEntryPr"] == 48.65  # LTP at entry tick
    assert entry["OptionExitPr"] is None

    client.ltp = 50.05
    closed = _pos("BUY", exit_price=25750.0, exit_time="2026-12-04 11:00:00",
                  exit_reason="Target", realized_pnl=88.0)
    _write_state(cfg.execution_state_path, open_positions=[], closed_positions=[closed])
    bridge.tick()
    entry = _saved(tmp_path)["positions"][KEY_BUY]
    assert entry["OptionEntryPr"] == 48.65
    assert entry["OptionExitPr"] == 50.05  # LTP at exit tick


def test_live_records_premiums_from_order_fills(tmp_path):
    clock = FixedClock(datetime(2026, 12, 4, 10, 30, tzinfo=IST))
    client = FakeDhanClient()
    cfg, bridge = _bridge(tmp_path, clock, client=client)
    _write_state(cfg.execution_state_path, open_positions=[_pos("BUY")])

    bridge.tick()
    entry = _saved(tmp_path)["positions"][KEY_BUY]
    assert entry["OptionEntryPr"] == 111.0  # BUY fill price from the order
    assert entry["OptionExitPr"] is None

    closed = _pos("BUY", exit_price=25750.0, exit_time="2026-12-04 11:00:00",
                  exit_reason="Target", realized_pnl=88.0)
    _write_state(cfg.execution_state_path, open_positions=[], closed_positions=[closed])
    bridge.tick()
    entry = _saved(tmp_path)["positions"][KEY_BUY]
    assert entry["OptionExitPr"] == 112.0  # SELL fill price from the order


def test_premium_fetch_failure_leaves_fields_none(tmp_path):
    clock = FixedClock(datetime(2026, 12, 4, 10, 30, tzinfo=IST))
    client = FakeDhanClient()
    client.fail_ltp = True
    cfg, bridge = _bridge(tmp_path, clock, client=client, dry_run=True)
    _write_state(cfg.execution_state_path, open_positions=[_pos("BUY")])

    report = bridge.tick()
    assert report["entered"] == [KEY_BUY]  # trading unaffected by price errors
    entry = _saved(tmp_path)["positions"][KEY_BUY]
    assert entry["OptionEntryPr"] is None
    assert entry["OptionExitPr"] is None


def test_record_premiums_disabled(tmp_path):
    clock = FixedClock(datetime(2026, 12, 4, 10, 30, tzinfo=IST))
    client = FakeDhanClient()
    client.ltp = 48.65
    cfg, bridge = _bridge(tmp_path, clock, client=client, dry_run=True,
                          record_premiums=False)
    _write_state(cfg.execution_state_path, open_positions=[_pos("BUY")])

    bridge.tick()
    entry = _saved(tmp_path)["positions"][KEY_BUY]
    assert entry["OptionEntryPr"] is None
    assert entry["OptionExitPr"] is None
