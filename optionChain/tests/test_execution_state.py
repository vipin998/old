"""Tests for execution_state reading and position identity."""

import json
from datetime import date

from optionchain.execution_state import (
    find_execution_state,
    load_state,
    position_key,
    position_map,
)


def test_position_key_normalizes_timezone_and_rounds_price():
    assert position_key("2026-12-04 10:12:00+05:30", 25661.95) == "2026-12-04 10:12:00|25661.95"
    assert position_key("2026-12-04 10:12:00", 25661.95) == "2026-12-04 10:12:00|25661.95"
    assert position_key("2026-12-04 11:09:00", 25783.05) == "2026-12-04 11:09:00|25783.05"
    # long float prices round to 2dp so open/closed snapshots match
    assert position_key("2026-12-04 10:12:00", 25761.81108464768) == "2026-12-04 10:12:00|25761.81"


def test_position_map_builds_keyed_map():
    state = {
        "open_positions": [
            {"entry_time": "2026-12-04 10:12:00", "entry_price": 25661.95, "direction": "BUY"},
            {"entry_time": "2026-12-04 11:09:00", "entry_price": 25783.05, "direction": "BUY"},
        ],
        "closed_positions": [],
    }
    open_map = position_map(state, "open_positions")
    assert set(open_map) == {"2026-12-04 10:12:00|25661.95", "2026-12-04 11:09:00|25783.05"}
    assert open_map["2026-12-04 10:12:00|25661.95"]["direction"] == "BUY"
    assert position_map(state, "closed_positions") == {}


def test_find_execution_state_prefers_today(tmp_path):
    exports = tmp_path / "exports"
    today_dir = exports / "live_feed_20261206"
    old_dir = exports / "live_feed_20261205"
    today_dir.mkdir(parents=True)
    old_dir.mkdir(parents=True)
    today_file = today_dir / "execution_state_2026-12-06.json"
    old_file = old_dir / "execution_state_2026-12-05.json"
    today_file.write_text(json.dumps({"open_positions": []}))
    old_file.write_text(json.dumps({"open_positions": []}))

    assert find_execution_state(exports, today=date(2026, 12, 6)) == today_file
    # no folder for this day -> fall back to the most recent one
    assert find_execution_state(exports, today=date(2026, 12, 8)) == today_file
    assert find_execution_state(tmp_path / "nope") is None


def test_load_state_roundtrip(tmp_path):
    path = tmp_path / "state.json"
    path.write_text(json.dumps({"open_positions": [], "realized_pnl": 12.3}))
    assert load_state(path) == {"open_positions": [], "realized_pnl": 12.3}
