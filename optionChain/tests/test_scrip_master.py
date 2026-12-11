"""Tests for scrip-master parsing and option contract resolution."""

from datetime import date

import pytest

from optionchain.scrip_master import OptionContract, ScripMaster, parse_expiry

HEADER = (
    "SEM_EXM_EXCH_ID,SEM_SEGMENT,SEM_SMST_SECURITY_ID,SEM_INSTRUMENT_NAME,"
    "SEM_EXPIRY_CODE,SEM_TRADING_SYMBOL,SEM_LOT_UNITS,SEM_CUSTOM_SYMBOL,"
    "SEM_EXPIRY_DATE,SEM_STRIKE_PRICE,SEM_OPTION_TYPE,SEM_TICK_SIZE,"
    "SEM_EXPIRY_FLAG,SEM_EXCH_INSTRUMENT_TYPE,SEM_SERIES,SM_SYMBOL_NAME\n"
)

ROWS = [
    "NSE,D,35000,OPTIDX,0,NIFTY-Dec2026-25600-CE,75.0,NIFTY 10 DEC 25600 CALL,2026-12-10 15:30:00,25600.00000,CE,0.0500,M,OP,,",
    "NSE,D,35001,OPTIDX,0,NIFTY-Dec2026-25600-PE,75.0,NIFTY 10 DEC 25600 PUT,2026-12-10 15:30:00,25600.00000,PE,0.0500,M,OP,,",
    "NSE,D,35002,OPTIDX,0,NIFTY-Dec2026-25650-CE,75.0,NIFTY 10 DEC 25650 CALL,2026-12-10 15:30:00,25650.00000,CE,0.0500,M,OP,,",
    "NSE,D,35003,OPTIDX,0,NIFTY-Dec2026-25650-PE,75.0,NIFTY 10 DEC 25650 PUT,2026-12-10 15:30:00,25650.00000,PE,0.0500,M,OP,,",
    "NSE,D,35004,OPTIDX,0,NIFTY-Dec2026-25700-CE,75.0,NIFTY 10 DEC 25700 CALL,2026-12-10 15:30:00,25700.00000,CE,0.0500,M,OP,,",
    "NSE,D,35005,OPTIDX,0,NIFTY-Dec2026-25700-PE,75.0,NIFTY 10 DEC 25700 PUT,2026-12-10 15:30:00,25700.00000,PE,0.0500,M,OP,,",
    "NSE,D,35006,OPTIDX,0,NIFTY-Dec2026-25800-CE,75.0,NIFTY 10 DEC 25800 CALL,2026-12-10 15:30:00,25800.00000,CE,0.0500,M,OP,,",
    "NSE,D,35007,OPTIDX,0,NIFTY-Dec2026-25800-PE,75.0,NIFTY 10 DEC 25800 PUT,2026-12-10 15:30:00,25800.00000,PE,0.0500,M,OP,,",
    "NSE,D,35100,OPTIDX,0,NIFTY-Dec2026-25600-CE,75.0,NIFTY 17 DEC 25600 CALL,2026-12-17 15:30:00,25600.00000,CE,0.0500,M,OP,,",
    "NSE,D,35101,OPTIDX,0,NIFTY-Dec2026-25600-PE,75.0,NIFTY 17 DEC 25600 PUT,2026-12-17 15:30:00,25600.00000,PE,0.0500,M,OP,,",
    # another NSE derivative underlying - excluded by the symbol filter
    "NSE,D,35500,OPTIDX,0,BANKNIFTY-Dec2026-50000-CE,30.0,BANKNIFTY 08 DEC 50000 CALL,2026-12-08 15:30:00,50000.00000,CE,5.0000,M,OP,,",
    # non-NSE rows must be ignored
    "BSE,D,99999,OPTIDX,0,SENSEX-Dec2026-25600-CE,25.0,SENSEX 25 DEC 25600 CALL,2026-12-25 15:30:00,25600.00000,CE,5.0000,Q,OPTIDX,,BSXOPT",
    "BSE,C,88888,OPTSTK,0,RELIANCE-Jan2027-3000-CE,500.0,RELIANCE 28 JAN 3000 CALL,2027-01-28 15:30:00,3000.00000,CE,0.0500,Q,OPTSTK,,RELIANCE",
]


@pytest.fixture
def master(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "scrip_master_20261208.csv").write_text(HEADER + "\n".join(ROWS))
    return ScripMaster(cache_dir=str(cache), url="http://127.0.0.1:9/unused",
                       today=date(2026, 12, 8))


def test_rows_filter_nse_fno_and_symbol(master):
    rows = list(master.rows("NIFTY"))
    assert len(rows) == 10
    assert all(r["security_id"].startswith("35") for r in rows)
    # without a symbol filter: all NSE derivatives (NIFTY + BANKNIFTY rows)
    rows_no_symbol = list(master.rows())
    assert len(rows_no_symbol) == 11


def test_available_expiries(master):
    assert master.available_expiries("NIFTY") == [date(2026, 12, 10), date(2026, 12, 17)]


def test_pick_expiry_weekly(master):
    assert master.pick_expiry("NIFTY", "weekly") == date(2026, 12, 10)
    # far expiry falls back to the nearest available overall
    assert master.pick_expiry("NIFTY", "weekly", max_days=1) == date(2026, 12, 10)


def test_pick_expiry_monthly(master):
    # furthest expiry within the window (Dec 17 beats Dec 10)
    assert master.pick_expiry("NIFTY", "monthly", max_days=45) == date(2026, 12, 17)
    # window too small to reach Dec 17 -> nearest within it
    assert master.pick_expiry("NIFTY", "monthly", max_days=2) == date(2026, 12, 10)
    # case-insensitive
    assert master.pick_expiry("NIFTY", "MONTHLY", max_days=45) == date(2026, 12, 17)


def test_pick_expiry_explicit(master):
    assert master.pick_expiry("NIFTY", "10-DEC-2026") == date(2026, 12, 10)
    assert master.pick_expiry("NIFTY", "2026-12-17") == date(2026, 12, 17)
    with pytest.raises(ValueError):
        master.pick_expiry("NIFTY", "01-JAN-2030")


def test_find_option_nearest_strike(master):
    contract = master.find_option("NIFTY", date(2026, 12, 10), "CE", 25661.95)
    assert contract == OptionContract(
        security_id="35002", trading_symbol="NIFTY-Dec2026-25650-CE",
        strike=25650.0, option_type="CE", lot_size=75, expiry=date(2026, 12, 10),
    )


def test_find_option_pe_and_tolerance(master):
    contract = master.find_option("NIFTY", "2026-12-10", "PE", 25670.0)
    assert contract.option_type == "PE"
    assert contract.strike == 25650.0  # 20 pts away beats 25700 (30 pts)

    # nearest strike is returned even outside the tolerance band
    far = master.find_option("NIFTY", "2026-12-10", "CE", 24000.0, tolerance=50.0)
    assert far.strike == 25600.0


def test_find_option_missing_raises(master):
    with pytest.raises(ValueError):
        master.find_option("NIFTY", "2030-01-01", "CE", 25600.0)


def test_find_option_itm_offset(master):
    # PE: offset pushes the target ABOVE spot (ITM puts)
    pe = master.find_option("NIFTY", "2026-12-10", "PE", 25670.0, strike_offset=120.0)
    assert pe.strike == 25800.0   # target 25790 -> nearest strike 25800

    # CE: offset pushes the target BELOW spot (ITM calls)
    ce = master.find_option("NIFTY", "2026-12-10", "CE", 25661.95, strike_offset=100.0)
    assert ce.strike == 25600.0   # target 25561.95 -> nearest strike 25600

    # zero offset keeps the legacy nearest-strike behaviour
    atm = master.find_option("NIFTY", "2026-12-10", "CE", 25661.95, strike_offset=0.0)
    assert atm.strike == 25650.0


def test_parse_expiry_formats():
    assert parse_expiry("2026-12-11") == date(2026, 12, 11)
    assert parse_expiry("11-DEC-2026") == date(2026, 12, 11)
    with pytest.raises(ValueError):
        parse_expiry("not-a-date")
