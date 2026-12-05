import pytest

from optionchain.chain import parse_chain


def _quote(oi: int, volume: int) -> dict:
    return {
        "strikePrice": 25000,
        "expiryDate": "05-Dec-2026",
        "underlying": "NIFTY",
        "identifier": "OPTIDXNIFTY05-12-2026",
        "openInterest": oi,
        "changeinOpenInterest": oi // 10,
        "totalTradedVolume": volume,
        "impliedVolatility": 12.5,
        "lastPrice": 100.0,
        "change": 1.0,
        "pChange": 1.0,
        "bidprice": 99.0,
        "askPrice": 101.0,
        "underlyingValue": 25000.0,
    }


def _raw_response() -> dict:
    return {
        "records": {
            "expiryDates": ["05-Dec-2026", "12-Dec-2026"],
            "timestamp": "05-Dec-2026 10:00:00",
            "underlyingValue": 25000.0,
            "data": [
                {
                    "strikePrice": 24900,
                    "expiryDate": "05-Dec-2026",
                    "CE": {**_quote(100, 50), "strikePrice": 24900},
                    "PE": {**_quote(200, 40), "strikePrice": 24900},
                },
                {
                    "strikePrice": 25000,
                    "expiryDate": "05-Dec-2026",
                    "CE": {**_quote(50, 30), "strikePrice": 25000},
                    "PE": {**_quote(150, 20), "strikePrice": 25000},
                },
                {
                    "strikePrice": 25100,
                    "expiryDate": "12-Dec-2026",
                    "CE": {**_quote(10, 5), "strikePrice": 25100},
                },
            ],
        }
    }


def test_summary_totals_and_pcr():
    _, summary = parse_chain(_raw_response(), "NIFTY")
    assert summary.total_call_oi == 160
    assert summary.total_put_oi == 350
    assert summary.pcr_oi == pytest.approx(350 / 160)
    assert summary.pcr_volume == pytest.approx(60 / 85)


def test_expiry_filter():
    rows, _ = parse_chain(_raw_response(), "NIFTY", expiry="05-DEC-2026")
    assert [row.strike_price for row in rows] == [24900.0, 25000.0]


def test_strikes_are_sorted_and_missing_legs_are_none():
    rows, _ = parse_chain(_raw_response(), "NIFTY")
    assert [row.strike_price for row in rows] == [24900.0, 25000.0, 25100.0]
    assert rows[-1].put is None
    assert rows[-1].call is not None


def test_pcr_oi_is_inf_without_calls():
    raw = _raw_response()
    for entry in raw["records"]["data"]:
        entry.pop("CE", None)
    _, summary = parse_chain(raw, "NIFTY")
    assert summary.total_call_oi == 0
    assert summary.pcr_oi == float("inf")
