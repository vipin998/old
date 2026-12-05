"""Unit tests for flatten_option_chain (Dhan option chain response parsing)."""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.repositories.dhan_repository import flatten_option_chain


def test_flatten_nested_oc_dict():
    raw = {
        "data": {
            "last_price": 25893.25,
            "oc": {
                "25800.000000": {
                    "ce": {"last_price": 140.2, "security_id": 42528,
                           "top_bid_price": 140.1, "top_ask_price": 140.3},
                    "pe": {"last_price": 124.8, "security_id": 42529,
                           "top_bid_price": 124.7, "top_ask_price": 124.9},
                },
                "25850.000000": {
                    "ce": {"last_price": 110.5, "security_id": 42530},
                },
            },
        },
        "status": "success",
    }
    entries = flatten_option_chain(raw)
    assert len(entries) == 3
    ce = next(e for e in entries if e["option_type"] == "CE"
              and e["strike_price"] == 25800.0)
    pe = next(e for e in entries if e["option_type"] == "PE"
              and e["strike_price"] == 25800.0)
    assert ce["ltp"] == 140.2
    assert ce["security_id"] == 42528
    assert ce["top_bid_price"] == 140.1
    assert pe["ltp"] == 124.8
    # Missing pe leg is skipped.
    assert not any(e["strike_price"] == 25850.0
                   and e["option_type"] == "PE" for e in entries)


def test_flatten_accepts_unwrapped_and_flat():
    unwrapped = {"oc": {"25900.000000": {"ce": {"last_price": 95.0}}}}
    entries = flatten_option_chain(unwrapped)
    assert entries == [{
        "last_price": 95.0, "strike_price": 25900.0, "option_type": "CE",
        "ltp": 95.0, "security_id": None,
    }]

    flat = [{"strike_price": 25900.0, "option_type": "CE", "ltp": 95.0}]
    assert flatten_option_chain(flat) == flat

    assert flatten_option_chain({"status": "failure", "data": ""}) == []
    assert flatten_option_chain(None) == []
