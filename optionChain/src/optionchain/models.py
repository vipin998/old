"""Dataclasses for option chain quotes."""

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class StrikeQuote:
    strike_price: float
    expiry_date: str
    identifier: str = ""
    open_interest: float = 0.0
    change_in_open_interest: float = 0.0
    total_traded_volume: float = 0.0
    implied_volatility: float = 0.0
    last_price: float = 0.0
    change: float = 0.0
    p_change: float = 0.0
    bid_price: float = 0.0
    ask_price: float = 0.0
    underlying_value: float = 0.0


@dataclass
class StrikeRow:
    strike_price: float
    expiry_date: str
    call: Optional[StrikeQuote]
    put: Optional[StrikeQuote]


@dataclass
class ChainSummary:
    underlying: str
    timestamp: str = ""
    total_call_oi: float = 0.0
    total_put_oi: float = 0.0
    pcr_oi: float = 0.0
    pcr_volume: float = 0.0
