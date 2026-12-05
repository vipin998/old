"""Parse the NSE option chain response into strikes + summary metrics.

Returns ``(rows, summary)``: rows sorted by strike with ``.call``/``.put``
quotes (None when a leg is missing); summary with total OI and PCR metrics
(OI and volume based).
"""

from typing import Tuple

from .models import ChainSummary, StrikeQuote, StrikeRow


def _as_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _quote(raw) -> StrikeQuote:
    return StrikeQuote(
        strike_price=_as_float(raw.get("strikePrice")),
        expiry_date=str(raw.get("expiryDate") or ""),
        identifier=str(raw.get("identifier") or ""),
        open_interest=_as_float(raw.get("openInterest")),
        change_in_open_interest=_as_float(raw.get("changeinOpenInterest")),
        total_traded_volume=_as_float(raw.get("totalTradedVolume")),
        implied_volatility=_as_float(raw.get("impliedVolatility")),
        last_price=_as_float(raw.get("lastPrice")),
        change=_as_float(raw.get("change")),
        p_change=_as_float(raw.get("pChange")),
        bid_price=_as_float(raw.get("bidprice")),
        ask_price=_as_float(raw.get("askPrice")),
        underlying_value=_as_float(raw.get("underlyingValue")),
    )


def parse_chain(raw: dict, symbol: str, expiry: str = None) -> Tuple[list, ChainSummary]:
    """Parse an NSE option chain payload (records.data).

    When ``expiry`` is given only that expiry's strikes are kept.
    """
    records = (raw or {}).get("records") or {}
    data = records.get("data") or []

    rows = []
    total_call_oi = total_put_oi = 0.0
    total_call_vol = total_put_vol = 0.0
    for entry in data:
        exp_date = str(entry.get("expiryDate") or "")
        if expiry and exp_date.upper() != str(expiry).upper():
            continue
        strike = _as_float(entry.get("strikePrice"))
        call_raw, put_raw = entry.get("CE"), entry.get("PE")
        call = _quote(call_raw) if isinstance(call_raw, dict) else None
        put = _quote(put_raw) if isinstance(put_raw, dict) else None
        rows.append(StrikeRow(strike_price=strike, expiry_date=exp_date,
                              call=call, put=put))
        if call is not None:
            total_call_oi += call.open_interest
            total_call_vol += call.total_traded_volume
        if put is not None:
            total_put_oi += put.open_interest
            total_put_vol += put.total_traded_volume

    rows.sort(key=lambda r: r.strike_price)

    summary = ChainSummary(
        underlying=symbol,
        timestamp=str(records.get("timestamp") or ""),
        total_call_oi=total_call_oi,
        total_put_oi=total_put_oi,
        pcr_oi=(total_put_oi / total_call_oi) if total_call_oi else float("inf"),
        pcr_volume=(total_put_vol / total_call_vol) if total_call_vol else float("inf"),
    )
    return rows, summary
