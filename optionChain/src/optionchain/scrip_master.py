"""Resolve option contracts (Dhan security id, lot size) from the Dhan
scrip-master CSV: https://images.dhan.co/api-data/api-scrip-master.csv

The CSV is downloaded at most once per day and cached under the cache dir,
so repeated scans during a session never re-download it.

CSV columns (compact master)::

    SEM_EXM_EXCH_ID, SEM_SEGMENT, SEM_SMST_SECURITY_ID, SEM_INSTRUMENT_NAME,
    SEM_EXPIRY_CODE, SEM_TRADING_SYMBOL, SEM_LOT_UNITS, SEM_CUSTOM_SYMBOL,
    SEM_EXPIRY_DATE, SEM_STRIKE_PRICE, SEM_OPTION_TYPE, SEM_TICK_SIZE,
    SEM_EXPIRY_FLAG, SEM_EXCH_INSTRUMENT_TYPE, SEM_SERIES, SM_SYMBOL_NAME
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Iterable, List, Optional

import requests

_EPOCH = date(1970, 1, 1)


def parse_expiry(text: str) -> date:
    """Parse an expiry in YYYY-MM-DD or DD-MMM-YYYY form."""
    text = text.strip()
    for fmt in ("%Y-%m-%d", "%d-%b-%Y", "%d-%B-%Y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"Cannot parse expiry {text!r} (use DD-MMM-YYYY or YYYY-MM-DD)")


def itm_target(underlying_price: float, option_type: str,
               strike_offset: float) -> float:
    """The strike target for an ITM-biased contract selection.

    A PE is ITM when its strike is ABOVE the underlying; a CE is ITM when
    its strike is BELOW it. ``strike_offset`` is therefore added for PE and
    subtracted for CE. An offset of ``0`` returns the underlying price
    (legacy nearest-strike behaviour).
    """
    offset = abs(float(strike_offset or 0.0))
    if str(option_type or "").strip().upper() == "PE":
        return float(underlying_price) + offset
    return float(underlying_price) - offset


def _as_int(value, default: int) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _as_float(value, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _parse_row(row: dict) -> dict:
    expiry = _EPOCH
    raw_expiry = str(row.get("SEM_EXPIRY_DATE") or "").strip()
    if raw_expiry:
        try:
            expiry = datetime.strptime(raw_expiry[:10], "%Y-%m-%d").date()
        except ValueError:
            pass
    return {
        "security_id": str(row.get("SEM_SMST_SECURITY_ID") or "").strip(),
        "trading_symbol": str(row.get("SEM_TRADING_SYMBOL") or "").strip(),
        "instrument": str(row.get("SEM_INSTRUMENT_NAME") or "").strip(),
        "lot_size": _as_int(row.get("SEM_LOT_UNITS"), 1),
        "expiry": expiry,
        "strike": _as_float(row.get("SEM_STRIKE_PRICE"), 0.0),
        "option_type": str(row.get("SEM_OPTION_TYPE") or "").strip().upper(),
    }


@dataclass(frozen=True)
class OptionContract:
    security_id: str
    trading_symbol: str
    strike: float
    option_type: str  # CE | PE
    lot_size: int
    expiry: date


class ScripMaster:
    """Cached access to the Dhan scrip-master CSV (NSE F&O only)."""

    def __init__(self, cache_dir, url: str,
                 session: Optional[requests.Session] = None,
                 today: Optional[date] = None):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.url = url
        self.session = session or requests.Session()
        self.today = today or date.today()

    # ------------------------------------------------------------------ cache
    def cached_csv(self, refresh: bool = False) -> Path:
        path = self.cache_dir / f"scrip_master_{self.today:%Y%m%d}.csv"
        if not path.is_file() or refresh:
            self._download(path)
        return path

    def _download(self, path: Path) -> None:
        resp = self.session.get(self.url, timeout=60)
        resp.raise_for_status()
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(resp.content)
        os.replace(tmp, path)

    # ------------------------------------------------------------------ rows
    def rows(self, symbol: Optional[str] = None, refresh: bool = False) -> Iterable[dict]:
        """Yield normalized rows for NSE derivatives (F&O).

        When ``symbol`` is given, only rows whose trading symbol starts with
        ``SYMBOL-`` are returned (e.g. ``NIFTY-``)."""
        prefix = f"{symbol.upper()}-" if symbol else ""
        with self.cached_csv(refresh=refresh).open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                if row.get("SEM_EXM_EXCH_ID") != "NSE":
                    continue
                if row.get("SEM_SEGMENT") != "D":
                    continue
                if prefix and not str(row.get("SEM_TRADING_SYMBOL") or "").startswith(prefix):
                    continue
                yield _parse_row(row)

    def available_expiries(self, symbol: str, refresh: bool = False) -> List[date]:
        expiries = {
            row["expiry"] for row in self.rows(symbol, refresh=refresh)
            if row["expiry"] > _EPOCH
        }
        return sorted(expiries)

    # -------------------------------------------------------------- selection
    def pick_expiry(self, symbol: str, requested: str = "weekly",
                    max_days: int = 8, refresh: bool = False) -> date:
        """Resolve the requested expiry to an actual contract expiry date.

        ``requested`` may be ``weekly`` (nearest expiry on/after today, capped
        at ``max_days`` with a nearest-overall fallback), ``monthly`` (the
        furthest expiry within ``max_days`` - less theta decay for intraday
        holds), or an explicit date.
        """
        expiries = self.available_expiries(symbol, refresh=refresh)
        if not expiries:
            raise ValueError(
                f"No option expiries found for {symbol} in scrip master "
                f"(cache: {self.cached_csv()})"
            )
        requested_l = str(requested or "").strip().lower()
        if requested_l == "monthly":
            upcoming = [d for d in expiries if d >= self.today]
            if upcoming:
                within = [d for d in upcoming if (d - self.today).days <= max_days]
                if within:
                    return within[-1]   # furthest expiry inside the window
                return upcoming[0]      # window too small: nearest overall
            return expiries[-1]
        if requested_l != "weekly":
            wanted = parse_expiry(str(requested))
            if wanted in expiries:
                return wanted
            nearest = min(expiries, key=lambda d: abs((d - wanted).days))
            if abs((nearest - wanted).days) <= 2:
                return nearest
            raise ValueError(
                f"Expiry {requested} not in scrip master for {symbol} "
                f"(nearest: {nearest.isoformat()})"
            )
        upcoming = [d for d in expiries if d >= self.today]
        if upcoming:
            nearest = upcoming[0]
            if (nearest - self.today).days > max_days:
                # No near-dated expiry; use the nearest one anyway but the
                # caller may want to know it is far out.
                return nearest
            return nearest
        return expiries[-1]

    def find_option(self, symbol: str, expiry, option_type: str,
                    underlying_price: float, tolerance: float = 50.0,
                    strike_offset: float = 0.0,
                    refresh: bool = False) -> OptionContract:
        """Return the option contract for the given symbol/expiry/type.

        ``strike_offset`` shifts the strike target into the option's ITM
        direction (PE: above spot, CE: below spot). ``0`` keeps the legacy
        behaviour of picking the strike nearest to ``underlying_price``. A
        positive offset buys intrinsic value instead of time value, so the
        option tracks the index almost 1:1 and bleeds far less theta/vega on
        intraday holds.

        A strike farther than ``tolerance`` points from the (offset) target
        is still returned (it is the nearest available) - check
        ``abs(contract.strike - target)`` if a strict limit is needed.
        """
        if isinstance(expiry, str):
            expiry = parse_expiry(expiry)
        wanted = str(option_type or "").upper()
        candidates = [
            row for row in self.rows(symbol, refresh=refresh)
            if row["expiry"] == expiry and row["option_type"] == wanted
        ]
        if not candidates:
            raise ValueError(
                f"No {wanted} contracts found for {symbol} expiry "
                f"{expiry.isoformat()}"
            )
        target = itm_target(float(underlying_price), wanted, float(strike_offset or 0.0))
        best = min(candidates, key=lambda r: abs(r["strike"] - target))
        return OptionContract(
            security_id=best["security_id"],
            trading_symbol=best["trading_symbol"],
            strike=best["strike"],
            option_type=best["option_type"],
            lot_size=best["lot_size"],
            expiry=best["expiry"],
        )
