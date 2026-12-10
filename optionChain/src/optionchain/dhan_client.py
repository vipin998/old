"""Minimal Dhan API v2 trading client (pure ``requests``, no SDK).

Covers exactly what the live-order bridge needs: order placement, order
status and day positions. Reference: https://dhanhq.co/docs/v2/

Notes
-----
* Order placement APIs require the calling IP to be whitelisted in the
  Dhan developer portal (static IP).
* For F&O the ``quantity`` must be a multiple of the contract lot size
  (e.g. NIFTY lot 75 -> quantity 75 for one lot).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import requests

BASE_URL = "https://api.dhan.co/v2"


class DhanError(RuntimeError):
    """Raised when the Dhan API returns an error or rejects a call."""


def _data_of(payload: Any) -> Any:
    if isinstance(payload, dict) and "data" in payload:
        return payload["data"]
    return payload


class DhanClient:
    def __init__(self, client_id: str, access_token: str,
                 base_url: str = BASE_URL, timeout: float = 15,
                 session: Optional[requests.Session] = None):
        if not client_id or not access_token:
            raise DhanError("DHAN_CLIENT_ID / DHAN_ACCESS_TOKEN are required")
        self.client_id = str(client_id)
        self.access_token = str(access_token)
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = session or requests.Session()

    def _headers(self) -> Dict[str, str]:
        return {
            "Content-Type": "application/json",
            "access-token": self.access_token,
        }

    def _request(self, method: str, path: str, payload: Optional[dict] = None,
                 extra_headers: Optional[dict] = None) -> Any:
        url = f"{self.base_url}{path}"
        headers = self._headers()
        if extra_headers:
            headers.update(extra_headers)
        try:
            resp = self.session.request(
                method, url, headers=headers, json=payload, timeout=self.timeout
            )
        except requests.RequestException as exc:
            raise DhanError(f"Dhan request failed: {exc}") from exc
        if resp.status_code >= 400:
            raise DhanError(f"Dhan HTTP {resp.status_code}: {resp.text[:300]}")
        try:
            body = resp.json()
        except ValueError as exc:
            raise DhanError(f"Dhan returned non-JSON response: {resp.text[:200]}") from exc
        if isinstance(body, dict) and str(body.get("status", "")).lower() in ("failure", "error"):
            raise DhanError(f"Dhan API failure: {body}")
        return _data_of(body)

    def place_order(self, *, transaction_type: str, exchange_segment: str,
                    product_type: str, order_type: str, validity: str,
                    security_id: str, quantity: int,
                    price: float = 0.0, trigger_price: float = 0.0,
                    disclosed_quantity: int = 0,
                    correlation_id: Optional[str] = None) -> Dict[str, Any]:
        """Place an order. Returns the order dict (``orderId``, ``orderStatus``...)."""
        payload = {
            "dhanClientId": self.client_id,
            "transactionType": str(transaction_type).upper(),
            "exchangeSegment": str(exchange_segment).upper(),
            "productType": str(product_type).upper(),
            "orderType": str(order_type).upper(),
            "validity": str(validity).upper(),
            "securityId": str(security_id),
            "quantity": int(quantity),
            "disclosedQuantity": int(disclosed_quantity or 0),
            "price": float(price or 0.0),
            "triggerPrice": float(trigger_price or 0.0),
            "afterMarketOrder": False,
            "boProfitValue": 0,
            "boStopLossValue": 0,
        }
        if correlation_id:
            payload["correlationId"] = str(correlation_id)[:30]
        data = self._request("POST", "/orders", payload)
        if isinstance(data, list):
            data = data[0] if data else {}
        if not isinstance(data, dict):
            raise DhanError(f"Unexpected place_order response: {data!r}")
        return data

    def get_positions(self) -> List[Dict[str, Any]]:
        """Current day positions (list of dicts with ``securityId``, ``netQty``...)."""
        data = self._request("GET", "/positions")
        return data if isinstance(data, list) else []

    def get_order_status(self, order_id: str) -> Dict[str, Any]:
        data = self._request("GET", f"/orders/{order_id}")
        if isinstance(data, list):
            data = data[0] if data else {}
        return data if isinstance(data, dict) else {}

    def get_order_list(self) -> List[Dict[str, Any]]:
        data = self._request("GET", "/orders")
        return data if isinstance(data, list) else []

    def fetch_ltp(self, security_id: str, exchange_segment: str) -> float:
        """Last traded price of one instrument (POST /marketfeed/ltp).

        Requires the Dhan Data APIs plan on the account. Returns the
        ``last_price`` float or raises DhanError."""
        segment = str(exchange_segment).upper()
        data = self._request(
            "POST", "/marketfeed/ltp", {segment: [int(security_id)]},
            extra_headers={"client-id": self.client_id},
        )
        seg = (data or {}).get(segment, {}) if isinstance(data, dict) else {}
        row = seg.get(str(security_id)) if isinstance(seg, dict) else None
        ltp = row.get("last_price") if isinstance(row, dict) else None
        if ltp is None:
            raise DhanError(f"No LTP in marketfeed response: {data!r}")
        return float(ltp)

    def get_order_traded_price(self, order_id: str) -> Optional[float]:
        """Average traded price of a filled order, or None when not traded.

        Reads ``averageTradedPrice`` (falling back to ``tradedPrice``) from
        GET /orders/{order_id}."""
        data = self.get_order_status(order_id)
        for key in ("averageTradedPrice", "tradedPrice"):
            value = data.get(key)
            if value in (None, "", 0):
                continue
            try:
                return float(value)
            except (TypeError, ValueError):
                continue
        return None
