"""Live order bridge: mirror the EMA framework's paper execution_state into
real-market orders on Dhan.

How it works
------------
* Watches ``exports/live_feed_YYYYMMDD/execution_state_YYYY-MM-DD.json``.
* Every position appearing under ``open_positions`` is entered for real:
  ``direction BUY``  -> buy the CE (call),
  ``direction SELL`` -> buy the PE (put),
  strike at ``strike_offset`` points ITM of ``entry_price`` (0 = nearest
  strike; tolerance: ``strike_tolerance`` points),
  ``quantity`` is in LOTS (Dhan quantity = lots x lot size from the scrip
  master).
* When the framework closes the position (it moves to ``closed_positions``,
  matched by ``entry_time`` + ``entry_price``) the same contract is sold to
  square off. A broker-side position check prevents accidental shorts.
* After ``eod_square_off_time`` (IST) all remaining bridge-open positions are
  squared off.

Safety
------
* ``dry_run`` is ON by default - nothing is sent to Dhan until you set
  ``DRY_RUN=false`` / ``BRIDGE_DRY_RUN=false`` (or pass ``--live``).
* The bridge state (``data/bridge_state_YYYY-MM-DD.json``, one file per
  date) makes placements idempotent across restarts: an entry/exit is placed
  at most once per position key, and each trading day starts a fresh file.
"""

from __future__ import annotations

import json
import logging
import re
import time as _time
from datetime import date, datetime, time as dt_time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from zoneinfo import ZoneInfo

from .config import BridgeConfig
from .dhan_client import DhanClient, DhanError
from .execution_state import find_execution_state, load_state, position_map
from .scrip_master import ScripMaster, itm_target

try:
    IST = ZoneInfo("Asia/Kolkata")
except Exception:  # no system tzdata (e.g. Windows without the tzdata pkg)
    from datetime import timedelta, timezone

    IST = timezone(timedelta(hours=5, minutes=30))  # IST has no DST

log = logging.getLogger("optionchain.bridge")

_CORR_ALLOWED = re.compile(r"[^a-zA-Z0-9 _-]")


def _entry_day(entry: dict) -> str:
    """Day bucket ('YYYY-MM-DD') for a position's entry_time, or ''."""
    raw = str(entry.get("entry_time") or entry.get("key") or "").strip()
    day = raw[:10]
    if len(day) == 10 and day[4] == "-" and day[7] == "-":
        return day
    return ""


def _ist_now() -> datetime:
    return datetime.now(IST)


def _as_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _correlation(prefix: str, key: str) -> str:
    return _CORR_ALLOWED.sub("-", f"OC-{prefix}-{key}")[:30]


class LiveOrderBridge:
    def __init__(self, config: BridgeConfig,
                 client: Optional[DhanClient] = None,
                 scrip: Optional[ScripMaster] = None,
                 clock: Optional[Callable[[], datetime]] = None):
        self.cfg = config
        self.client = client
        self.clock = clock or _ist_now
        self.scrip = scrip or ScripMaster(
            cache_dir=config.scrip_master_cache_dir or config.state_dir,
            url=config.scrip_master_url,
            today=self.clock().date(),
        )
        self.state_dir = Path(config.state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.state_dir / f"bridge_state_{self.clock().date().isoformat()}.json"
        self.state = self._load_state()

    # ------------------------------------------------------------------ state
    def _load_state(self) -> dict:
        if self.state_path.is_file():
            try:
                with self.state_path.open("r", encoding="utf-8") as fh:
                    return json.load(fh)
            except (OSError, ValueError):
                log.warning("Could not read %s - starting fresh", self.state_path)
        return {"day": "", "positions": {}, "daily_orders": 0}

    def _save_state(self) -> None:
        self._enrich_pnl_totals()
        self.state["updated_at"] = self.clock().isoformat()
        tmp = self.state_path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(self.state, fh, indent=2, default=str)
        tmp.replace(self.state_path)

    def _enrich_pnl_totals(self) -> None:
        """Annotate positions with option PnL and add combined totals.

        For every position that has BOTH OptionEntryPr and OptionExitPr, the
        premium diff (ExitPr - EntryPr) is stored as
        ``framework_exit.realized_option_pnl`` right below the framework's
        ``realized_pnl``. A top-level ``totals`` block sums
        ``realized_pnl`` (framework/futures) and ``realized_option_pnl``
        (option premium diff), and a ``daily_totals`` block repeats the same
        two numbers per trading day (keyed by the position's entry date).
        """
        total_fw = 0.0
        total_opt = 0.0
        fw_by_day: Dict[str, float] = {}
        opt_by_day: Dict[str, float] = {}
        for entry in (self.state.get("positions") or {}).values():
            if not isinstance(entry, dict):
                continue
            day = _entry_day(entry)
            exit_block = entry.get("framework_exit")
            realized = exit_block.get("realized_pnl") if isinstance(exit_block, dict) else None
            if realized is not None:
                try:
                    rp = float(realized)
                except (TypeError, ValueError):
                    rp = None
                if rp is not None:
                    total_fw += rp
                    if day:
                        fw_by_day[day] = fw_by_day.get(day, 0.0) + rp
            entry_pr = entry.get("OptionEntryPr")
            exit_pr = entry.get("OptionExitPr")
            if entry_pr is None or exit_pr is None:
                continue
            try:
                opt_pnl = round(float(exit_pr) - float(entry_pr), 2)
            except (TypeError, ValueError):
                continue
            total_opt += opt_pnl
            if day:
                opt_by_day[day] = opt_by_day.get(day, 0.0) + opt_pnl
            if not isinstance(exit_block, dict):
                exit_block = {}
                entry["framework_exit"] = exit_block
            exit_block["realized_option_pnl"] = opt_pnl
        self.state["totals"] = {
            "total_realized_pnl": round(total_fw, 2),
            "total_realized_option_pnl": round(total_opt, 2),
        }
        days = sorted(set(fw_by_day) | set(opt_by_day))
        self.state["daily_totals"] = {
            d: {
                "total_realized_pnl": round(fw_by_day.get(d, 0.0), 2),
                "total_realized_option_pnl": round(opt_by_day.get(d, 0.0), 2),
            }
            for d in days
        }

    def _roll_day(self) -> None:
        """On a new trading day, retire positions left open from the previous
        session in the previous day's file (INTRADAY positions are auto-squared
        by the broker), then start a fresh per-date state file:
        ``bridge_state_YYYY-MM-DD.json``."""
        today = self.clock().strftime("%Y%m%d")
        if self.state.get("day") == today:
            return
        for entry in self.state.get("positions", {}).values():
            if entry.get("status") == "OPEN":
                entry["status"] = "EXITED"
                entry["exit_reason"] = "previous_session"
                entry["exit_at"] = self.clock().isoformat()
                log.warning(
                    "Marking stale open position %s as exited (new session). "
                    "If the product type is not INTRADAY the real position may "
                    "still exist - check Dhan.", entry.get("key")
                )
        # Persist the retirements into the previous day's file before switching.
        self._save_state()
        self.state_path = self.state_dir / f"bridge_state_{self.clock().date().isoformat()}.json"
        self.state = self._load_state()
        self.state["day"] = today
        self.state["daily_orders"] = 0
        self._save_state()

    # --------------------------------------------------------------- helpers
    def _source_path(self) -> Optional[Path]:
        if self.cfg.execution_state_path:
            return Path(self.cfg.execution_state_path)
        return find_execution_state(self.cfg.exports_dir, today=self.clock().date())

    def _daily_orders(self) -> int:
        return int(self.state.get("daily_orders", 0))

    def _bump_daily_orders(self) -> None:
        self.state["daily_orders"] = self._daily_orders() + 1

    def _open_count(self) -> int:
        return sum(
            1 for p in self.state.get("positions", {}).values()
            if p.get("status") == "OPEN"
        )

    def _entry_age_minutes(self, pos: dict):
        """Age of a position's entry_time in minutes (now - entry_time), or
        None when the entry_time is missing/unparseable. Assumes IST."""
        raw = str(pos.get("entry_time") or "").strip().split("+")[0]
        try:
            ts = datetime.strptime(raw, "%Y-%m-%d %H:%M:%S").replace(tzinfo=IST)
        except (TypeError, ValueError):
            return None
        return max(0.0, (self.clock() - ts).total_seconds() / 60.0)

    def _eod_reached(self) -> bool:
        if not self.cfg.eod_square_off:
            return False
        try:
            hh, mm = self.cfg.eod_square_off_time.split(":")
            cutoff = dt_time(int(hh), int(mm))
        except ValueError:
            return False
        return self.clock().time() >= cutoff

    def _has_position(self, security_id: str, min_qty: int) -> bool:
        """True when the broker shows at least ``min_qty`` long for the
        contract (prevents accidental shorts on exit)."""
        if self.client is None:
            return False
        try:
            positions = self.client.get_positions()
        except DhanError as exc:
            log.error("get_positions failed: %s - refusing to sell %s", exc, security_id)
            return False
        for p in positions or []:
            if str(p.get("securityId")) != str(security_id):
                continue
            net = _as_float(p.get("netQty"))
            held = max(net, _as_float(p.get("dayBuyQty")) - _as_float(p.get("daySellQty")))
            if held >= min_qty:
                return True
        return False

    # ------------------------------------------------------------------ tick
    def tick(self) -> dict:
        """One scan: enter new open positions, exit closed ones, persist state."""
        self._roll_day()
        report: Dict[str, Any] = {"source": None, "entered": [], "exited": [], "warnings": []}

        source = self._source_path()
        if source is None or not source.is_file():
            log.info("No execution_state file found (exports_dir=%s, path=%s)",
                     self.cfg.exports_dir, self.cfg.execution_state_path)
            report["warnings"].append("no execution_state file found")
            self._save_state()
            return report
        report["source"] = str(source)
        self.state["source_file"] = str(source)

        try:
            state = load_state(source)
        except (OSError, ValueError) as exc:
            log.warning("Could not read %s: %s", source, exc)
            report["warnings"].append(f"could not read {source}: {exc}")
            self._save_state()
            return report

        open_map = position_map(state, "open_positions")
        closed_map = position_map(state, "closed_positions")
        open_keys = set(open_map)
        partial = bool(state.get("partial", False))
        if partial:
            log.info("Partial execution_state (early write) - processing exits only")

        # 1) New entries -> buy options (skipped on partial/early writes so
        # the bridge only enters from the final ranked winner's state).
        # Stale-entry guard: a newly promoted winner brings its whole-day
        # open trades at once; entries older than max_entry_age_minutes are
        # skipped so the bridge never buys a signal that fired long ago.
        attempted_now = set()
        if not partial:
            for key in sorted(open_keys):
                if key not in self.state.get("positions", {}):
                    pos = open_map[key]
                    age_min = self._entry_age_minutes(pos)
                    if (self.cfg.max_entry_age_minutes > 0 and age_min is not None
                            and age_min > self.cfg.max_entry_age_minutes):
                        log.info(
                            "Skipping stale entry %s (age %.0f min > %s min)",
                            key, age_min, self.cfg.max_entry_age_minutes,
                        )
                        continue
                    attempted_now.add(key)
                    if self._enter(key, pos):
                        report["entered"].append(key)

        # 1b) Retry failed entries (contract resolution and order placement).
        # Only on later ticks - never twice within the same tick.
        if not partial:
            for key, entry in list(self.state.get("positions", {}).items()):
                if entry.get("status") != "RETRY" or key not in open_keys or key in attempted_now:
                    continue
                if not entry.get("security_id"):
                    # Resolution failed previously - try again (capped attempts)
                    entry["entry_attempts"] = int(entry.get("entry_attempts", 0)) + 1
                    if entry["entry_attempts"] > max(1, self.cfg.entry_retry_attempts):
                        entry["status"] = "FAILED"
                        entry["error"] = (entry.get("error") or "") + \
                            f" (gave up after {entry['entry_attempts']} attempts)"
                        log.error("[%s] %s", key, entry["error"])
                        continue
                    if not self._resolve_contract(entry):
                        continue
                self._place_entry_order(entry)
                if entry.get("status") == "OPEN":
                    report["entered"].append(key)

        # 2) Exits: the framework closed the position, or EOD square-off,
        # or the position vanished from the framework state for too long
        # (phantom retire - only sells when the broker actually has it).
        for key, entry in list(self.state.get("positions", {}).items()):
            if entry.get("status") != "OPEN":
                continue
            if key in open_keys:
                entry["_missing_ticks"] = 0
                continue
            closed = closed_map.get(key)
            if closed is not None:
                if self._exit(key, entry, reason="framework_closed", closed=closed):
                    report["exited"].append(key)
            elif self._eod_reached():
                if self._exit(key, entry, reason="eod_square_off", closed=None):
                    report["exited"].append(key)
            else:
                missing = int(entry.get("_missing_ticks", 0)) + 1
                entry["_missing_ticks"] = missing
                if missing >= max(1, int(self.cfg.phantom_exit_ticks)):
                    log.warning(
                        "[%s] missing from framework state for %s tick(s) - retiring",
                        key, missing,
                    )
                    if self._exit(key, entry, reason="missing_from_framework", closed=None):
                        report["exited"].append(key)

        self._save_state()
        return report

    # ---------------------------------------------------------------- enter
    def _enter(self, key: str, pos: dict) -> bool:
        if self._open_count() >= max(1, self.cfg.max_open_positions):
            log.warning("max_open_positions (%s) reached - skipping %s",
                        self.cfg.max_open_positions, key)
            return False
        if self._daily_orders() >= max(0, self.cfg.max_daily_orders):
            log.warning("max_daily_orders (%s) reached - skipping %s",
                        self.cfg.max_daily_orders, key)
            return False

        direction = str(pos.get("direction") or "BUY").upper()
        option_type = "CE" if direction == "BUY" else "PE"
        lots = max(1, int(pos.get("quantity") or 1))
        entry_price = _as_float(pos.get("entry_price"))

        entry = {
            "key": key,
            "entry_time": pos.get("entry_time"),
            "entry_price": pos.get("entry_price"),
            "direction": direction,
            "quantity_lots": lots,
            "option_symbol": self.cfg.option_symbol,
            "option_type": option_type,
            "strike": None,
            "OptionEntryPr": None,
            "OptionExitPr": None,
            "expiry": None,
            "security_id": "",
            "trading_symbol": "",
            "lot_size": self.cfg.default_lot_size,
            "dhan_quantity": lots * self.cfg.default_lot_size,
            "status": "OPEN",
            "entry_order_id": "",
            "entry_order_status": "",
            "entry_attempts": 0,
            "exit_order_id": "",
            "exit_order_status": "",
            "exit_reason": "",
            "exit_at": "",
            "error": "",
        }
        self.state.setdefault("positions", {})[key] = entry

        if not self._resolve_contract(entry):
            entry["status"] = "RETRY"
            return False

        target = itm_target(
            _as_float(entry.get("entry_price")),
            entry.get("option_type") or "CE",
            self.cfg.strike_offset,
        )
        distance = abs(entry["strike"] - target)
        if distance > self.cfg.strike_tolerance:
            log.warning(
                "[%s] strike %s is %.1f pts from ITM target %.1f "
                "(tolerance %.1f) - using nearest strike anyway",
                key, entry["strike"], distance, target, self.cfg.strike_tolerance,
            )
        self._place_entry_order(entry)
        if entry.get("status") == "OPEN":
            self._record_entry_premium(entry)
        return entry.get("status") == "OPEN"

    def _resolve_contract(self, entry: dict) -> bool:
        """Resolve the option contract for an entry (fills strike/security_id/
        lot_size/dhan_quantity). Returns False on failure (entry keeps its
        previous values and an error message)."""
        key = entry.get("key", "")
        try:
            expiry = self.scrip.pick_expiry(
                entry.get("option_symbol") or self.cfg.option_symbol,
                self.cfg.option_expiry,
                max_days=self.cfg.option_expiry_max_days,
            )
            contract = self.scrip.find_option(
                entry.get("option_symbol") or self.cfg.option_symbol,
                expiry, entry.get("option_type", "CE"),
                _as_float(entry.get("entry_price")),
                tolerance=self.cfg.strike_tolerance,
                strike_offset=self.cfg.strike_offset,
            )
        except Exception as exc:
            entry["error"] = f"contract resolution failed: {exc}"
            log.warning("[%s] %s", key, entry["error"])
            return False
        entry["strike"] = contract.strike
        entry["expiry"] = str(contract.expiry)
        entry["security_id"] = contract.security_id
        entry["trading_symbol"] = contract.trading_symbol
        entry["lot_size"] = contract.lot_size
        entry["dhan_quantity"] = int(entry.get("quantity_lots") or 1) * contract.lot_size
        entry["error"] = ""
        return True

    def _place_entry_order(self, entry: dict) -> None:
        key = entry.get("key", "")
        attempts = int(entry.get("entry_attempts", 0))
        if attempts >= max(1, self.cfg.entry_retry_attempts):
            entry["status"] = "FAILED"
            entry["error"] = f"entry failed after {attempts} attempts"
            log.error("[%s] giving up: %s", key, entry["error"])
            return
        entry["entry_attempts"] = attempts + 1

        if self.cfg.dry_run or self.client is None:
            log.info(
                "DRY-RUN [%s] would BUY %s lot(s) %s %s strike=%s qty=%s "
                "(security_id=%s, expiry=%s)",
                key, entry.get("quantity_lots"), entry.get("option_symbol"),
                entry.get("option_type"), entry.get("strike"),
                entry.get("dhan_quantity"), entry.get("security_id"),
                entry.get("expiry"),
            )
            entry["entry_order_id"] = f"DRY-{key}"
            entry["entry_order_status"] = "DRY_RUN"
            entry["status"] = "OPEN"
            return

        try:
            resp = self.client.place_order(
                transaction_type="BUY",
                exchange_segment=self.cfg.exchange_segment,
                product_type=self.cfg.product_type,
                order_type=self.cfg.order_type,
                validity=self.cfg.validity,
                security_id=entry["security_id"],
                quantity=int(entry["dhan_quantity"]),
                price=0.0,
                correlation_id=_correlation("B", key),
            )
            entry["entry_order_id"] = str(resp.get("orderId") or "")
            entry["entry_order_status"] = str(resp.get("orderStatus") or "")
            entry["error"] = ""
            entry["status"] = "OPEN"
            self._bump_daily_orders()
            log.info("[%s] BUY placed: orderId=%s status=%s %s %s strike=%s qty=%s",
                     key, entry["entry_order_id"], entry["entry_order_status"],
                     entry.get("option_symbol"), entry.get("option_type"),
                     entry.get("strike"), entry.get("dhan_quantity"))
        except DhanError as exc:
            entry["error"] = f"entry order failed: {exc}"
            entry["status"] = ("RETRY" if entry["entry_attempts"] < self.cfg.entry_retry_attempts
                               else "FAILED")
            log.error("[%s] %s", key, entry["error"])

    # ----------------------------------------------------------------- exit
    def _exit(self, key: str, entry: dict, reason: str,
              closed: Optional[dict]) -> bool:
        qty = int(entry.get("dhan_quantity") or 0)

        if self.cfg.dry_run or self.client is None:
            log.info("DRY-RUN [%s] would SELL %s qty=%s (reason=%s)",
                     key, entry.get("security_id"), qty, reason)
            entry["status"] = "EXITED"
            entry["exit_reason"] = reason
            entry["exit_order_id"] = f"DRY-X-{key}"
            entry["exit_at"] = self.clock().isoformat()
            self._record_framework_exit(entry, closed)
            self._record_exit_premium(entry)
            return True

        # Safety: never create a short. Only sell when the broker shows a
        # long position for this contract.
        if not self._has_position(str(entry.get("security_id", "")), qty):
            log.warning(
                "[%s] No matching Dhan position for %s - marking exited "
                "without selling", key, entry.get("security_id"),
            )
            entry["status"] = "EXITED"
            entry["exit_reason"] = f"{reason} (no_open_position)"
            entry["exit_at"] = self.clock().isoformat()
            self._record_framework_exit(entry, closed)
            self._record_exit_premium(entry)
            return True

        try:
            resp = self.client.place_order(
                transaction_type="SELL",
                exchange_segment=self.cfg.exchange_segment,
                product_type=self.cfg.product_type,
                order_type=self.cfg.order_type,
                validity=self.cfg.validity,
                security_id=entry["security_id"],
                quantity=qty,
                price=0.0,
                correlation_id=_correlation("S", key),
            )
            entry["status"] = "EXITED"
            entry["exit_reason"] = reason
            entry["exit_order_id"] = str(resp.get("orderId") or "")
            entry["exit_order_status"] = str(resp.get("orderStatus") or "")
            entry["exit_at"] = self.clock().isoformat()
            entry["error"] = ""
            self._bump_daily_orders()
            self._record_framework_exit(entry, closed)
            self._record_exit_premium(entry)
            log.info("[%s] SELL placed: orderId=%s status=%s (reason=%s)",
                     key, entry["exit_order_id"], entry["exit_order_status"], reason)
            return True
        except DhanError as exc:
            entry["exit_error"] = str(exc)
            log.error("[%s] exit order failed: %s (will retry next tick)", key, exc)
            return False

    @staticmethod
    def _record_framework_exit(entry: dict, closed: Optional[dict]) -> None:
        if not closed:
            return
        entry["framework_exit"] = {
            "exit_price": closed.get("exit_price"),
            "exit_time": closed.get("exit_time"),
            "exit_reason": closed.get("exit_reason"),
            "realized_pnl": closed.get("realized_pnl"),
        }

    # ------------------------------------------------------------ premiums
    def _record_entry_premium(self, entry: dict) -> None:
        """Auto-fill OptionEntryPr: the real order fill price in live mode,
        the option LTP snapshot in dry-run. Never raises - failures leave
        the field untouched."""
        if not self.cfg.record_premiums:
            return
        price = self._fill_price(entry.get("entry_order_id"))
        if price is None:
            price = self._option_ltp(entry)
        self._store_premium(entry, "OptionEntryPr", price, "entry")

    def _record_exit_premium(self, entry: dict) -> None:
        """Auto-fill OptionExitPr: the real order fill price in live mode,
        the option LTP snapshot in dry-run. Never raises - failures leave
        the field untouched."""
        if not self.cfg.record_premiums:
            return
        price = self._fill_price(entry.get("exit_order_id"))
        if price is None:
            price = self._option_ltp(entry)
        self._store_premium(entry, "OptionExitPr", price, "exit")

    def _fill_price(self, order_id: Optional[str]) -> Optional[float]:
        """Live mode: the traded price of a filled order, or None when the
        order is a dry-run placeholder or has no fill yet."""
        if self.cfg.dry_run or self.client is None:
            return None
        oid = str(order_id or "").strip()
        if not oid or oid.startswith("DRY-"):
            return None
        try:
            return self.client.get_order_traded_price(oid)
        except Exception as exc:  # noqa: BLE001 - never break trading for a price
            log.warning("[%s] order traded-price fetch failed: %s", oid, exc)
            return None

    def _option_ltp(self, entry: dict) -> Optional[float]:
        """Current LTP of the option contract (dry-run proxy / live fallback)."""
        if self.client is None:
            return None
        sid = str(entry.get("security_id") or "").strip()
        if not sid:
            return None
        try:
            return self.client.fetch_ltp(sid, self.cfg.exchange_segment)
        except Exception as exc:  # noqa: BLE001 - never break trading for a price
            log.warning("[%s] option LTP fetch failed: %s", entry.get("key"), exc)
            return None

    @staticmethod
    def _store_premium(entry: dict, field: str, price: Optional[float],
                       when: str) -> None:
        if price is None:
            return
        entry[field] = round(float(price), 2)
        log.info("[%s] %s premium recorded: %.2f", entry.get("key"), when, float(price))

    # ------------------------------------------------------------------ run
    def run(self) -> None:
        log.info(
            "Live order bridge | symbol=%s | expiry=%s | dry_run=%s | "
            "strike_offset=%s | source=%s", self.cfg.option_symbol,
            self.cfg.option_expiry, self.cfg.dry_run,
            self.cfg.strike_offset,
            self.cfg.execution_state_path or self.cfg.exports_dir,
        )
        if self.cfg.dry_run:
            log.info("DRY RUN: no real orders will be sent to Dhan. "
                     "Set BRIDGE_DRY_RUN=false (or use --live) to go live.")
        if self._watch_available():
            self._watch_loop()
        else:
            log.warning("watchfiles not installed - using polling loop "
                        "(pip install watchfiles to enable event-driven mode)")
            self._poll_loop()

    @staticmethod
    def _watch_available() -> bool:
        try:
            import watchfiles  # noqa: F401
            return True
        except ImportError:
            return False

    def _watch_targets(self):
        """Return (dirs_to_watch, target_file_name) for the event loop."""
        if self.cfg.execution_state_path:
            path = Path(self.cfg.execution_state_path)
            return [str(path.parent)], path.name
        return [str(self.cfg.exports_dir)], "execution_state_*.json"

    def _is_relevant(self, changed_path: str, target_name: str) -> bool:
        """True when a changed path is the execution_state file we care about.

        Atomic-write awareness: the framework writes state via temp file +
        ``os.replace``, so ``*.tmp`` files appear next to the real file and
        must be ignored (they are always incomplete).
        """
        name = Path(changed_path).name
        if name.endswith(".tmp"):
            return False
        if self.cfg.execution_state_path:
            return name == target_name
        return name.startswith("execution_state_") and name.endswith(".json")

    def _watch_loop(self, watch_fn=None) -> None:
        """Event-driven loop: react the moment the framework rewrites the
        execution_state JSON. Falls back to polling on any failure.

        Non-recursive watch: the execution_state file sits at the session
        root while per-minute run dirs live in subdirectories - watching
        recursively floods the watcher with ~600 events/min from the preset
        CSV trees (the preset-overriding disk-flood problem).
        """
        if watch_fn is None:
            from watchfiles import watch as watch_fn
        watch_dirs, target_name = self._watch_targets()
        log.info("Watching for %s in %s (event-driven, debounce=%sms)",
                 target_name, watch_dirs, self.cfg.watch_debounce_ms)
        try:
            self.tick()  # initial scan - don't wait for the next write
            for changes in watch_fn(
                *watch_dirs,
                recursive=False,
                debounce=max(0, int(self.cfg.watch_debounce_ms)),
                step=200,
                yield_on_timeout=False,
            ):
                if any(self._is_relevant(path, target_name) for _, path in changes):
                    self.tick()
        except KeyboardInterrupt:
            raise
        except Exception:
            log.exception("File watcher failed - falling back to polling")
            self._poll_loop()

    def _poll_loop(self) -> None:
        """Plain polling loop (fallback when the file watcher is unavailable)."""
        while True:
            try:
                self.tick()
            except KeyboardInterrupt:
                raise
            except Exception:
                log.exception("tick failed")
            _time.sleep(max(0.1, float(self.cfg.poll_seconds)))
