import copy
import hashlib
import json
import os
from datetime import date, datetime
from typing import Optional, Dict, List

import pandas as pd

from .session_manager import get_session_short

_TF_ORDER = {
    "1min": 1, "2min": 2, "3min": 3, "5min": 4,
    "10min": 5, "15min": 6, "30min": 7,
    "1h": 8, "4h": 9, "1d": 10,
}


class TradeExecutor:
    def __init__(self, dhan_repo, state_dir: str = "exports/execution_state",
                 config=None):
        self.repo = dhan_repo
        self.state_dir = state_dir

        # Config integrity: deep copy at boundary + hash check
        self._config = None
        self._config_hash = None
        if config is not None:
            deep_copy = bool(getattr(config, "config_deep_copy_at_boundary", True))
            self._config = copy.deepcopy(config) if deep_copy else config
            hash_check = bool(getattr(config, "config_hash_integrity_check", True))
            if hash_check:
                self._config_hash = self._compute_config_hash(self._config)

        self._allow_long = bool(getattr(self._config, "allow_long", True)) if self._config is not None else True
        self._allow_short = bool(getattr(self._config, "allow_short", True)) if self._config is not None else True

        # Ride-the-trend mode: no fixed target orders; ride with trailing +
        # breakeven until the trail stops the position out (parity with the
        # backtest ride_trend_mode).
        self._ride_mode = bool(getattr(self._config, "ride_trend_mode", False)) or (
            os.getenv("RIDE_TREND_MODE", "").strip().lower() in ("1", "true", "yes", "on")
        )

        os.makedirs(state_dir, exist_ok=True)
        self._mode = (os.getenv("EXECUTION_MODE", "paper") or "paper").strip().lower()
        self._replay_enabled = bool(getattr(self._config, "replay_enabled", False))
        if self._replay_enabled:
            if self._mode == "live":
                print("  [EXECUTOR] Replay mode is paper-only; ignoring EXECUTION_MODE=live")
            self._mode = "paper"
        state_date = date.today().isoformat()
        if self._replay_enabled:
            replay_date = str(getattr(self._config, "replay_date", "") or "").strip()
            if replay_date:
                state_date = replay_date
        self._state_path = os.path.join(state_dir, f"execution_state_{state_date}.json")
        self._state = self._load_state()

        # Safety limits
        self._max_positions = int(os.getenv("EXEC_MAX_POSITIONS", "3"))
        self._max_daily_loss = float(os.getenv("EXEC_MAX_DAILY_LOSS", "-5000"))
        self._max_trades_per_day = int(os.getenv("EXEC_MAX_TRADES_PER_DAY", "10"))
        self._capital = float(os.getenv("EXEC_CAPITAL", "100000"))

        # Daily loss limit — unrealized P&L inclusion
        self._daily_loss_include_unrealized = os.getenv("EXEC_DAILY_LOSS_INCLUDE_UNREALIZED", "true").strip().lower() == "true"
        self._daily_loss_soft_limit_pct = float(os.getenv("EXEC_DAILY_LOSS_SOFT_LIMIT_PCT", "80"))
        self._daily_loss_emergency_close = os.getenv("EXEC_DAILY_LOSS_EMERGENCY_CLOSE", "market_order").strip().lower()
        self._daily_loss_per_symbol = os.getenv("EXEC_DAILY_LOSS_PER_SYMBOL_LIMIT", "false").strip().lower() == "true"

        # Intra-bar P&L path divergence alert
        self._pnl_path_divergence_alert_pct = float(os.getenv("EXEC_PNL_PATH_DIVERGENCE_ALERT_PCT", "50"))

        # Soft-limit state
        self._soft_limit_triggered = bool(self._state.get("soft_limit_triggered", False))
        self._daily_loss_hard_breached = bool(self._state.get("daily_loss_hard_breached", False))
        self._breached_symbols = set(self._state.get("breached_symbols", []))

        # Trailing stop
        self._trailing_enabled = os.getenv("EXEC_TRAILING_STOP_ENABLED", "true").strip().lower() == "true"
        self._trail_after_pct = float(os.getenv("EXEC_TRAIL_AFTER_PROFIT_PCT", "0.5"))
        self._trail_dist_pct = float(os.getenv("EXEC_TRAIL_DISTANCE_PCT", "0.3"))

        # Breakeven
        self._be_enabled = os.getenv("EXEC_BREAKEVEN_ENABLED", "true").strip().lower() == "true"
        self._be_trigger_pct = float(os.getenv("EXEC_BREAKEVEN_TRIGGER_PCT", "0.5"))
        self._be_buffer_pct = float(os.getenv("EXEC_BREAKEVEN_BUFFER_PCT", "0.1"))

        if self._ride_mode:
            # Ride mode REQUIRES a working trail + breakeven, regardless of
            # the general executor env flags. Fractions of price:
            # 0.002 = 0.2% (~50 pts on NIFTY 25000), 0.0015 = 0.15%.
            self._trailing_enabled = True
            self._be_enabled = True
            self._trail_after_pct = float(os.getenv("EXEC_RIDE_TRAIL_AFTER_PCT", "0.002"))
            self._trail_dist_pct = float(os.getenv("EXEC_RIDE_TRAIL_DIST_PCT", "0.0015"))
            self._be_trigger_pct = float(os.getenv("EXEC_RIDE_BREAKEVEN_PCT", "0.002"))
            self._be_buffer_pct = float(os.getenv("EXEC_RIDE_BREAKEVEN_BUFFER_PCT", "0.0005"))

        # MTF confirmation
        self._mtf_enabled = os.getenv("EXEC_MTF_CONFIRM_ENABLED", "false").strip().lower() == "true"
        self._mtf_min_slope = float(os.getenv("EXEC_MTF_CONFIRM_MIN_SLOPE", "0"))

        # Floating-point price tolerance
        self._price_tol = float(os.getenv("EXEC_PRICE_TOLERANCE", "0.05"))
        self._log_near_miss = os.getenv("EXEC_LOG_NEAR_MISS", "true").strip().lower() == "true"
        self._use_decimal = os.getenv("EXEC_USE_DECIMAL", "true").strip().lower() == "true"

        # Same-bar SL+TP exit resolution
        self._exit_resolution = os.getenv("EXEC_EXIT_RESOLUTION", "conservative").strip().lower()
        self._log_same_bar = os.getenv("EXEC_LOG_SAME_BAR_SL_TP", "true").strip().lower() == "true"

        # Partial exits — from config if provided, else env vars
        self._partial_exits = self._load_partial_exits_config()

        # P&L cost accounting
        self._slippage_pct = float(os.getenv("EXEC_SLIPPAGE_PCT", "0.0005"))
        self._slippage_points = float(os.getenv("EXEC_SLIPPAGE_POINTS", "0.0"))
        self._tcost_pct = float(os.getenv("EXEC_TRANSACTION_COST_PCT", "0.0"))
        self._tcost_fixed = float(os.getenv("EXEC_TRANSACTION_COST_FIXED", "20.0"))
        self._pnl_fixed_cost_per_trade = os.getenv("EXEC_PNL_FIXED_COST_PER_TRADE", "true").strip().lower() == "true"

        # Paper P&L
        self._realized_pnl = float(self._state.get("realized_pnl", 0.0))
        self._win_count = int(self._state.get("win_count", 0))
        self._loss_count = int(self._state.get("loss_count", 0))

        # Forming bar tracking (live mode)
        self._last_closed_bar_ts = self._state.get("last_closed_bar_ts", "")
        self._last_forming_bar_range = self._state.get("last_forming_bar_range", 0.0)
        self._forming_bar_alert_mult = float(os.getenv("LIVE_FORMING_BAR_ALERT_RANGE_MULT", "3.0"))

        # Next-bar confirmation entry config (from config object with env-var overrides)
        self._confirm_next_bar = self._read_confirmation_setting("confirm_next_bar", False, bool)
        self._confirmation_entry_mode = self._read_confirmation_setting("confirmation_entry_mode", "next_bar_open", str)
        self._confirmation_trigger_pct = self._read_confirmation_setting("confirmation_trigger_pct", 0.05, float)
        self._confirmation_timeout = self._read_confirmation_setting("confirmation_timeout", "one_bar", str)
        self._confirmation_parity = self._read_confirmation_setting("confirmation_live_backtest_parity", True, bool)

        self._cooldown_enabled = self._read_confirmation_setting("cooldown_enabled", False, bool)
        self._cooldown_bars = self._read_confirmation_setting("cooldown_bars", 0, int)
        self._cooldown_bars_by_tf = self._read_cooldown_by_tf()

        # Same-direction loss lock (0 = disabled). After N consecutive losing
        # trades in one direction, block new entries in that direction for
        # `direction_lock_minutes` minutes.
        self._max_same_direction_losses = int(
            os.getenv(
                "EXEC_MAX_SAME_DIRECTION_LOSSES",
                str(getattr(self._config, "max_same_direction_losses", 0) or 0),
            )
        )
        self._direction_lock_minutes = int(
            os.getenv(
                "EXEC_DIRECTION_LOCK_MINUTES",
                str(getattr(self._config, "direction_lock_minutes", 60) or 60),
            )
        )
        self._direction_loss_streak = {
            str(k): int(v)
            for k, v in (self._state.get("direction_loss_streak", {}) or {}).items()
        }
        self._direction_locked_until = {
            str(k): str(v)
            for k, v in (self._state.get("direction_locked_until", {}) or {}).items()
        }

        # Gap-aware multi-TP config
        self._multi_tp_gap_resolution = self._read_setting("multi_tp_gap_resolution", "fill_at_first_available", str)
        self._max_partial_exits_per_bar = self._read_setting("max_partial_exits_per_bar", 1, int)
        self._tp_gap_alert_enabled = self._read_setting("tp_gap_alert_enabled", True, bool)
        self._tp_gap_threshold_pct = self._read_setting("tp_gap_threshold_pct", 0.003, float)
        self._prev_bar = None  # for gap detection

    def _load_partial_exits_config(self) -> dict:
        cfg = self._config
        partial = None
        if cfg is not None:
            partial_cfg = getattr(cfg, "partial_exits", {})
            if isinstance(partial_cfg, dict) and partial_cfg.get("enabled", False):
                partial = partial_cfg

        if partial is None:
            env_enabled = os.getenv("EXEC_PARTIAL_EXITS_ENABLED", "false").strip().lower() == "true"
            if not env_enabled:
                return {"enabled": False, "levels": []}
            try:
                levels_json = os.getenv("EXEC_PARTIAL_EXIT_LEVELS", '[{"fraction": 0.5, "multiplier": 1.0}, {"fraction": 0.5, "multiplier": 2.0}]')
                levels = json.loads(levels_json)
            except Exception:
                levels = [{"fraction": 0.5, "multiplier": 1.0}, {"fraction": 0.5, "multiplier": 2.0}]
            partial = {"enabled": True, "levels": levels}

        return partial

    @staticmethod
    def _compute_config_hash(config):
        try:
            raw = json.dumps(config.__dict__ if hasattr(config, "__dict__") else str(config),
                             sort_keys=True, default=str)
            return hashlib.sha256(raw.encode()).hexdigest()
        except Exception:
            return None

    def _read_confirmation_setting(self, name, default, cast):
        env_key = f"EXEC_{name.upper()}"
        env_val = os.getenv(env_key)
        if env_val is not None:
            if cast == bool:
                return env_val.strip().lower() in ("true", "1", "yes")
            return cast(env_val.strip())
        if self._config is not None:
            val = getattr(self._config, name, None)
            if val is not None:
                return cast(val) if cast != bool else bool(val)
        return default

    def _read_cooldown_by_tf(self) -> dict:
        if self._config is not None:
            val = getattr(self._config, "cooldown_bars_by_tf", None)
            if isinstance(val, dict):
                return val
        return {}

    def _get_cooldown_bars(self) -> int:
        bars = self._cooldown_bars
        if self._cooldown_bars_by_tf and self._config is not None:
            tf_str = getattr(self._config, "timeframe", "")
            if hasattr(tf_str, "value"):
                tf_str = tf_str.value
            if tf_str in self._cooldown_bars_by_tf:
                bars = int(self._cooldown_bars_by_tf[tf_str])
        return bars

    def _read_setting(self, name, default, cast):
        """Read a setting from config object, with type casting."""
        if self._config is not None:
            val = getattr(self._config, name, None)
            if val is not None:
                return cast(val) if cast != bool else bool(val)
        return default

    def _is_gap_bar(self, bar_open, prev_close):
        """True if bar_open is >= threshold_pct away from prev_bar.close."""
        if prev_close is None or prev_close <= 0 or bar_open is None:
            return False
        gap_ratio = abs(float(bar_open) - float(prev_close)) / float(prev_close)
        return gap_ratio >= self._tp_gap_threshold_pct

    def _verify_config_integrity(self):
        if self._config is None or self._config_hash is None:
            return
        current_hash = self._compute_config_hash(self._config)
        if current_hash != self._config_hash:
            raise RuntimeError(
                f"CONFIG MUTATED during run -- integrity check failed. "
                f"Original hash: {self._config_hash[:16]}..., "
                f"Current hash: {current_hash[:16]}..."
            )

    # ------------------------------------------------------------------
    # Mode checks
    # ------------------------------------------------------------------
    def is_live(self) -> bool:
        return self._mode == "live"

    def is_paper(self) -> bool:
        return self._mode == "paper"

    def _now_iso(self) -> str:
        if self._replay_enabled:
            now = getattr(self._config, "replay_now", None)
            if now is not None:
                return pd.Timestamp(now).isoformat()
        return datetime.now().isoformat()

    # ------------------------------------------------------------------
    # State persistence
    # ------------------------------------------------------------------
    def _load_state(self) -> dict:
        if os.path.isfile(self._state_path):
            try:
                with open(self._state_path) as f:
                    return json.load(f)
            except Exception:
                pass
        return {
            "executed_signals": [],
            "pending_orders": [],          # paper pending fill orders
            "pending_live_orders": [],     # live entry orders awaiting fill
            "pending_signals": [],         # signals awaiting next-bar confirmation
            "open_positions": [],
            "closed_positions": [],
            "realized_pnl": 0.0,
            "win_count": 0,
            "loss_count": 0,
            "order_count": 0,
            "bars_since_last_trade": 999,  # cooldown: bars since last entry
            "direction_loss_streak": {},
            "direction_locked_until": {},
            "signal_info": {},
        }

    def _save_state(self):
        self._state["realized_pnl"] = self._realized_pnl
        self._state["win_count"] = self._win_count
        self._state["loss_count"] = self._loss_count
        self._state["direction_loss_streak"] = dict(self._direction_loss_streak)
        self._state["direction_locked_until"] = dict(self._direction_locked_until)
        self._state["last_closed_bar_ts"] = self._last_closed_bar_ts
        self._state["last_forming_bar_range"] = self._last_forming_bar_range
        self._state["soft_limit_triggered"] = self._soft_limit_triggered
        self._state["daily_loss_hard_breached"] = self._daily_loss_hard_breached
        self._state["breached_symbols"] = list(self._breached_symbols)
        if self._prev_bar:
            self._state["prev_bar"] = self._prev_bar
        with open(self._state_path, "w") as f:
            json.dump(self._state, f, indent=2, default=str)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _signal_key(self, row) -> str:
        return f"{row.get('datetime', '')}|{row.get('signal', 0)}|{row.get('entry_price', '')}"

    def _direction_allowed(self, direction: str) -> bool:
        if direction == "BUY":
            return self._allow_long
        if direction == "SELL":
            return self._allow_short
        return True

    @staticmethod
    def _normalise_timestamp(value):
        """Return a tz-naive pandas Timestamp, or None when unparseable."""
        if value is None or value == "":
            return None
        try:
            ts = pd.Timestamp(value)
        except Exception:
            return None
        if ts is pd.NaT:
            return None
        try:
            if ts.tzinfo is not None:
                ts = ts.tz_localize(None)
        except Exception:
            pass
        return ts

    def _direction_locked(self, direction: str, at_time=None) -> bool:
        """True when a same-direction loss lock is active at ``at_time``."""
        if self._max_same_direction_losses <= 0:
            return False
        until = self._normalise_timestamp(self._direction_locked_until.get(str(direction)))
        if until is None:
            return False
        now = self._normalise_timestamp(at_time)
        if now is None:
            now = pd.Timestamp.now()
        return now < until

    def _register_direction_result(self, direction: str, pnl: float, exit_time) -> None:
        """Track consecutive losses and start a lock when the threshold is hit."""
        if self._max_same_direction_losses <= 0:
            return
        direction = str(direction)
        if pnl >= 0:
            self._direction_loss_streak[direction] = 0
            return

        streak = int(self._direction_loss_streak.get(direction, 0)) + 1
        self._direction_loss_streak[direction] = streak
        if streak < self._max_same_direction_losses:
            return

        exit_ts = self._normalise_timestamp(exit_time)
        if exit_ts is None:
            return
        until = exit_ts + pd.Timedelta(minutes=self._direction_lock_minutes)
        self._direction_locked_until[direction] = until.isoformat(sep=" ")
        print(
            f"  [RISK] {direction} direction locked until {until} "
            f"after {streak} consecutive loss(es)"
        )

    def compute_quantity(self, entry_price: float, size_multiplier: float) -> int:
        if entry_price <= 0:
            return 1
        effective_mult = size_multiplier
        if self._soft_limit_triggered:
            effective_mult = size_multiplier * 0.25
        risk_per_trade = self._capital * 0.02 * effective_mult
        raw_qty = risk_per_trade / entry_price
        return max(1, int(round(raw_qty)))

    def _build_partial_targets(self, entry_price, sl, tgt, direction, qty):
        if not self._partial_exits.get("enabled", False):
            return []
        if sl is None or tgt is None or entry_price <= 0:
            return []

        levels = self._partial_exits.get("levels", [])
        if not levels:
            return []

        if direction == "BUY" and tgt > entry_price:
            total_range = tgt - entry_price
        elif direction == "SELL" and tgt < entry_price:
            total_range = entry_price - tgt
        else:
            return []

        targets = []
        allocated = 0
        for i, lvl in enumerate(levels):
            fraction = float(lvl.get("fraction", 0))
            mult = float(lvl.get("multiplier", 1.0))
            if fraction <= 0:
                continue
            if direction == "BUY":
                price = entry_price + total_range * mult
            else:
                price = entry_price - total_range * mult

            if i == len(levels) - 1:
                tgt_qty = max(1, qty - allocated)
            else:
                tgt_qty = max(1, round(qty * fraction))
            allocated += tgt_qty

            targets.append({
                "level": i + 1,
                "price": round(price, 2) if self._use_decimal else price,
                "fraction": fraction,
                "hit": False,
                "multiplier": mult,
                "quantity": tgt_qty,
            })
        return targets

    def _compute_lot_pnl(self, entry_price, exit_price, qty, direction, slip_cost=0.0, fixed_cost=0.0):
        if direction == "SELL":
            gross = (entry_price - exit_price) * qty
        else:
            gross = (exit_price - entry_price) * qty
        return round(gross - slip_cost - fixed_cost, 2)

    def _compute_exit_slippage(self, exit_price, qty):
        if qty <= 0:
            return 0.0
        slip = abs(exit_price * self._slippage_pct * qty) + self._slippage_points * qty
        return round(slip, 2)

    def _compute_exit_fixed_cost(self):
        return 0.0 if self._pnl_fixed_cost_per_trade else self._tcost_fixed

    def _compute_entry_costs(self, entry_price, qty):
        slip = abs(entry_price * self._slippage_pct * qty) + self._slippage_points * qty
        fixed = self._tcost_fixed if self._pnl_fixed_cost_per_trade else 0.0
        return round(slip, 2), round(fixed, 2)

    def _next_id(self) -> str:
        prefix = "live" if self._mode == "live" else "paper"
        seq = self._state.get("order_count", 0) + 1
        sid = get_session_short() or "0000"
        return f"{prefix}_{sid}_{seq:04d}"

    def _open_position_count(self) -> int:
        return (
            len(self._state.get("open_positions", []))
            + len(self._state.get("pending_orders", []))
            + len(self._state.get("pending_live_orders", []))
        )

    def _cancel_all_pending(self):
        pending_paper = self._state.get("pending_orders", [])
        if pending_paper:
            print(f"  [BREACH] Cancelling {len(pending_paper)} pending paper orders")
            self._state["pending_orders"] = []

        pending_live = self._state.get("pending_live_orders", [])
        if pending_live:
            for order in pending_live:
                entry_order_id = order.get("entry_order_id")
                if entry_order_id:
                    try:
                        self.repo.cancel_order(entry_order_id)
                        print(f"  [BREACH] Cancelled entry order {entry_order_id}")
                    except Exception as e:
                        print(f"  [BREACH] Could not cancel entry order {entry_order_id}: {e}")
            self._state["pending_live_orders"] = []

    def _compute_total_unrealized_pnl(self) -> float:
        open_positions = self._state.get("open_positions", [])
        total = 0.0
        for p in open_positions:
            total += float(p.get("unrealized_pnl", 0.0))
        return total

    def _check_daily_loss_limit(self, bar: Optional[dict] = None) -> tuple:
        """Check daily loss limit incorporating unrealized PnL and soft/hard limits.

        Returns: (can_trade: bool, reason: str, actions_for_emergency_close: list)
        - Soft limit (80%): logs warning, sets self._soft_limit_triggered, reduces size to 25%
        - Hard limit (100% total exposure): close ALL open positions, suppress new entries
        - Per-symbol breach: close ONLY that symbol's positions, track breached symbol
        """
        actions = []
        total_unrealized = self._compute_total_unrealized_pnl()

        if self._daily_loss_include_unrealized:
            total_exposure = self._realized_pnl + total_unrealized
        else:
            total_exposure = self._realized_pnl

        open_positions = self._state.get("open_positions", [])

        # Per-symbol loss check: each symbol individually against max_daily_loss.
        # A per-symbol breach closes only that symbol's positions — other symbols
        # keep trading. Total portfolio breach closes everything.
        if self._daily_loss_per_symbol:
            symbol_unrealized = {}
            symbol_positions = {}
            for p in open_positions:
                sym = str(p.get("label", p.get("pattern", "unknown")))
                symbol_unrealized[sym] = symbol_unrealized.get(sym, 0.0) + float(p.get("unrealized_pnl", 0.0))
                symbol_positions.setdefault(sym, []).append(p)

            symbol_realized = {}
            for cp in self._state.get("closed_positions", []):
                sym = str(cp.get("label", cp.get("pattern", "unknown")))
                symbol_realized[sym] = symbol_realized.get(sym, 0.0) + float(cp.get("realized_pnl", 0.0))

            all_symbols = set(symbol_unrealized.keys()) | set(symbol_realized.keys())
            for sym in all_symbols:
                if sym in self._breached_symbols:
                    continue
                sym_total = symbol_realized.get(sym, 0.0) + symbol_unrealized.get(sym, 0.0)
                if sym_total <= self._max_daily_loss:
                    self._breached_symbols.add(sym)
                    sym_positions = symbol_positions.get(sym, [])
                    print(f"  !!! PER-SYMBOL DAILY LOSS BREACHED: {sym} !!! "
                          f"Closed: {symbol_realized.get(sym, 0.0):.2f}, "
                          f"Unrealized: {symbol_unrealized.get(sym, 0.0):.2f}, "
                          f"Total: {sym_total:.2f}, "
                          f"Limit: {self._max_daily_loss:.2f}")
                    for pos in sym_positions:
                        close_action = self._emergency_close_position(pos, bar, f"DAILY LOSS BREACH ({sym})")
                        if close_action:
                            actions.append(close_action)

        # Total hard breach — entire portfolio exceeds limit
        hard_breach = total_exposure <= self._max_daily_loss
        if hard_breach and not self._daily_loss_hard_breached:
            self._daily_loss_hard_breached = True
            print(f"  !!! DAILY LOSS LIMIT BREACHED !!! "
                  f"Closed: {self._realized_pnl:.2f}, "
                  f"Unrealized: {total_unrealized:.2f}, "
                  f"Total: {total_exposure:.2f}, "
                  f"Limit: {self._max_daily_loss:.2f}")

            # Cancel ALL pending orders — they must not fill after breach
            self._cancel_all_pending()

            # Close ALL remaining open positions still present after any
            # per-symbol emergency closes above (which remove themselves).
            for pos in list(self._state.get("open_positions", [])):
                close_action = self._emergency_close_position(pos, bar, "DAILY LOSS BREACH")
                if close_action:
                    actions.append(close_action)

            return False, "daily_loss_limit_hard_breach", actions

        # Soft limit check — only if not already in hard breach
        if not self._soft_limit_triggered and not self._daily_loss_hard_breached:
            if self._daily_loss_soft_limit_pct > 0:
                soft_threshold = self._max_daily_loss * (self._daily_loss_soft_limit_pct / 100.0)
                if total_exposure <= soft_threshold:
                    self._soft_limit_triggered = True
                    print(f"  [WARNING] SOFT DAILY LOSS LIMIT ({self._daily_loss_soft_limit_pct:.0f}%) REACHED. "
                          f"Closed: {self._realized_pnl:.2f}, "
                          f"Unrealized: {total_unrealized:.2f}, "
                          f"Total: {total_exposure:.2f}, "
                          f"Threshold: {soft_threshold:.2f}. "
                          f"Position size reduced to 25%.")
                    return True, "soft_limit_warning", actions

        return True, "", actions

    def _emergency_close_position(self, pos: dict, bar: Optional[dict], reason: str) -> Optional[Dict]:
        if bar is None:
            return None
        if self._daily_loss_emergency_close == "market_order" and self.is_live():
            exit_price = float(bar.get("close", pos["entry_price"]))
            try:
                exit_dir = "SELL" if pos["direction"] == "BUY" else "BUY"
                self.repo.place_order(
                    transaction_type=exit_dir,
                    quantity=pos["quantity"],
                    order_type="MARKET",
                )
                print(f"  [EMERGENCY] MARKET order placed: {exit_dir} {pos['quantity']}")
            except Exception as e:
                print(f"  [EMERGENCY] Market order failed: {e} -- closing at bar close")
                exit_price = float(bar.get("close", pos["entry_price"]))
        else:
            exit_price = float(bar.get("close", pos["entry_price"]))
        result = self._close_position_full(pos, exit_price, bar, reason)
        pos["unrealized_pnl"] = 0.0
        self._state["open_positions"] = [p for p in self._state.get("open_positions", []) if p is not pos]
        return result

    def _check_live_eod(self, bar: Optional[dict]) -> List[Dict]:
        """Close all open positions via market order near exchange close (live).

        Uses eod_live_early_seconds to place market exits shortly before the
        15:30 IST close instead of waiting for the last bar to complete (the
        exchange is shut by then).
        """
        if not self.is_live():
            return []
        early_seconds = int(self._read_setting("eod_live_early_seconds", 5, int))
        if early_seconds <= 0:
            return []
        try:
            from .ist_timezone import time_until_close
            remaining = time_until_close()
        except Exception:
            return []
        if remaining > early_seconds:
            return []

        actions = []
        for pos in list(self._state.get("open_positions", [])):
            if pos.get("_eod_closed"):
                continue
            pos["_eod_closed"] = True
            exit_price = float(bar.get("close", pos["entry_price"])) if bar else pos["entry_price"]
            try:
                exit_dir = "SELL" if pos["direction"] == "BUY" else "BUY"
                self.repo.place_order(
                    transaction_type=exit_dir,
                    quantity=pos["quantity"],
                    order_type="MARKET",
                )
                print(f"  [EOD] Market order placed: {exit_dir} {pos['quantity']} (live close)")
            except Exception as e:
                print(f"  [EOD] Market order failed: {e} -- closing at bar close")
            result = self._close_position_full(pos, exit_price, bar, "EOD (market close)")
            actions.append(result)
            self._state["open_positions"] = [p for p in self._state.get("open_positions", []) if p is not pos]
        return actions

    def _can_trade(self, winner: dict) -> tuple:
        # Edge gate: a noise winner (weak PF or low smoothed score) never
        # trades. LIVE_MIN_PROFIT_FACTOR / LIVE_MIN_SMOOTHED_SCORE tune the
        # thresholds; 0 disables each check.
        min_pf = float(os.getenv("LIVE_MIN_PROFIT_FACTOR", "1.05") or 1.05)
        min_score = float(os.getenv("LIVE_MIN_SMOOTHED_SCORE", "50.0") or 50.0)
        pf_edge = float(winner.get("profit_factor", 0) or 0)
        if pf_edge < min_pf:
            return False, f"edge_filter(profit_factor {pf_edge:.2f} < {min_pf:.2f})"
        score_edge = float(winner.get("smoothed_score", 0) or 0)
        if score_edge < min_score:
            return False, f"edge_filter(smoothed_score {score_edge:.2f} < {min_score:.2f})"

        status = str(winner.get("status", "OBSERVE"))
        size_mult = float(winner.get("size_multiplier", 0))

        # Robust override: force ACTIVE if system is profitable with controlled risk.
        # Uses total_closed_pnl (realized PnL from stability engine) rather than
        # total_pnl which may include unrealized PnL from open positions.
        PF_WARNING_LOW = 0.85
        STABILITY_MIN_TRADES_OBSERVE = 1
        total_closed_pnl = float(winner.get("total_closed_pnl", 0))
        total_pnl = float(winner.get("total_pnl", 0))
        max_dd = float(winner.get("max_dd", 0))
        current_dd = float(winner.get("current_dd", 0))
        pf20 = float(winner.get("pf_20", 0))
        loss_streak = int(winner.get("loss_streak", 0))
        closed_trades = int(winner.get("closed_trades", 0))
        exp20 = float(winner.get("expectancy_20", 0))

        # Prefer total_closed_pnl when available (stability-engine enriched), fall back to total_pnl
        pnl_for_robust = total_closed_pnl if total_closed_pnl != 0 else total_pnl

        all_robust_ok = all([
            pnl_for_robust > 0,
            current_dd <= max_dd * 0.6 if max_dd > 0 else True,
            max_dd < pnl_for_robust * 0.8,
            loss_streak < 3,
            pf20 > PF_WARNING_LOW,
            closed_trades >= STABILITY_MIN_TRADES_OBSERVE,
            exp20 > 0,
        ])
        if all_robust_ok and status in ("OBSERVE", "OFF"):
            status = "ACTIVE"
            size_mult = 0.50

        if status in ("OBSERVE", "OFF") or size_mult <= 0:
            return False, f"status={status}, mult={size_mult}"
        if self._daily_loss_hard_breached:
            return False, "daily_loss_limit_hard_breach"
        if self._breached_symbols:
            winner_label = str(winner.get("label", ""))
            if winner_label and winner_label in self._breached_symbols:
                return False, f"daily_loss_per_symbol_breach({winner_label})"
        if self._state.get("order_count", 0) >= self._max_trades_per_day:
            return False, f"max_trades({self._max_trades_per_day})_reached"
        if self._open_position_count() >= self._max_positions:
            return False, f"max_positions({self._max_positions})_reached"
        return True, ""

    def _extract_bar(self, signals_df: pd.DataFrame) -> Optional[dict]:
        if signals_df is None or signals_df.empty:
            return None
        last = signals_df.iloc[-1]
        return {
            "datetime": str(last.get("datetime", "")),
            "open": float(last.get("open", 0)),
            "high": float(last.get("high", 0)),
            "low": float(last.get("low", 0)),
            "close": float(last.get("close", 0)),
        }

    def _check_forming_bar_volatility(self, current_bar, signals_df):
        """Alert when the forming bar's range expands dramatically between polls.

        If the same forming bar's range (high-low) has expanded by more than
        the configured alert multiplier compared to the previous poll, log a
        warning. This bar's signal could change significantly when it closes.
        """
        bar_dt = str(current_bar.get("datetime", ""))
        high = float(current_bar.get("high", 0))
        low = float(current_bar.get("low", 0))
        bar_range = high - low

        # Update last_closed_bar_ts from completed bar timestamps in signals_df
        if signals_df is not None and not signals_df.empty and "is_forming" in signals_df.columns:
            completed = signals_df[~signals_df["is_forming"].astype(bool)]
            if not completed.empty:
                last_complete_ts = str(completed["datetime"].iloc[-1])
                if last_complete_ts and last_complete_ts != self._last_closed_bar_ts:
                    newly_closed_count = 0
                    if self._last_closed_bar_ts:
                        newly_closed = completed[
                            pd.to_datetime(completed["datetime"]) > pd.to_datetime(self._last_closed_bar_ts)
                        ]
                        newly_closed_count = len(newly_closed)
                    self._last_closed_bar_ts = last_complete_ts
                    if newly_closed_count > 0:
                        print(f"  [LIVE] {newly_closed_count} newly closed bar(s) - last complete: {last_complete_ts}")

        if not bar_dt:
            return

        # Track forming bar range changes: same bar, different poll
        prev_range = self._last_forming_bar_range
        if self._forming_bar_alert_mult > 0 and prev_range > 0 and bar_range > prev_range * self._forming_bar_alert_mult:
            print(f"  [LIVE-FORMING-ALERT] Bar {bar_dt}: range expanded from "
                  f"{prev_range:.2f} to {bar_range:.2f} ({bar_range / prev_range:.1f}x) "
                  f"- signal landscape may change when bar closes")

        self._last_forming_bar_range = bar_range

    # ------------------------------------------------------------------
    # Phase 2.5: Process pending signal confirmations (next-bar)
    # ------------------------------------------------------------------
    def _process_pending_signals(self, winner: dict, current_bar: dict,
                                 signals_df: pd.DataFrame = None) -> List[Dict]:
        actions = []
        pending = self._state.get("pending_signals", [])
        if not pending:
            return actions

        # Extract MTF info from current bar in signals_df for parity re-check
        current_htf = {}
        if signals_df is not None and not signals_df.empty:
            last = signals_df.iloc[-1]
            for col in ("htf_trend", "htf_strength", "htf2_trend", "htf2_strength"):
                try:
                    current_htf[col] = float(last.get(col, 0))
                except (ValueError, TypeError):
                    current_htf[col] = 0

        MIN_MTF_STRENGTH = 0.55
        still_pending = []
        for psig in pending:
            # Cooldown check on confirmation bar
            if self._cooldown_enabled:
                cooldown_bars = self._get_cooldown_bars()
                bars_since_last = int(self._state.get("bars_since_last_trade", 999))
                if cooldown_bars > 0 and bars_since_last < cooldown_bars:
                    sig_time = psig.get("signal_time", "unknown")
                    print(f"  [CONFIRMATION] Signal at {sig_time} expired: "
                          f"cooldown active ({bars_since_last}/{cooldown_bars} bars since last trade)")
                    continue

            # Re-check MTF alignment at confirmation time (parity with backtest)
            if self._confirmation_parity and current_htf:
                sig_dir = psig.get("sig", 0)
                skip_pending = False
                for col in ("htf_trend", "htf2_trend"):
                    htf_dir = int(current_htf.get(col, 0))
                    if htf_dir != 0 and sig_dir != htf_dir:
                        strength_col = col.replace("trend", "strength")
                        strength = float(current_htf.get(strength_col, 0.0))
                        if strength >= MIN_MTF_STRENGTH:
                            skip_pending = True
                            break
                if skip_pending:
                    sig_time = psig.get("signal_time", "unknown")
                    print(f"  [CONFIRMATION] Signal at {sig_time} rejected: MTF trend opposed")
                    continue

            mode = psig.get("confirmation_entry_mode", self._confirmation_entry_mode)
            trigger_pct = psig.get("confirmation_trigger_pct", self._confirmation_trigger_pct) / 100.0
            sig = psig.get("sig", 0)
            if not self._direction_allowed("BUY" if sig == 1 else "SELL"):
                sig_time = psig.get("signal_time", "unknown")
                print(f"  [CONFIRMATION] Signal at {sig_time} dropped: direction disabled")
                continue
            signal_bar_high = float(psig.get("signal_bar_high", 0))
            signal_bar_low = float(psig.get("signal_bar_low", 0))
            pending_bars = int(psig.get("pending_bars", 0)) + 1
            psig["pending_bars"] = pending_bars

            # Timeout check
            max_bars = 1
            timeout = psig.get("confirmation_timeout", self._confirmation_timeout)
            if timeout == "two_bars":
                max_bars = 2
            elif timeout == "no_timeout":
                max_bars = 999999
            if pending_bars > max_bars:
                sig_time = psig.get("signal_time", "unknown")
                print(f"  [CONFIRMATION] Signal at {sig_time} expired: "
                      f"next bar(s) did not breach trigger level (timeout={timeout})")
                continue

            # Process confirmation bar (current_bar is the completed bar for this cycle)
            bar_high = float(current_bar.get("high", 0))
            bar_low = float(current_bar.get("low", 0))
            bar_open = float(current_bar.get("open", 0))
            bar_close = float(current_bar.get("close", 0))

            confirmed = False
            entry_price = None

            if mode == "next_bar_open":
                entry_price = bar_open
                confirmed = True

            elif mode == "next_bar_close":
                entry_price = bar_close
                confirmed = True

            elif mode == "trigger_breach":
                tol = self._price_tol
                if sig == 1:
                    trigger = round(signal_bar_high * (1.0 + trigger_pct), 2)
                    if bar_open >= trigger - tol:
                        entry_price = trigger
                        confirmed = True
                    elif bar_high >= trigger - tol:
                        entry_price = trigger
                        confirmed = True
                else:
                    trigger = round(signal_bar_low * (1.0 - trigger_pct), 2)
                    if bar_open <= trigger + tol:
                        entry_price = trigger
                        confirmed = True
                    elif bar_low <= trigger + tol:
                        entry_price = trigger
                        confirmed = True

            else:
                # Legacy: cross above/below trigger
                tol = self._price_tol
                trigger = float(psig.get("trigger", 0))
                if sig == 1 and bar_high >= trigger - tol:
                    entry_price = trigger
                    confirmed = True
                elif sig == -1 and bar_low <= trigger + tol:
                    entry_price = trigger
                    confirmed = True

            if not confirmed:
                still_pending.append(psig)
                continue

            entry_price = entry_price or bar_close
            sl = psig.get("sl")
            tgt = psig.get("tgt")
            sig_time = str(psig.get("signal_time", ""))
            pattern = str(psig.get("pattern", ""))
            direction = "BUY" if sig == 1 else "SELL"

            if self._direction_locked(direction, bar.get("datetime")):
                until = self._direction_locked_until.get(direction, "")
                print(f"  [CONFIRMATION] Signal at {sig_time} dropped: "
                      f"{direction} direction locked until {until}")
                continue

            can_trade, reason = self._can_trade(winner)
            if not can_trade:
                print(f"  [CONFIRMATION] Signal confirmed but trading blocked: {reason}")
                continue

            size_mult = float(winner.get("size_multiplier", 0))
            qty = self.compute_quantity(entry_price, size_mult)
            action = self._place_order(direction, qty, entry_price, sl, tgt, sig_time, pattern)
            actions.append(action)

            executed_sigs = self._state.get("executed_signals", [])
            executed_sigs.append({
                "key": psig.get("key", ""),
                "smoothed_score": float(winner.get("smoothed_score", 0)),
                "profit_factor": float(winner.get("profit_factor", 0)),
                "total_pnl": float(winner.get("total_pnl", 0)),
                "preset": str(winner.get("preset", "")),
                "label": str(winner.get("label", "")),
                "best_tf": str(winner.get("best_tf", "")),
            })
            self._state["executed_signals"] = executed_sigs

            print(f"  [CONFIRMATION] Signal at {sig_time} confirmed -> {direction} @ {entry_price}")

        self._state["pending_signals"] = still_pending
        return actions

    # ------------------------------------------------------------------
    # Main entry point — called every scan cycle
    # ------------------------------------------------------------------
    def process_scan(self, winner: dict, signals_df: pd.DataFrame,
                     current_bar: Optional[dict] = None) -> List[Dict]:
        self._verify_config_integrity()
        actions = []

        self._state["signal_info"] = {
            "smoothed_score": float(winner.get("smoothed_score", 0)),
            "profit_factor": float(winner.get("profit_factor", 0)),
            "total_pnl": float(winner.get("total_pnl", 0)),
            "preset": str(winner.get("preset", "")),
            "label": str(winner.get("label", "")),
            "best_tf": str(winner.get("best_tf", "")),
        }

        if current_bar is None:
            current_bar = self._extract_bar(signals_df)

        # Forming bar alert: check if the forming bar's range has expanded
        if current_bar and self._last_closed_bar_ts:
            self._check_forming_bar_volatility(current_bar, signals_df)

        # Phase 0: Daily loss limit check (before all position management)
        # Checks realized + unrealized PnL against soft/hard limits.
        # Hard breach: emergency close all open positions, suppress new entries.
        # Soft breach: log warning, reduce position size to 25%.
        if current_bar:
            can_continue, dl_reason, dl_actions = self._check_daily_loss_limit(current_bar)
            actions.extend(dl_actions)
            if not can_continue:
                self._print_summary()
                self._prev_bar = {
                    "close": float(current_bar.get("close", 0)),
                    "open": float(current_bar.get("open", 0)),
                    "high": float(current_bar.get("high", 0)),
                    "low": float(current_bar.get("low", 0)),
                    "datetime": str(current_bar.get("datetime", "")),
                }
                self._save_state()
                return actions
        elif self._realized_pnl <= self._max_daily_loss and not self._daily_loss_hard_breached:
            self._daily_loss_hard_breached = True
            print(f"  !!! DAILY LOSS LIMIT BREACHED (realized only, no bar data) !!! "
                  f"Realized: {self._realized_pnl:.2f}, Limit: {self._max_daily_loss:.2f}")

        # Phase 1: Check pending orders for fills
        if self.is_paper() and current_bar:
            actions += self._process_pending_fills(current_bar)
        elif self.is_live():
            actions += self._check_pending_live_orders()

        # Phase 1.5: Live EOD closure — place market exits near exchange close
        if self.is_live():
            actions += self._check_live_eod(current_bar)

        # Phase 2: Manage open positions (SL/target/trailing/breakeven)
        if current_bar:
            actions += self._manage_positions(current_bar)

        # Phase 2.5: Process pending signal confirmations (next-bar)
        if current_bar and self._state.get("pending_signals"):
            actions += self._process_pending_signals(winner, current_bar, signals_df)

        # Phase 3: Check for new signals (with MTF confirmation)
        can_trade, reason = self._can_trade(winner)
        if can_trade:
            actions += self._check_new_signals(winner, signals_df)
        else:
            actions.append({"type": "skip", "reason": reason})

        # Track bars_since_last_trade for cooldown
        bars_since = int(self._state.get("bars_since_last_trade", 999)) + 1
        has_open = bool(self._state.get("open_positions"))
        entry_types = {"order", "pending_signal", "fill"}
        entered_this_cycle = any(a.get("type") in entry_types for a in actions)
        if entered_this_cycle:
            bars_since = 0
        self._state["bars_since_last_trade"] = bars_since

        if actions:
            self._print_summary()

        if current_bar:
            self._prev_bar = {
                "close": float(current_bar.get("close", 0)),
                "open": float(current_bar.get("open", 0)),
                "high": float(current_bar.get("high", 0)),
                "low": float(current_bar.get("low", 0)),
                "datetime": str(current_bar.get("datetime", "")),
            }

        self._save_state()
        return actions

    # ------------------------------------------------------------------
    # Phase 1a: Pending order fill simulation (paper)
    # ------------------------------------------------------------------
    def _process_pending_fills(self, bar: dict) -> List[Dict]:
        actions = []
        still_pending = []

        for order in self._state.get("pending_orders", []):
            direction = order["direction"]
            entry = order["entry_price"]
            filled = False

            if direction == "BUY" and bar["high"] >= entry:
                filled = True
            elif direction == "SELL" and bar["low"] <= entry:
                filled = True

            if filled:
                order["fill_time"] = bar["datetime"]
                order["filled_at"] = "limit"
                order.setdefault("highest_price_since_entry", entry)
                order.setdefault("lowest_price_since_entry", entry)
                order.setdefault("trailing_stop_price", None)
                order.setdefault("breakeven_triggered", False)
                order.setdefault("breakeven_stop_price", None)
                order.setdefault("targets", order.get("targets", []))
                order.setdefault("partial_exits", [])
                order["unrealized_pnl"] = 0.0
                entry_slip, entry_fixed = self._compute_entry_costs(order["entry_price"], order["quantity"])
                order["entry_slippage_cost"] = entry_slip
                order["entry_fixed_cost"] = entry_fixed
                self._state.setdefault("open_positions", []).append(order)

                actions.append({
                    "type": "fill",
                    "direction": direction,
                    "quantity": order["quantity"],
                    "entry_price": entry,
                    "fill_time": bar["datetime"],
                    "pattern": order.get("pattern", ""),
                })
                print(f"  [FILL] {direction} {order['quantity']} @ {entry} filled at {bar['datetime']}")
            else:
                still_pending.append(order)

        self._state["pending_orders"] = still_pending
        return actions

    # ------------------------------------------------------------------
    # Phase 1b: Pending live order fill confirmation (live)
    # ------------------------------------------------------------------
    def _check_pending_live_orders(self) -> List[Dict]:
        actions = []
        remaining = []

        for order in self._state.get("pending_live_orders", []):
            entry_order_id = order.get("entry_order_id")
            if not entry_order_id:
                continue

            try:
                status_resp = self.repo.get_order_status(entry_order_id)
                order_status = status_resp.get("orderStatus", "").upper() if isinstance(status_resp, dict) else ""
            except Exception as e:
                print(f"  [WARN] get_order_status failed for {entry_order_id}: {e}")
                order_status = "UNKNOWN"

            if order_status in ("TRADED", "COMPLETE", "FILLED"):
                entry_price = float(status_resp.get("price", order["entry_price"]))
                order["fill_time"] = self._now_iso()
                order["entry_price"] = entry_price
                order.setdefault("highest_price_since_entry", entry_price)
                order.setdefault("lowest_price_since_entry", entry_price)
                order.setdefault("trailing_stop_price", None)
                order.setdefault("breakeven_triggered", False)
                order.setdefault("breakeven_stop_price", None)
                order.setdefault("targets", order.get("targets", []))
                order.setdefault("partial_exits", [])
                order["unrealized_pnl"] = 0.0
                entry_slip, entry_fixed = self._compute_entry_costs(entry_price, order["quantity"])
                order["entry_slippage_cost"] = entry_slip
                order["entry_fixed_cost"] = entry_fixed

                # Place SL/TP orders now that entry is filled
                sl_order_id = None
                targets_list = order.get("targets", [])
                tgt_order_ids = []

                if order.get("stop_loss") is not None:
                    try:
                        exit_dir = "SELL" if order["direction"] == "BUY" else "BUY"
                        sl_resp = self.repo.place_order(
                            transaction_type=exit_dir,
                            quantity=order["quantity"],
                            order_type="STOP_LOSS_MARKET",
                            trigger_price=order["stop_loss"],
                        )
                        sl_order_id = sl_resp.get("orderId", "") if isinstance(sl_resp, dict) else ""
                        print(f"    SL-M placed: trigger @ {order['stop_loss']} (ID: {sl_order_id})")
                    except Exception as e:
                        print(f"  [ERROR] SL placement failed: {e}")

                if targets_list:
                    exit_dir = "SELL" if order["direction"] == "BUY" else "BUY"
                    for tgt_lvl in targets_list:
                        try:
                            tgt_resp = self.repo.place_order(
                                transaction_type=exit_dir,
                                quantity=tgt_lvl["quantity"],
                                order_type="LIMIT",
                                price=tgt_lvl["price"],
                            )
                            tid = tgt_resp.get("orderId", "") if isinstance(tgt_resp, dict) else ""
                            tgt_order_ids.append(tid)
                            print(f"    TP{tgt_lvl['level']} placed: {tgt_lvl['price']} qty={tgt_lvl['quantity']} (ID: {tid})")
                        except Exception as e:
                            print(f"  [ERROR] TP{tgt_lvl['level']} placement failed: {e}")
                            tgt_order_ids.append(None)
                elif order.get("target") is not None:
                    try:
                        exit_dir = "SELL" if order["direction"] == "BUY" else "BUY"
                        tgt_resp = self.repo.place_order(
                            transaction_type=exit_dir,
                            quantity=order["quantity"],
                            order_type="LIMIT",
                            price=order["target"],
                        )
                        tgt_order_id = tgt_resp.get("orderId", "") if isinstance(tgt_resp, dict) else ""
                        tgt_order_ids = [tgt_order_id]
                        print(f"    Target placed: {order['target']} (ID: {tgt_order_id})")
                    except Exception as e:
                        print(f"  [ERROR] Target placement failed: {e}")

                order["sl_order_id"] = sl_order_id
                order["target_order_id"] = None
                order["target_order_ids"] = tgt_order_ids

                self._state.setdefault("open_positions", []).append(order)
                actions.append({
                    "type": "fill",
                    "direction": order["direction"],
                    "quantity": order["quantity"],
                    "entry_price": entry_price,
                    "fill_time": order["fill_time"],
                    "pattern": order.get("pattern", ""),
                    "sl_order_id": sl_order_id,
                    "target_order_ids": tgt_order_ids,
                })
                print(f"  [FILL] {order['direction']} {order['quantity']} @ {entry_price} filled (live) - SL/TP placed")

            elif order_status in ("REJECTED", "CANCELLED", "EXPIRED"):
                reason = status_resp.get("rejectionReason", order_status) if isinstance(status_resp, dict) else order_status
                print(f"  [CANCEL] Entry order {entry_order_id} {order_status}: {reason}")
                actions.append({"type": "cancel", "order_id": entry_order_id, "reason": order_status})
            else:
                remaining.append(order)

        self._state["pending_live_orders"] = remaining
        return actions

    # ------------------------------------------------------------------
    # Phase 2: Open position management (with trailing + breakeven)
    # ------------------------------------------------------------------
    def _apply_breakeven(self, pos: dict, close: float):
        if not self._be_enabled:
            return
        if pos.get("breakeven_triggered"):
            return
        entry = pos["entry_price"]
        tgt = pos.get("target")

        if tgt is None:
            # Ride mode: no fixed target to scale from — trigger breakeven
            # off the trailing-stop profit threshold instead, so winners are
            # protected at entry and then ridden by the trail.
            if not self._ride_mode:
                return
            direction = pos["direction"]
            profit_needed = entry * self._be_trigger_pct
            buffer = entry * self._be_buffer_pct
            if direction == "BUY" and (close - entry) >= profit_needed:
                pos["breakeven_stop_price"] = round(entry + buffer, 2)
                pos["breakeven_triggered"] = True
                print(f"  [BREAKEVEN] SL moved to {pos['breakeven_stop_price']} (ride mode)")
            elif direction == "SELL" and (entry - close) >= profit_needed:
                pos["breakeven_stop_price"] = round(entry - buffer, 2)
                pos["breakeven_triggered"] = True
                print(f"  [BREAKEVEN] SL moved to {pos['breakeven_stop_price']} (ride mode)")
            return

        direction = pos["direction"]
        if direction == "BUY" and tgt > entry:
            target_dist = tgt - entry
            profit_needed = target_dist * self._be_trigger_pct
            if (close - entry) >= profit_needed:
                buffer = target_dist * self._be_buffer_pct
                pos["breakeven_stop_price"] = round(entry + buffer, 2)
                pos["breakeven_triggered"] = True
                print(f"  [BREAKEVEN] SL moved to {pos['breakeven_stop_price']}")
        elif direction == "SELL" and tgt < entry:
            target_dist = entry - tgt
            profit_needed = target_dist * self._be_trigger_pct
            if (entry - close) >= profit_needed:
                buffer = target_dist * self._be_buffer_pct
                pos["breakeven_stop_price"] = round(entry - buffer, 2)
                pos["breakeven_triggered"] = True
                print(f"  [BREAKEVEN] SL moved to {pos['breakeven_stop_price']}")

    def _apply_trailing_stop(self, pos: dict, low: float, high: float, bar_time: str) -> Optional[float]:
        if not self._trailing_enabled:
            return None
        entry = pos["entry_price"]
        direction = pos["direction"]

        if direction == "BUY":
            if high > pos.get("highest_price_since_entry", entry):
                pos["highest_price_since_entry"] = high
            best = pos.get("highest_price_since_entry", entry)
            if best is None or best <= entry:
                return None
            profit_pct = (best - entry) / entry
            if profit_pct >= self._trail_after_pct:
                dist = best * self._trail_dist_pct
                new_stop = round(best - dist, 2) if self._use_decimal else best - dist
                current_stop = pos.get("trailing_stop_price")
                newly_armed = current_stop is None
                if current_stop is None or new_stop > current_stop:
                    pos["trailing_stop_price"] = round(new_stop, 2)
                    print(f"  [TRAIL] SL raised to {pos['trailing_stop_price']} (best={best})")
                    current_stop = pos["trailing_stop_price"]
                if newly_armed:
                    # Arm this bar; the trail can only stop the position out
                    # from the NEXT bar (bar-high to bar-low ordering is not
                    # knowable intra-bar).
                    return None
                if current_stop is not None and low <= current_stop + self._price_tol:
                    return current_stop
                elif self._log_near_miss and current_stop is not None:
                    if abs(low - current_stop) < 0.10 and low > current_stop:
                        print(f"  [NEAR-MISS TRAIL] BUY low={low:.2f} trail={current_stop:.2f} diff={abs(low - current_stop):.4f}")
        else:
            if low < pos.get("lowest_price_since_entry", entry):
                pos["lowest_price_since_entry"] = low
            best = pos.get("lowest_price_since_entry", entry)
            if best is None or best >= entry:
                return None
            profit_pct = (entry - best) / entry
            if profit_pct >= self._trail_after_pct:
                dist = best * self._trail_dist_pct
                new_stop = round(best + dist, 2) if self._use_decimal else best + dist
                current_stop = pos.get("trailing_stop_price")
                newly_armed = current_stop is None
                if current_stop is None or new_stop < current_stop:
                    pos["trailing_stop_price"] = round(new_stop, 2)
                    print(f"  [TRAIL] SL lowered to {pos['trailing_stop_price']} (best={best})")
                    current_stop = pos["trailing_stop_price"]
                if newly_armed:
                    return None
                if current_stop is not None and high >= current_stop - self._price_tol:
                    return current_stop
                elif self._log_near_miss and current_stop is not None:
                    if abs(high - current_stop) < 0.10 and high < current_stop:
                        print(f"  [NEAR-MISS TRAIL] SELL high={high:.2f} trail={current_stop:.2f} diff={abs(high - current_stop):.4f}")
        return None

    def _resolve_same_bar_live(self, sl_hit, tp_hit, direction, sl, tgt, entry,
                                open_p, high, low, close):
        """Resolve same-bar SL+TP according to exit_resolution policy.
        Returns (sl_hit, tp_hit, exit_price_override, exit_reason_override).
        exit_price_override is None when normal flow applies."""
        if not (sl_hit and tp_hit):
            return sl_hit, tp_hit, None, None

        res = self._exit_resolution

        if self._log_same_bar:
            print(f"  [SAME-BAR SL+TP] Bar range [{low:.2f}-{high:.2f}] spans "
                  f"both SL={sl:.2f} and TP={tgt:.2f} -- resolution={res}")

        if res in ("conservative", "most_conservative"):
            return True, False, None, None

        if res == "optimistic":
            return False, True, None, None

        if res == "neutral" and sl is not None and tgt is not None:
            mid = round((sl + tgt) / 2, 2)
            return True, False, mid, f"Target+SL (neutral, mid={mid})"

        if res == "split":
            return True, True, None, None

        if res == "ohlc_traversal" and open_p is not None:
            if direction == "BUY":
                if close >= open_p:
                    return True, False, None, None
                else:
                    return False, True, None, None
            else:
                if close < open_p:
                    return True, False, None, None
                else:
                    return False, True, None, None

        if res == "ohlc_chronological" and open_p is not None:
            dist_sl = abs(open_p - sl) if sl is not None else float("inf")
            dist_tp = abs(open_p - tgt) if tgt is not None else float("inf")
            if dist_sl < dist_tp:
                return True, False, None, None
            else:
                return False, True, None, None

        return True, False, None, None

    def _manage_positions(self, bar: dict) -> List[Dict]:
        actions = []
        remaining = []

        for pos in self._state.get("open_positions", []):
            direction = pos["direction"]
            entry = pos["entry_price"]
            qty = pos["quantity"]
            sl = pos.get("stop_loss")
            tgt = pos.get("target")
            targets_list = pos.get("targets", [])

            # 1. Breakeven
            self._apply_breakeven(pos, bar["close"])

            # 2. Trailing stop
            ts_exit = self._apply_trailing_stop(pos, bar["low"], bar["high"], bar["datetime"])
            if ts_exit is not None:
                realized = self._close_position_full(pos, ts_exit, bar, "Trailing stop")
                actions.append(realized)
                continue

            # 3. Compute SL hit (don't close yet — resolve with TP if both)
            sl_hit = False
            effective_sl = sl
            if pos.get("breakeven_triggered") and pos.get("breakeven_stop_price") is not None:
                if direction == "BUY":
                    effective_sl = max(sl, pos["breakeven_stop_price"]) if sl is not None else pos["breakeven_stop_price"]
                else:
                    effective_sl = min(sl, pos["breakeven_stop_price"]) if sl is not None else pos["breakeven_stop_price"]

            if direction == "BUY":
                if effective_sl is not None and bar["low"] <= effective_sl + self._price_tol:
                    sl_hit = True
                elif self._log_near_miss and effective_sl is not None:
                    if abs(float(bar["low"]) - effective_sl) < 0.10 and float(bar["low"]) > effective_sl:
                        print(f"  [NEAR-MISS SL] BUY low={bar['low']:.2f} sl={effective_sl:.2f} diff={abs(bar['low'] - effective_sl):.4f}")
            else:
                if effective_sl is not None and bar["high"] >= effective_sl - self._price_tol:
                    sl_hit = True
                elif self._log_near_miss and effective_sl is not None:
                    if abs(float(bar["high"]) - effective_sl) < 0.10 and float(bar["high"]) < effective_sl:
                        print(f"  [NEAR-MISS SL] SELL high={bar['high']:.2f} sl={effective_sl:.2f} diff={abs(bar['high'] - effective_sl):.4f}")

            # Compute single-target TP hit
            tp_hit = False
            tp_price = None
            if not targets_list:
                if direction == "BUY" and tgt is not None and bar["high"] >= tgt - self._price_tol:
                    tp_hit = True
                    tp_price = tgt
                elif direction == "SELL" and tgt is not None and bar["low"] <= tgt + self._price_tol:
                    tp_hit = True
                    tp_price = tgt

            # Same-bar SL+TP resolution (single-target mode only)
            if sl_hit and tp_hit and not targets_list:
                res_sl, res_tp, exit_ov, reason_ov = self._resolve_same_bar_live(
                    sl_hit, tp_hit, direction, effective_sl, tp_price, entry,
                    bar.get("open", bar["close"]), bar["high"], bar["low"], bar["close"])
                sl_hit, tp_hit = res_sl, res_tp

                if exit_ov is not None:
                    realized = self._close_position_full(pos, exit_ov, bar, reason_ov)
                    actions.append(realized)
                    continue

                if res_tp and not res_sl:
                    realized = self._close_position_full(pos, tp_price, bar, "Target")
                    actions.append(realized)
                    continue

                if self._exit_resolution == "split":
                    split_qty = max(1, pos["quantity"] // 2)
                    self._record_partial_close(pos, tp_price, split_qty, bar, "Split-TP")
                    self._add_close_action(actions, pos, tp_price, split_qty, "Split-TP")
                    pos["quantity"] -= split_qty
                    if pos["quantity"] <= 0:
                        pos["quantity"] = 0
                        continue
                    realized = self._close_position_full(pos, effective_sl, bar, "Stop loss")
                    actions.append(realized)
                    continue

            if sl_hit:
                realized = self._close_position_full(pos, effective_sl, bar, "Stop loss")
                actions.append(realized)
                continue

            if tp_hit and tp_price is not None and not targets_list:
                realized = self._close_position_full(pos, tp_price, bar, "Target")
                actions.append(realized)
                continue

            # 4. Partial exit target check — iterate multi-level targets
            if targets_list:
                any_hit = False
                targets_hit_this_bar = []

                for tgt_lvl in targets_list:
                    if tgt_lvl.get("hit", False):
                        continue
                    lvl_price = tgt_lvl["price"]
                    hit_this_level = False
                    if direction == "BUY" and bar["high"] >= lvl_price - self._price_tol:
                        hit_this_level = True
                    elif direction == "SELL" and bar["low"] <= lvl_price + self._price_tol:
                        hit_this_level = True

                    if hit_this_level:
                        tgt_qty = tgt_lvl["quantity"]
                        actual_qty = min(tgt_qty, pos["quantity"])
                        targets_hit_this_bar.append({
                            "level": tgt_lvl["level"],
                            "price": lvl_price,
                            "quantity": actual_qty if actual_qty > 0 else tgt_qty,
                        })
                        any_hit = True

                # Gap-aware multi-TP resolution
                gap_detected = False
                gap_resolved = False
                prev_close = float(self._prev_bar.get("close", 0)) if self._prev_bar else None
                if any_hit and len(targets_hit_this_bar) >= 2:
                    gap_detected = self._is_gap_bar(bar.get("open"), prev_close)
                    if gap_detected and self._tp_gap_alert_enabled:
                        tp_prices = [t["price"] for t in targets_hit_this_bar]
                        direction_str = "UP" if bar.get("open", 0) > (prev_close or 0) else "DOWN"
                        print(f"  [GAP-ALERT] Gap {direction_str} bar | "
                              f"open={bar.get('open', 0):.2f} prev_close={prev_close:.2f} | "
                              f"Both TPs ({tp_prices}) hit -> "
                              f"resolution={self._multi_tp_gap_resolution}")

                    if gap_detected:
                        resolution = self._multi_tp_gap_resolution
                        if resolution == "fill_at_first_available":
                            gap_resolved = True
                            fill_price = float(bar.get("open", bar.get("close", 0)))
                            total_qty = pos["quantity"]
                            self._record_partial_close(pos, fill_price, total_qty, bar, "GAP_ALL")
                            pos["quantity"] = 0
                            # Mark all targets as hit
                            for tgt_lvl in targets_list:
                                tgt_lvl["hit"] = True
                            self._add_close_action(actions, pos, fill_price, total_qty,
                                                   f"Gap-jumped targets: all filled at {fill_price:.2f}")
                            self._cancel_live_orders(pos)
                            remaining_to_close = pos["quantity"]
                            if remaining_to_close > 0:
                                # Should not happen since qty=0, but handle
                                weighted_price = self._weighted_exit_price(pos)
                                if direction == "BUY":
                                    realized = (weighted_price - entry) * remaining_to_close
                                else:
                                    realized = (entry - weighted_price) * remaining_to_close
                                self._realized_pnl += realized
                            self._state.setdefault("closed_positions", []).append({
                                "direction": direction,
                                "quantity": total_qty,
                                "entry_price": entry,
                                "exit_price": fill_price,
                                "exit_reason": f"Gap-jumped targets",
                                "realized_pnl": round(
                                    self._compute_lot_pnl(entry, fill_price, total_qty, direction, 0, 0), 2),
                                "entry_time": pos.get("fill_time", pos.get("signal_time", "")),
                                "exit_time": bar["datetime"],
                                "pattern": pos.get("pattern", ""),
                                "label": pos.get("label", self._state.get("signal_info", {}).get("label", "")),
                                "best_tf": pos.get("best_tf", self._state.get("signal_info", {}).get("best_tf", "")),
                            })
                            print(f"  [CLOSE] {direction} {total_qty} @ {fill_price} (Gap-jumped targets) PnL: "
                                  f"{round(self._compute_lot_pnl(entry, fill_price, total_qty, direction, 0, 0), 2):+.2f}")
                            continue

                # Standard sequential partial exits
                if not gap_resolved and any_hit:
                    exits_applied = 0
                    for tgt_hit in targets_hit_this_bar:
                        if self._max_partial_exits_per_bar > 0 and exits_applied >= self._max_partial_exits_per_bar:
                            continue
                        lvl_price = tgt_hit["price"]
                        tgt_qty = tgt_hit["quantity"]
                        actual_qty = min(tgt_qty, pos["quantity"])
                        if actual_qty > 0:
                            # Mark corresponding target as hit
                            for t in targets_list:
                                if t.get("level") == tgt_hit["level"]:
                                    t["hit"] = True
                                    break
                            self._record_partial_close(pos, lvl_price, actual_qty, bar, f"TP{tgt_hit['level']}")
                            pos["quantity"] -= actual_qty
                            if pos["quantity"] < 0:
                                pos["quantity"] = 0
                            self._add_close_action(actions, pos, lvl_price, actual_qty, f"TP{tgt_hit['level']}")
                            exits_applied += 1

                if any_hit:
                    if pos["quantity"] <= 0 or all(t.get("hit", False) for t in targets_list):
                        self._cancel_live_orders(pos)
                        remaining_to_close = pos["quantity"]
                        if remaining_to_close > 0:
                            weighted_price = self._weighted_exit_price(pos)
                            if direction == "BUY":
                                realized = (weighted_price - entry) * remaining_to_close
                            else:
                                realized = (entry - weighted_price) * remaining_to_close
                            self._realized_pnl += realized
                            if realized > 0:
                                self._win_count += 1
                            else:
                                self._loss_count += 1
                            self._state.setdefault("closed_positions", []).append({
                                "direction": direction,
                                "quantity": remaining_to_close,
                                "entry_price": entry,
                                "exit_price": weighted_price,
                                "exit_reason": "Partial targets",
                                "realized_pnl": round(realized, 2),
                                "entry_time": pos.get("fill_time", pos.get("signal_time", "")),
                                "exit_time": bar["datetime"],
                                "pattern": pos.get("pattern", ""),
                                "label": pos.get("label", self._state.get("signal_info", {}).get("label", "")),
                                "best_tf": pos.get("best_tf", self._state.get("signal_info", {}).get("best_tf", "")),
                            })
                            print(f"  [CLOSE] {direction} {remaining_to_close} @ {weighted_price} (Partial targets) PnL: {realized:+.2f}")
                    else:
                        if self.is_live():
                            self._update_live_sl_for_remaining(pos)
                        pos["target"] = next((t["price"] for t in targets_list if not t.get("hit", False)), pos.get("target"))
                        pos["unrealized_pnl"] = round((bar["close"] - entry) * pos["quantity"], 2) if direction == "BUY" else round((entry - bar["close"]) * pos["quantity"], 2)
                        self._trailing_log_after_partial(pos, bar)
                        self._validate_trailing_post_partial(pos, bar)
                        remaining.append(pos)
                    continue

                pos["target"] = tgt
            else:
                # Single target already handled in step 3's integrated SL+TP block
                pass

            if direction == "BUY":
                pos["unrealized_pnl"] = round((bar["close"] - entry) * pos["quantity"], 2)
            else:
                pos["unrealized_pnl"] = round((entry - bar["close"]) * pos["quantity"], 2)

            # Intra-bar P&L path divergence alert: flag bars where close-based
            # P&L differs from extreme-based P&L by more than the threshold.
            if self._pnl_path_divergence_alert_pct > 0 and entry > 0:
                close_pnl = pos["unrealized_pnl"]
                if direction == "BUY":
                    high_pnl = round((bar["high"] - entry) * pos["quantity"], 2)
                    low_pnl = round((bar["low"] - entry) * pos["quantity"], 2)
                else:
                    high_pnl = round((entry - bar["low"]) * pos["quantity"], 2)
                    low_pnl = round((entry - bar["high"]) * pos["quantity"], 2)
                if close_pnl != 0:
                    max_extreme = max(abs(high_pnl), abs(low_pnl))
                    if max_extreme > 0:
                        divergence = abs(max_extreme - abs(close_pnl)) / abs(close_pnl) * 100
                        if divergence >= self._pnl_path_divergence_alert_pct:
                            mfe_pts = bar["high"] - entry if direction == "BUY" else entry - bar["low"]
                            mae_pts = bar["low"] - entry if direction == "BUY" else entry - bar["high"]
                            print(f"  [PATH-DIVERGE] High intra-bar volatility at {bar['datetime']}: "
                                  f"{direction} direction, "
                                  f"MFE={mfe_pts:.2f}pts close-P&L={close_pnl:.2f} "
                                  f"MAE={mae_pts:.2f}pts, "
                                  f"divergence={divergence:.0f}% > {self._pnl_path_divergence_alert_pct:.0f}% threshold")

            remaining.append(pos)

        self._state["open_positions"] = remaining
        return actions

    def _record_partial_close(self, pos, exit_price, exit_qty, bar, reason):
        entry = pos["entry_price"]
        direction = pos["direction"]
        slip_cost = self._compute_exit_slippage(exit_price, exit_qty)
        fixed_cost = self._compute_exit_fixed_cost()
        lot_pnl = self._compute_lot_pnl(entry, exit_price, exit_qty, direction, slip_cost, fixed_cost)
        entry_fixed = pos.get("entry_fixed_cost", 0.0)

        pos.setdefault("partial_exits", []).append({
            "level": reason,
            "exit_time": bar["datetime"],
            "exit_price": exit_price,
            "quantity": exit_qty,
            "slippage_cost": slip_cost,
            "fixed_cost": fixed_cost,
            "lot_pnl": lot_pnl,
        })

        self._state.setdefault("closed_positions", []).append({
            "direction": direction,
            "quantity": exit_qty,
            "entry_price": entry,
            "exit_price": exit_price,
            "exit_reason": reason,
            "realized_pnl": lot_pnl - entry_fixed if pos.get("partial_exits") and len(pos["partial_exits"]) == 1 else lot_pnl,
            "entry_time": pos.get("fill_time", pos.get("signal_time", "")),
            "exit_time": bar["datetime"],
            "pattern": pos.get("pattern", ""),
            "label": pos.get("label", self._state.get("signal_info", {}).get("label", "")),
            "best_tf": pos.get("best_tf", self._state.get("signal_info", {}).get("best_tf", "")),
            "is_partial": True,
        })
        entry_fixed = pos.get("entry_fixed_cost", 0.0)
        pnl_total = lot_pnl - (entry_fixed if pos.get("partial_exits") and len(pos["partial_exits"]) == 1 else 0.0)
        self._realized_pnl += pnl_total
        if pnl_total > 0:
            self._win_count += 1
        else:
            self._loss_count += 1
        print(f"  [PARTIAL] {direction} {exit_qty} @ {exit_price} ({reason}) lot_PnL: {lot_pnl:+.2f}")

    def _close_position_full(self, pos, exit_price, bar, reason):
        entry = pos["entry_price"]
        direction = pos["direction"]
        qty = pos["quantity"]
        slip_cost = self._compute_exit_slippage(exit_price, qty)
        fixed_cost = self._compute_exit_fixed_cost()
        lot_pnl = self._compute_lot_pnl(entry, exit_price, qty, direction, slip_cost, fixed_cost)
        entry_fixed = pos.get("entry_fixed_cost", 0.0)
        pnl_total = lot_pnl - entry_fixed

        self._cancel_live_orders(pos)
        self._realized_pnl += pnl_total
        if pnl_total > 0:
            self._win_count += 1
        else:
            self._loss_count += 1
        self._register_direction_result(direction, pnl_total, bar.get("datetime"))

        self._state.setdefault("closed_positions", []).append({
            "direction": direction,
            "quantity": qty,
            "entry_price": entry,
            "exit_price": exit_price,
            "exit_reason": reason,
            "realized_pnl": round(pnl_total, 2),
            "entry_time": pos.get("fill_time", pos.get("signal_time", "")),
            "exit_time": bar["datetime"],
            "pattern": pos.get("pattern", ""),
            "label": pos.get("label", self._state.get("signal_info", {}).get("label", "")),
            "best_tf": pos.get("best_tf", self._state.get("signal_info", {}).get("best_tf", "")),
            "entry_slippage": round(pos.get("entry_slippage_cost", 0.0), 2),
            "exit_slippage": round(slip_cost, 2),
            "entry_fixed_cost": round(entry_fixed, 2),
            "exit_fixed_cost": round(fixed_cost, 2),
        })

        print(f"  [CLOSE] {direction} {qty} @ {exit_price} ({reason}) PnL: {pnl_total:+.2f}")
        partials = pos.get("partial_exits", [])
        if partials:
            partial_slips = [p.get("slippage_cost", 0.0) for p in partials]
            entry_slip = pos.get("entry_slippage_cost", 0.0)
            total_exit_slip = sum(partial_slips) + slip_cost
            print(f"  [SLIPPAGE] Entry: {entry_slip:.2f} | "
                  f"Exits ({len(partials)} partial + final): "
                  f"{[f'{s:.2f}' for s in partial_slips + [slip_cost]]} "
                  f"total={total_exit_slip:.2f} | "
                  f"Round-trip: {entry_slip + total_exit_slip:.2f}")
        return {
            "type": "close",
            "direction": direction,
            "quantity": qty,
            "entry_price": entry,
            "exit_price": exit_price,
            "reason": reason,
            "realized_pnl": round(pnl_total, 2),
        }

    def _add_close_action(self, actions, pos, exit_price, qty, reason):
        entry = pos["entry_price"]
        direction = pos["direction"]
        slip_cost = self._compute_exit_slippage(exit_price, qty)
        fixed_cost = self._compute_exit_fixed_cost()
        lot_pnl = self._compute_lot_pnl(entry, exit_price, qty, direction, slip_cost, fixed_cost)
        entry_fixed = pos.get("entry_fixed_cost", 0.0)
        pnl_total = lot_pnl - (entry_fixed if pos.get("partial_exits") and len(pos["partial_exits"]) == 1 else 0.0)
        actions.append({
            "type": "close",
            "direction": direction,
            "quantity": qty,
            "entry_price": entry,
            "exit_price": exit_price,
            "reason": reason,
            "realized_pnl": round(pnl_total, 2),
        })

    def _weighted_exit_price(self, pos):
        partials = pos.get("partial_exits", [])
        if not partials:
            return pos.get("target", pos["entry_price"])
        total_qty = sum(p.get("quantity", 0) for p in partials)
        if total_qty <= 0:
            return pos.get("target", pos["entry_price"])
        return round(sum(p["exit_price"] * p["quantity"] for p in partials) / total_qty, 2)

    def _cancel_live_orders(self, pos):
        if not self.is_live():
            return
        for oid_key in ("sl_order_id", "target_order_id", "target_order_ids"):
            val = pos.get(oid_key)
            if val is None:
                continue
            ids_to_cancel = val if isinstance(val, list) else [val]
            for oid in ids_to_cancel:
                if oid:
                    try:
                        self.repo.cancel_order(oid)
                    except Exception:
                        pass

    def _update_live_sl_for_remaining(self, pos):
        if not self.is_live():
            return
        sl = pos.get("stop_loss")
        if sl is None:
            return
        new_qty = pos["quantity"]
        if new_qty <= 0:
            return
        for oid_key in ("sl_order_id",):
            oid = pos.get(oid_key)
            if oid:
                try:
                    self.repo.cancel_order(oid)
                except Exception:
                    pass
        try:
            exit_dir = "SELL" if pos["direction"] == "BUY" else "BUY"
            sl_resp = self.repo.place_order(
                transaction_type=exit_dir,
                quantity=new_qty,
                order_type="STOP_LOSS_MARKET",
                trigger_price=sl,
            )
            pos["sl_order_id"] = sl_resp.get("orderId", "") if isinstance(sl_resp, dict) else ""
            print(f"    SL-M updated: remaining qty={new_qty} trigger @ {sl} (ID: {pos['sl_order_id']})")
        except Exception as e:
            print(f"  [ERROR] SL update failed: {e}")

    def _trailing_log_after_partial(self, pos, bar):
        if not self._trailing_enabled:
            return
        trail = pos.get("trailing_stop_price")
        if trail is not None:
            cur = bar["high"] if pos["direction"] == "BUY" else bar["low"]
            print(f"  [TRAIL] Partial exit: remaining_qty={pos['quantity']}, "
                  f"trailing_SL={trail:.2f}, price_dist={abs(cur - trail):.2f}")
        else:
            print(f"  [TRAIL] Partial exit: remaining_qty={pos['quantity']}, "
                  f"trailing_SL=not yet activated")

    def _validate_trailing_post_partial(self, pos, bar):
        trail = pos.get("trailing_stop_price")
        if trail is None:
            return
        direction = pos["direction"]
        if direction == "BUY":
            if trail > bar["high"] + self._price_tol:
                print(f"  [WARN] TRAIL CORRUPTED: BUY trail={trail:.2f} > bar high={bar['high']:.2f} "
                      f"(would trigger immediately -- resetting trail to None)")
                pos["trailing_stop_price"] = None
        else:
            if trail < bar["low"] - self._price_tol:
                print(f"  [WARN] TRAIL CORRUPTED: SELL trail={trail:.2f} < bar low={bar['low']:.2f} "
                      f"(would trigger immediately -- resetting trail to None)")
                pos["trailing_stop_price"] = None

    # ------------------------------------------------------------------
    # Phase 3: New signal processing (with MTF confirmation)
    # ------------------------------------------------------------------
    def _check_mtf_confirmation(self, signal_direction: int, best_tf: str, export_dir: str) -> tuple:
        if not self._mtf_enabled or not export_dir or not os.path.isdir(export_dir):
            return True, "mtf_disabled_or_no_dir"

        best_rank = _TF_ORDER.get(best_tf, 0)
        min_slope = self._mtf_min_slope

        # Gather latest slope values from higher timeframes
        for tf_name, rank in _TF_ORDER.items():
            if rank <= best_rank:
                continue
            sig_path = os.path.join(export_dir, f"signals_{tf_name}.csv")
            if not os.path.isfile(sig_path):
                continue
            try:
                sdf = pd.read_csv(sig_path, comment="#")
                if sdf.empty:
                    continue
                last = sdf.iloc[-1]
                fast_slope = float(last.get("ema_fast_slope_deg", 0))
                slow_slope = float(last.get("ema_slow_slope_deg", 0))
            except Exception:
                continue

            if signal_direction == 1:  # BUY
                if fast_slope < min_slope or slow_slope < min_slope:
                    return False, f"{tf_name} slopes not bullish (F={fast_slope:.1f} S={slow_slope:.1f})"
            else:  # SELL
                neg_min = -min_slope
                if fast_slope > neg_min or slow_slope > neg_min:
                    return False, f"{tf_name} slopes not bearish (F={fast_slope:.1f} S={slow_slope:.1f})"

        return True, "mtf_confirmed"

    def _check_new_signals(self, winner: dict, signals_df: pd.DataFrame) -> List[Dict]:
        actions = []
        size_mult = float(winner.get("size_multiplier", 0))
        best_tf = str(winner.get("best_tf", ""))
        export_dir = str(winner.get("export_dir", ""))

        executed_sigs = self._state.get("executed_signals", [])
        executed_keys = {s["key"] if isinstance(s, dict) else s for s in executed_sigs}

        signal_meta = {
            "smoothed_score": float(winner.get("smoothed_score", 0)),
            "profit_factor": float(winner.get("profit_factor", 0)),
            "total_pnl": float(winner.get("total_pnl", 0)),
            "preset": str(winner.get("preset", "")),
            "label": str(winner.get("label", "")),
            "best_tf": best_tf,
        }

        if signals_df is None or signals_df.empty:
            return actions

        for _, row in signals_df.iterrows():
            sig = int(row.get("signal", 0))
            if sig == 0:
                continue
            if not self._direction_allowed("BUY" if sig == 1 else "SELL"):
                continue

            key = self._signal_key(row)
            if key in executed_keys:
                continue

            entry_price = float(row.get("entry_price", 0))
            if entry_price <= 0:
                continue

            sig_time = str(row.get("datetime", ""))
            direction = "BUY" if sig == 1 else "SELL"
            if self._direction_locked(direction, sig_time):
                until = self._direction_locked_until.get(direction, "")
                print(f"  [RISK BLOCK] {direction} signal at {sig_time} skipped: "
                      f"direction locked until {until}")
                executed_sigs.append({
                    "key": key,
                    "blocked": "direction_lock",
                    **signal_meta,
                })
                executed_keys.add(key)
                self._state["executed_signals"] = executed_sigs
                continue

            # MTF confirmation
            if self._mtf_enabled:
                mtf_ok, mtf_reason = self._check_mtf_confirmation(sig, best_tf, export_dir)
                if not mtf_ok:
                    print(f"  [MTF BLOCK] Signal {sig} on {best_tf} rejected: {mtf_reason}")
                    executed_sigs.append({"key": key})
                    executed_keys.add(key)
                    self._state["executed_signals"] = executed_sigs
                    self._state["order_count"] = self._state.get("order_count", 0) + 1
                    continue

            sl = float(row.get("stop_loss", 0)) if pd.notna(row.get("stop_loss")) else None
            tgt = float(row.get("target", 0)) if pd.notna(row.get("target")) else None
            if self._ride_mode:
                # Ride mode: no fixed target — the position rides the
                # trailing stop instead of booking at the signal target.
                tgt = None
            pattern = str(row.get("pattern", ""))
            sig_time = str(row.get("datetime", ""))

            # Next-bar confirmation: store as pending signal instead of placing immediately
            if self._confirm_next_bar:
                pending_sigs = self._state.get("pending_signals", [])
                pending_sigs.append({
                    "key": key,
                    "sig": sig,
                    "trigger": entry_price,
                    "sl": sl,
                    "tgt": tgt,
                    "pattern": pattern,
                    "signal_time": sig_time,
                    "signal_bar_high": float(row.get("high", 0)),
                    "signal_bar_low": float(row.get("low", 0)),
                    "pending_bars": 0,
                    "confirmation_entry_mode": self._confirmation_entry_mode,
                    "confirmation_trigger_pct": self._confirmation_trigger_pct,
                    "confirmation_timeout": self._confirmation_timeout,
                    **{k: v for k, v in signal_meta.items()},
                })
                self._state["pending_signals"] = pending_sigs
                direction = "BUY" if sig == 1 else "SELL"
                print(f"  [PENDING] {direction} signal at {sig_time} -> awaiting next-bar confirmation "
                      f"(mode={self._confirmation_entry_mode})")
                actions.append({"type": "pending_signal", "direction": direction, "entry_price": entry_price, "signal_time": sig_time})
                continue

            direction = "BUY" if sig == 1 else "SELL"
            qty = self.compute_quantity(entry_price, size_mult)

            action = self._place_order(direction, qty, entry_price, sl, tgt, sig_time, pattern)
            actions.append(action)

            executed_sigs.append({
                "key": key,
                **signal_meta,
            })
            executed_keys.add(key)
            self._state["executed_signals"] = executed_sigs
            self._state["order_count"] = self._state.get("order_count", 0) + 1

        return actions

    def _place_order(self, direction: str, qty: int, entry_price: float,
                     sl: Optional[float], tgt: Optional[float],
                     sig_time: str, pattern: str) -> Dict:
        order_id = self._next_id()
        targets = self._build_partial_targets(entry_price, sl, tgt, direction, qty)
        si = self._state.get("signal_info", {})

        if self.is_paper():
            order = {
                "id": order_id,
                "direction": direction,
                "quantity": qty,
                "entry_price": entry_price,
                "stop_loss": sl,
                "target": targets[0]["price"] if targets else tgt,
                "targets": targets,
                "partial_exits": [],
                "signal_time": sig_time,
                "pattern": pattern,
                "created_at": self._now_iso(),
                "label": str(si.get("label", "")),
                "best_tf": str(si.get("best_tf", "")),
            }
            self._state.setdefault("pending_orders", []).append(order)
            print(f"  [PAPER] {direction} {qty} @ {entry_price} (pending fill)")
            if sl:
                print(f"    SL: {sl}")
            if tgt:
                print(f"    Target: {tgt}")
            if targets:
                for t in targets:
                    print(f"      TP{t['level']}: {t['price']} (fraction={t['fraction']}, qty={t['quantity']})")
            return {
                "type": "order",
                "status": "pending",
                "direction": direction,
                "quantity": qty,
                "entry_price": entry_price,
                "stop_loss": sl,
                "target": tgt,
                "order_id": order_id,
                "mode": "paper",
            }

        # Live mode — place entry order only (LIMIT)
        try:
            entry_result = self.repo.place_order(
                transaction_type=direction,
                quantity=qty,
                order_type="LIMIT",
                price=entry_price,
            )
            entry_order_id = entry_result.get("orderId", "") if isinstance(entry_result, dict) else ""
            print(f"  [LIVE] Entry LIMIT placed: {direction} {qty} @ {entry_price} (ID: {entry_order_id})")

            entry_slip, entry_fixed = self._compute_entry_costs(entry_price, qty)
            live_order = {
                "id": order_id,
                "direction": direction,
                "quantity": qty,
                "entry_price": entry_price,
                "stop_loss": sl,
                "target": targets[0]["price"] if targets else tgt,
                "targets": targets,
                "partial_exits": [],
                "signal_time": sig_time,
                "pattern": pattern,
                "created_at": self._now_iso(),
                "entry_order_id": entry_order_id,
                "sl_order_id": None,
                "target_order_id": None,
                "target_order_ids": [],
                "entry_slippage_cost": entry_slip,
                "entry_fixed_cost": entry_fixed,
                "label": str(si.get("label", "")),
                "best_tf": str(si.get("best_tf", "")),
            }
            self._state.setdefault("pending_live_orders", []).append(live_order)

            return {
                "type": "order",
                "status": "live_entry_pending",
                "direction": direction,
                "quantity": qty,
                "entry_price": entry_price,
                "entry_order_id": entry_order_id,
                "mode": "live",
            }

        except Exception as e:
            print(f"  [ERROR] Entry order placement failed: {e}")
            return {"type": "order", "status": f"failed: {e}", "direction": direction}

    def _get_current_positions(self) -> List[Dict]:
        if self.is_paper():
            return self._state.get("open_positions", [])
        try:
            result = self.repo.get_positions()
            if isinstance(result, list):
                return result
            if isinstance(result, dict) and "data" in result:
                return result["data"]
            return []
        except Exception as e:
            print(f"  [WARN] Could not fetch positions: {e}")
            return []

    # ------------------------------------------------------------------
    # Portfolio summary
    # ------------------------------------------------------------------
    def _print_summary(self):
        open_positions = self._state.get("open_positions", [])
        pending = self._state.get("pending_orders", [])
        pending_live = self._state.get("pending_live_orders", [])

        open_pnl = sum(p.get("unrealized_pnl", 0.0) for p in open_positions)
        total_trades = self._win_count + self._loss_count
        wr = (self._win_count / total_trades * 100) if total_trades > 0 else 0.0

        total_exposure = self._realized_pnl + open_pnl
        loss_pct = (total_exposure / self._max_daily_loss * 100) if self._max_daily_loss < 0 else 0.0

        print(f"  {'-' * 55}")
        print(f"  PORTFOLIO | Realized: {self._realized_pnl:+>9.2f} | "
              f"Open: {open_pnl:+>9.2f} | "
              f"Total: {total_exposure:+>9.2f}")
        print(f"            | Trades: {total_trades} | "
              f"Wins: {self._win_count} Losses: {self._loss_count} | "
              f"WR: {wr:.1f}% | "
              f"DailyLimit: {loss_pct:.0f}%")
        if self._daily_loss_hard_breached:
            print(f"            | ** DAILY LOSS LIMIT BREACHED -- no new trades **")
        elif self._soft_limit_triggered:
            print(f"            | ** SOFT LOSS LIMIT ACTIVE -- position size 25% **")
        if pending:
            print(f"            | Pending fills (paper): {len(pending)}")
        if pending_live:
            print(f"            | Pending entry fills (live): {len(pending_live)}")
        if open_positions:
            print(f"            | Open positions: {len(open_positions)}")
        print(f"  {'-' * 55}")
