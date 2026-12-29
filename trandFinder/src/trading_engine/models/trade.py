import math
import os
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional, List, Dict


class TradeType(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


@dataclass
class Trade:
    entry_time: datetime
    entry_price: float
    quantity: int
    trade_type: TradeType = TradeType.BUY
    trade_id: str = ""
    exit_time: Optional[datetime] = None
    exit_price: Optional[float] = None
    reason: str = ""
    stop_loss: Optional[float] = None
    target: Optional[float] = None
    pattern: str = ""

    # Multiple take-profit support
    targets: List[Dict] = field(default_factory=list)
    partial_exits: List[Dict] = field(default_factory=list)

    # Trailing target support (profit-taking trail)
    trailing_target_enabled: bool = False
    trailing_target_price: Optional[float] = None
    trail_after_profit_pct: float = 0.5
    trail_distance_pct: float = 0.3

    # Trailing stop loss (profit-protection trail)
    trailing_stop_enabled: bool = False
    trailing_stop_price: Optional[float] = None
    trail_stop_after_profit_pct: float = 0.5
    trail_stop_distance_pct: float = 0.3
    highest_price_since_entry: Optional[float] = None
    lowest_price_since_entry: Optional[float] = None

    # ATR-based trailing stop (engine-aware: "trend" vs "scalp").
    # Independent of the percentage-based trailing stop above.
    entry_engine: str = "scalp"
    atr_trail_enabled: bool = False
    atr_trail_mult: float = 0.0
    atr_breakeven_mult: float = 0.0
    atr_breakeven_done: bool = False
    atr_trail_price: Optional[float] = None

    # Breakeven stop
    breakeven_enabled: bool = False
    breakeven_triggered: bool = False
    breakeven_stop_price: Optional[float] = None

    # Target hit tracking
    target_hit: bool = False
    target_hit_time: Optional[datetime] = None
    target_hit_price: Optional[float] = None

    # MFE / MAE — Maximum Favorable / Adverse Excursion
    # Tracked per-bar as the best/worst price achieved during the trade.
    # MFE: highest price (LONG) or lowest price (SELL) since entry — opportunity.
    # MAE: lowest price (LONG) or highest price (SELL) since entry — risk taken.
    max_favorable_excursion: Optional[float] = None
    max_adverse_excursion: Optional[float] = None
    mfe_bar_index: int = -1
    mae_bar_index: int = -1

    # Transaction cost tracking
    entry_cost: float = 0.0
    exit_cost: float = 0.0

    # Slippage audit (per-trade ledger)
    entry_slippage_pct: float = 0.0   # fraction (matches config slippage_pct)
    exit_slippage_pct: float = 0.0    # fraction
    total_slippage_pnl: float = 0.0   # currency: entry slip + sum(exit-lot slips)

    # Per-exit-lot P&L breakdown
    # Each entry: {"exit_price", "quantity", "slippage", "fixed_cost", "lot_pnl"}
    pnl_lots: List[Dict] = field(default_factory=list)

    # Set to True when quantity reconciliation fails
    corrupted: bool = False

    # True when entry occurred during the indicator warm-up period
    # (indicators not yet converged — unreliable signal)
    is_warmup: bool = False

    def __post_init__(self):
        if self.stop_loss is not None and isinstance(self.stop_loss, float) and math.isnan(self.stop_loss):
            raise ValueError(
                f"Trade stop_loss is NaN (entry_time={self.entry_time}, "
                f"entry_price={self.entry_price}, trade_type={self.trade_type.value}). "
                f"NaN stop loss never triggers -- check ATR/data quality."
            )
        if self.target is not None and isinstance(self.target, float) and math.isnan(self.target):
            raise ValueError(
                f"Trade target is NaN (entry_time={self.entry_time}, "
                f"entry_price={self.entry_price}, trade_type={self.trade_type.value}). "
                f"NaN target never triggers -- check ATR/data quality."
            )

    @staticmethod
    def generate_trade_id(session_short: str = "", seq: int = 0) -> str:
        if session_short and seq > 0:
            return f"{session_short}_{seq:04d}"
        return os.urandom(16).hex()[:12]

    @property
    def is_open(self) -> bool:
        return self.exit_time is None

    @property
    def total_costs(self) -> float:
        return self.entry_cost + self.exit_cost

    @property
    def remaining_quantity(self) -> int:
        exited = sum(pe.get("quantity", 0) for pe in self.partial_exits)
        return max(0, self.quantity - exited)

    # ------------------------------------------------------------------
    # Per-lot P&L computation
    # ------------------------------------------------------------------
    @staticmethod
    def compute_lot_pnl(entry_price, exit_price, qty, trade_type,
                        slippage_cost, fixed_cost):
        if trade_type == TradeType.SELL:
            gross = (entry_price - exit_price) * qty
        else:
            gross = (exit_price - entry_price) * qty
        return gross - slippage_cost - fixed_cost

    def close_partial(self, exit_price, quantity, exit_time, level,
                      slippage_cost=0.0, fixed_cost=0.0):
        lot_pnl = Trade.compute_lot_pnl(
            self.entry_price, exit_price, quantity, self.trade_type,
            slippage_cost, fixed_cost,
        )
        self.partial_exits.append({
            "level": level,
            "exit_time": exit_time,
            "exit_price": exit_price,
            "quantity": quantity,
        })
        self.pnl_lots.append({
            "exit_price": exit_price,
            "quantity": quantity,
            "slippage": slippage_cost,
            "fixed_cost": fixed_cost,
            "lot_pnl": lot_pnl,
        })
        return lot_pnl

    def record_final_exit(self, exit_price, quantity, slippage_cost=0.0,
                          fixed_cost=0.0):
        lot_pnl = Trade.compute_lot_pnl(
            self.entry_price, exit_price, quantity, self.trade_type,
            slippage_cost, fixed_cost,
        )
        self.pnl_lots.append({
            "exit_price": exit_price,
            "quantity": quantity,
            "slippage": slippage_cost,
            "fixed_cost": fixed_cost,
            "lot_pnl": lot_pnl,
        })
        return lot_pnl

    def validate_quantity_reconciliation(self) -> bool:
        exited = sum(pe.get("quantity", 0) for pe in self.partial_exits)
        if self.exit_price is not None:
            exited += self.remaining_quantity
        if exited != self.quantity:
            self.corrupted = True
            return False
        return True

    # ------------------------------------------------------------------
    # P&L properties
    # ------------------------------------------------------------------
    @property
    def pnl(self) -> float:
        if self.corrupted:
            return 0.0
        if self.pnl_lots:
            total = sum(lot.get("lot_pnl", 0.0) for lot in self.pnl_lots)
            total -= self.entry_cost
            return round(total, 2)

        return round(self._raw_pnl - self.total_costs, 2)

    @property
    def _raw_pnl(self) -> float:
        """PnL before transaction costs."""
        if self.partial_exits:
            total = 0.0
            exited_qty = 0
            for pe in self.partial_exits:
                qty = pe.get("quantity", 0)
                price = pe.get("exit_price", 0)
                if self.trade_type == TradeType.SELL:
                    total += (self.entry_price - price) * qty
                else:
                    total += (price - self.entry_price) * qty
                exited_qty += qty
            remaining = self.quantity - exited_qty
            if remaining > 0 and self.exit_price is not None:
                if self.trade_type == TradeType.SELL:
                    total += (self.entry_price - self.exit_price) * remaining
                else:
                    total += (self.exit_price - self.entry_price) * remaining
            return total
        if self.exit_price is None:
            return 0.0
        points = (self.entry_price - self.exit_price) if self.trade_type == TradeType.SELL else (self.exit_price - self.entry_price)
        return points * self.quantity

    @property
    def pnl_pct(self) -> float:
        total_invested = self.quantity * self.entry_price
        if total_invested == 0:
            return 0.0
        pnl_val = self.pnl
        return round((pnl_val / total_invested) * 100, 2)

    @property
    def mfe(self) -> Optional[float]:
        if self.max_favorable_excursion is None or self.entry_price is None:
            return None
        if self.trade_type == TradeType.BUY:
            return (self.max_favorable_excursion - self.entry_price) * self.quantity
        return (self.entry_price - self.max_favorable_excursion) * self.quantity

    @property
    def mae(self) -> Optional[float]:
        if self.max_adverse_excursion is None or self.entry_price is None:
            return None
        if self.trade_type == TradeType.BUY:
            return (self.max_adverse_excursion - self.entry_price) * self.quantity
        return (self.entry_price - self.max_adverse_excursion) * self.quantity

    @property
    def mfe_pct(self) -> Optional[float]:
        if self.mfe is None or self.entry_price <= 0:
            return None
        return round(self.mfe / (self.entry_price * self.quantity) * 100, 2)

    @property
    def mae_pct(self) -> Optional[float]:
        if self.mae is None or self.entry_price <= 0:
            return None
        return round(self.mae / (self.entry_price * self.quantity) * 100, 2)
