import logging

import pandas as pd

_analyzer_log = logging.getLogger(__name__)


def safe_div(numerator, denominator, default=0.0):
    return numerator / denominator if denominator != 0 else default


ZERO_TRADE_METRICS = {
    "initial_capital": 0.0,
    "ending_capital": 0.0,
    "total_pnl": 0.0,
    "total_trades": 0,
    "winning_trades": 0,
    "losing_trades": 0,
    "win_rate_pct": 0.0,
    "profit_factor": 0.0,
    "target_hit_rate_pct": 0.0,
    "target_hits": 0,
    "trailing_target_exits": 0,
    "trailing_stop_exits": 0,
    "partial_target_exits": 0,
    "breakeven_used": 0,
    "corrupted_trades": 0,
    "warmup_trades": 0,
    "warmup_trades_pct": 0.0,
    "warmup_trades_pnl": 0.0,
    "non_warmup_trades": 0,
    "non_warmup_win_rate_pct": 0.0,
    "non_warmup_pnl": 0.0,
    "avg_mfe": 0.0,
    "avg_mae": 0.0,
    "avg_mfe_pct": 0.0,
    "avg_mae_pct": 0.0,
}


class PerformanceAnalyzer:
    def analyze(self, trades, initial_capital=100000.0):
        closed = [t for t in trades if not t.is_open]
        corrupted = [t for t in closed if getattr(t, "corrupted", False)]
        clean = [t for t in closed if not getattr(t, "corrupted", False)]

        _analyzer_log.debug(
            "[analyzer] input | total=%d open=%d closed=%d corrupted=%d capital=%.2f",
            len(trades), len(trades) - len(closed), len(closed), len(corrupted),
            float(initial_capital),
        )
        if corrupted:
            _analyzer_log.warning(
                "[analyzer] %d corrupted trade(s) excluded from metrics", len(corrupted))

        total_trades = len(clean)
        if total_trades == 0:
            _analyzer_log.info(
                "[analyzer] zero clean trades | closed=%d corrupted=%d",
                len(closed), len(corrupted),
            )
            result = dict(ZERO_TRADE_METRICS)
            result["initial_capital"] = float(initial_capital)
            result["ending_capital"] = float(initial_capital)
            result["corrupted_trades"] = int(len(corrupted))
            return result

        total = sum(t.pnl for t in clean)
        wins = [t for t in clean if t.pnl > 0]
        losses = [t for t in clean if t.pnl <= 0]
        gp = sum(t.pnl for t in wins)
        gl = abs(sum(t.pnl for t in losses))
        _analyzer_log.debug(
            "[analyzer] closed=%d wins=%d losses=%d pnl=%.2f pf=%.2f",
            total_trades, len(wins), len(losses), float(total),
            safe_div(gp, gl, default=0.0),
        )

        target_hits = [t for t in clean if getattr(t, "target_hit", False)]
        target_hit_rate = safe_div(len(target_hits) * 100, total_trades)

        trailing_target_exits = [t for t in clean if t.reason == "Trailing target"]
        trailing_stop_exits = [t for t in clean if t.reason == "Trailing stop"]
        partial_target_exits = [t for t in clean if t.reason == "Partial targets"]
        breakeven_used = [t for t in clean if getattr(t, "breakeven_triggered", False)]

        warmup_trades = [t for t in clean if getattr(t, "is_warmup", False)]
        non_warmup_trades = [t for t in clean if not getattr(t, "is_warmup", False)]
        warmup_trade_count = len(warmup_trades)
        warmup_pnl = sum(t.pnl for t in warmup_trades)
        non_warmup_pnl = sum(t.pnl for t in non_warmup_trades)

        win_rate_non_warmup = safe_div(
            len([t for t in non_warmup_trades if t.pnl > 0]) * 100,
            len(non_warmup_trades)
        )

        warmup_pct = safe_div(warmup_trade_count * 100, total_trades)

        # MFE / MAE aggregate metrics
        mfe_vals = [t.mfe for t in clean if t.mfe is not None]
        mae_vals = [t.mae for t in clean if t.mae is not None]
        mfe_pct_vals = [t.mfe_pct for t in clean if t.mfe_pct is not None]
        mae_pct_vals = [t.mae_pct for t in clean if t.mae_pct is not None]

        _analyzer_log.debug(
            "[analyzer] exits breakdown | target=%d trailing_target=%d "
            "trailing_stop=%d partial=%d breakeven=%d warmup=%d/%d",
            len(target_hits), len(trailing_target_exits), len(trailing_stop_exits),
            len(partial_target_exits), len(breakeven_used), warmup_trade_count,
            total_trades,
        )

        return {
            "initial_capital": float(initial_capital),
            "ending_capital": float(initial_capital + total),
            "total_pnl": float(total),
            "total_trades": int(total_trades),
            "winning_trades": int(len(wins)),
            "losing_trades": int(len(losses)),
            "win_rate_pct": safe_div(len(wins) * 100, total_trades),
            "profit_factor": safe_div(gp, gl, default=0.0),
            "target_hit_rate_pct": target_hit_rate,
            "target_hits": int(len(target_hits)),
            "trailing_target_exits": int(len(trailing_target_exits)),
            "trailing_stop_exits": int(len(trailing_stop_exits)),
            "partial_target_exits": int(len(partial_target_exits)),
            "breakeven_used": int(len(breakeven_used)),
            "corrupted_trades": int(len(corrupted)),
            "warmup_trades": warmup_trade_count,
            "warmup_trades_pct": warmup_pct,
            "warmup_trades_pnl": warmup_pnl,
            "non_warmup_trades": int(len(non_warmup_trades)),
            "non_warmup_win_rate_pct": win_rate_non_warmup,
            "non_warmup_pnl": non_warmup_pnl,
            "avg_mfe": safe_div(sum(mfe_vals), len(mfe_vals)),
            "avg_mae": safe_div(sum(mae_vals), len(mae_vals)),
            "avg_mfe_pct": safe_div(sum(mfe_pct_vals), len(mfe_pct_vals)),
            "avg_mae_pct": safe_div(sum(mae_pct_vals), len(mae_pct_vals)),
        }

    def trades_to_dataframe(self, trades):
        cols = ["trade_id", "entry_time", "entry_price", "quantity", "trade_type", "exit_time",
                "exit_price", "pnl", "pnl_pct", "mfe", "mae", "mfe_pct", "mae_pct",
                "pattern", "reason",
                "breakeven_used", "trailing_stop_hit", "corrupted",
                "entry_slippage_pct", "exit_slippage_pct", "total_slippage_pnl"]
        if not trades:
            return pd.DataFrame(columns=cols)
        df = pd.DataFrame([{
            "trade_id": getattr(t, "trade_id", ""),
            "entry_time": t.entry_time,
            "entry_price": t.entry_price,
            "quantity": t.quantity,
            "trade_type": t.trade_type.value,
            "exit_time": t.exit_time,
            "exit_price": t.exit_price,
            "pnl": t.pnl,
            "pnl_pct": t.pnl_pct,
            "mfe": t.mfe,
            "mae": t.mae,
            "mfe_pct": t.mfe_pct,
            "mae_pct": t.mae_pct,
            "pattern": t.pattern,
            "reason": t.reason,
            "breakeven_used": getattr(t, "breakeven_triggered", False),
            "trailing_stop_hit": t.reason == "Trailing stop",
            "corrupted": getattr(t, "corrupted", False),
            "is_warmup": getattr(t, "is_warmup", False),
            "entry_slippage_pct": getattr(t, "entry_slippage_pct", 0.0),
            "exit_slippage_pct": getattr(t, "exit_slippage_pct", 0.0),
            "total_slippage_pnl": getattr(t, "total_slippage_pnl", 0.0),
        } for t in trades])

        for col in ["entry_time", "exit_time"]:
            if col in df.columns:
                ts = pd.to_datetime(df[col], errors="coerce")
                formatted = ts.dt.strftime("%Y-%m-%d %H:%M:%S")
                df[col] = formatted.where(ts.notna(), "").astype(object)
        if "exit_price" in df.columns:
            ep = pd.to_numeric(df["exit_price"], errors="coerce")
            df["exit_price"] = ep.astype(object).where(ep.notna(), "")
        return df
