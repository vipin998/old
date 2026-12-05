from dataclasses import replace
from typing import Dict, List, Tuple

import pandas as pd

from src.models import BacktestConfig, TimeFrame
from .backtest_service import BacktestService
from .performance_analyzer import PerformanceAnalyzer


class WinRateOptimizer:
    """Grid-search optimizer to try reaching a target win rate per timeframe."""

    def __init__(self, strategy_factory):
        self.strategy_factory = strategy_factory
        self.analyzer = PerformanceAnalyzer()

    def grid(self) -> List[Dict]:
        slopes = [30, 35, 40, 45, 50, 55]
        rrs = [0.4, 0.6, 0.8, 1.0, 1.2]
        confirm = [False, True]
        stagn_on = [False, True]
        stagn_n = [3, 4, 5, 6, 8]
        cool_on = [False, True]
        cool_n = [0, 1, 2, 3]

        out = []
        for s in slopes:
            for rr in rrs:
                for c in confirm:
                    for so in stagn_on:
                        for sn in stagn_n:
                            for co in cool_on:
                                for cn in cool_n:
                                    out.append({
                                        'min_slope_degrees': float(s),
                                        'risk_reward_ratio': float(rr),
                                        'confirm_next_bar': bool(c),
                                        'stagnation_exit_enabled': bool(so),
                                        'stagnation_bars': int(sn),
                                        'cooldown_enabled': bool(co),
                                        'cooldown_bars': int(cn),
                                    })
        return out

    def optimize_for_timeframe(self, data: pd.DataFrame, base: BacktestConfig, tf: TimeFrame) -> Tuple[BacktestConfig, Dict]:
        target = float(getattr(base, 'target_win_rate_pct', 80.0) or 80.0)
        min_trades = int(getattr(base, 'min_trades_for_target', 50) or 50)
        max_comb = int(getattr(base, 'max_param_combinations', 500) or 500)

        grid = self.grid()[:max_comb]
        strategy = self.strategy_factory.create(base.strategy_type)

        best_cfg = replace(base, timeframe=tf)
        best_metrics = {'win_rate_pct': -1.0, 'total_trades': 0, 'profit_factor': 0.0, 'total_pnl': 0.0}

        for p in grid:
            new_stagn = dict(base.stagnation_bars_by_tf)
            new_stagn[tf.value] = p['stagnation_bars']
            new_cool = dict(base.cooldown_bars_by_tf)
            new_cool[tf.value] = p['cooldown_bars']
            cfg = replace(base, timeframe=tf,
                min_slope_degrees=p['min_slope_degrees'],
                risk_reward_ratio=p['risk_reward_ratio'],
                confirm_next_bar=p['confirm_next_bar'],
                stagnation_exit_enabled=p['stagnation_exit_enabled'],
                cooldown_enabled=p['cooldown_enabled'],
                stagnation_bars_by_tf=new_stagn,
                cooldown_bars_by_tf=new_cool)

            trades, _ = BacktestService(strategy).run(data, cfg)
            m = self.analyzer.analyze(trades, cfg.initial_capital)
            wr = float(m.get('win_rate_pct', 0.0))
            tt = int(m.get('total_trades', 0))
            meets = (wr >= target) and (tt >= min_trades)

            if meets:
                if best_metrics.get('win_rate_pct', -1.0) < target or wr > best_metrics.get('win_rate_pct', -1.0):
                    best_cfg, best_metrics = cfg, m
                    best_metrics['_params'] = p
            else:
                if best_metrics.get('win_rate_pct', -1.0) < target:
                    # before hitting target, choose highest win-rate
                    if wr > best_metrics.get('win_rate_pct', -1.0):
                        best_cfg, best_metrics = cfg, m
                        best_metrics['_params'] = p

        return best_cfg, best_metrics
