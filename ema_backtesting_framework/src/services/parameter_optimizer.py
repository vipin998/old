import itertools
import json
import os
import pandas as pd
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError, CancelledError
from dataclasses import replace
from typing import Dict, List, Optional, Tuple

from src.models import BacktestConfig, TimeFrame
from .backtest_service import BacktestService
from .file_io import preload_worker_config_files
from .pandas_guard import validate_signals_dataframe, validate_no_nan, reset_state_for_run
from .performance_analyzer import PerformanceAnalyzer
from .session_manager import write_csv_with_metadata
from .worker_guard import (
    WorkerStatus, WorkerHeartbeat, WorkerHeartbeatMonitor,
    install_worker_excepthook, collect_worker_error_files,
    safe_future_result_verbose, ResultTracker,
)


class ParameterOptimizer:
    def __init__(self, repository, strategy_factory):
        self.repository = repository
        self.strategy_factory = strategy_factory
        self.analyzer = PerformanceAnalyzer()

    def optimize(self, base_config: BacktestConfig, param_ranges: Dict, export_dir: Optional[str] = None, max_workers: int = 4) -> pd.DataFrame:
        reset_state_for_run(base_config)

        """
        Optimize parameters by testing all combinations in the search space.

        Args:
            base_config: Base configuration with fixed parameters
            param_ranges: Dictionary of parameter ranges to test
                        e.g., {"ema_fast_period": [8, 9, 10], "min_slope_degrees": [25, 30, 35]}
            export_dir: Directory to save optimization results
            max_workers: Number of parallel workers for multithreading

        Returns:
            DataFrame with all parameter combinations and their results
        """
        if export_dir:
            os.makedirs(export_dir, exist_ok=True)
        worker_error_dir = os.path.join(export_dir or "exports", "worker_errors")
        os.makedirs(worker_error_dir, exist_ok=True)

        heartbeat_enabled = bool(getattr(base_config, "worker_heartbeat_enabled", True))
        heartbeat_timeout = float(getattr(base_config, "worker_heartbeat_timeout_sec", 30.0))
        completeness_check = bool(getattr(base_config, "worker_result_completeness_check", True))
        per_worker_error_log = bool(getattr(base_config, "worker_error_log_per_worker", True))
        future_timeout = float(getattr(base_config, "worker_future_timeout_sec", 0.0))
        if future_timeout <= 0:
            future_timeout = None

        # Preload shared config/template files into memory before spawning workers,
        # so concurrent workers never re-open (and contend on) the same files.
        if bool(getattr(base_config, "worker_file_preload", True)):
            retry_attempts = int(getattr(base_config, "windows_file_retry_attempts", 3))
            retry_backoff = int(getattr(base_config, "windows_file_retry_backoff_ms", 100))
            preload_worker_config_files(retry_attempts=retry_attempts, backoff_ms=retry_backoff)

        param_names = list(param_ranges.keys())
        param_values = list(param_ranges.values())
        all_combinations = list(itertools.product(*param_values))

        results = []
        results_lock = threading.Lock()
        total_combinations = len(all_combinations)

        tracker = ResultTracker()
        tracker.set_total(total_combinations)

        worker_id_generator = threading.Lock()
        _next_worker_id = [0]

        def _assign_worker_id():
            with worker_id_generator:
                wid = _next_worker_id[0]
                _next_worker_id[0] += 1
                return wid

        print(f"Starting parameter optimization with {total_combinations} combinations...")
        print(f"Using {max_workers} parallel workers")

        heartbeat_monitor = None
        if heartbeat_enabled:
            heartbeat_monitor = WorkerHeartbeatMonitor(
                worker_error_dir, timeout_sec=heartbeat_timeout, check_interval_sec=10.0
            )
            heartbeat_monitor.start()
            print(f"  [GUARD] Heartbeat monitor active (timeout={heartbeat_timeout}s)")

        stale_worker_ids_seen = set()
        timed_out_combinations = set()

        def _check_for_stale_workers():
            if heartbeat_monitor is None:
                return
            stale = heartbeat_monitor.stale_worker_ids()
            new_stale = set(stale) - stale_worker_ids_seen
            if new_stale:
                print(f"  [GUARD] Stale heartbeat detected for workers: {sorted(new_stale)}")
                for _ in new_stale:
                    tracker.record(WorkerStatus.WORKER_DIED)
                stale_worker_ids_seen.update(new_stale)

        def test_combination(index, combination):
            worker_id = _assign_worker_id()
            params = dict(zip(param_names, combination))

            if per_worker_error_log:
                install_worker_excepthook(worker_id, worker_error_dir)

            heartbeat = None
            if heartbeat_enabled:
                heartbeat = WorkerHeartbeat(worker_id, worker_error_dir, interval_sec=5.0)
                heartbeat.start()

            try:
                result_entry = self._test_single_combination(
                    index, combination, params, base_config, total_combinations
                )
                if index not in timed_out_combinations:
                    with results_lock:
                        results.append(result_entry)
                    status = WorkerStatus.ZERO_TRADES if result_entry.get("total_trades", 0) == 0 else WorkerStatus.SUCCESS
                    tracker.record(status)
                    return status
                else:
                    return WorkerStatus.TIMED_OUT
            except Exception:
                if index not in timed_out_combinations:
                    err_tb = traceback.format_exc()
                    entry = {
                        "combination_id": index + 1,
                        "params": str(params),
                        **params,
                        "total_pnl": 0,
                        "win_rate_pct": 0,
                        "total_trades": 0,
                        "timeframes_tested": 0,
                        "error": err_tb[-500:],
                    }
                    with results_lock:
                        results.append(entry)
                    tracker.record(WorkerStatus.WORKER_ERROR)
                    return WorkerStatus.WORKER_ERROR
                else:
                    return WorkerStatus.TIMED_OUT
            finally:
                if heartbeat is not None:
                    try:
                        heartbeat.stop()
                    except Exception:
                        pass

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(test_combination, i, combo): (i, combo)
                for i, combo in enumerate(all_combinations)
            }

            for future in as_completed(futures):
                combo_index, combination = futures[future]
                combo_id = combo_index + 1

                if combo_index in timed_out_combinations:
                    _check_for_stale_workers()
                    continue

                worker_result, outer_status, err_msg = safe_future_result_verbose(
                    future, timeout=future_timeout,
                    combo_id=combo_id, label="worker"
                )

                if outer_status == WorkerStatus.TIMED_OUT:
                    timed_out_combinations.add(combo_index)
                    params = dict(zip(param_names, combination))
                    entry = {
                        "combination_id": combo_id,
                        "params": str(params),
                        **params,
                        "total_pnl": 0,
                        "win_rate_pct": 0,
                        "total_trades": 0,
                        "timeframes_tested": 0,
                        "error": f"TIMED_OUT after {future_timeout}s",
                    }
                    with results_lock:
                        results.append(entry)
                    tracker.record(WorkerStatus.TIMED_OUT)
                elif outer_status == WorkerStatus.CANCELLED:
                    params = dict(zip(param_names, combination))
                    entry = {
                        "combination_id": combo_id,
                        "params": str(params),
                        **params,
                        "total_pnl": 0,
                        "win_rate_pct": 0,
                        "total_trades": 0,
                        "timeframes_tested": 0,
                        "error": "CANCELLED",
                    }
                    with results_lock:
                        results.append(entry)
                    tracker.record(WorkerStatus.CANCELLED)
                elif outer_status == WorkerStatus.WORKER_ERROR:
                    if future.done():
                        params = dict(zip(param_names, combination))
                        entry = {
                            "combination_id": combo_id,
                            "params": str(params),
                            **params,
                            "total_pnl": 0,
                            "win_rate_pct": 0,
                            "total_trades": 0,
                            "timeframes_tested": 0,
                            "error": (err_msg or "")[-500:],
                        }
                        with results_lock:
                            results.append(entry)
                    tracker.record(WorkerStatus.WORKER_ERROR)
                else:
                    inner_status = worker_result if isinstance(worker_result, str) else None
                    if inner_status == WorkerStatus.WORKER_ERROR:
                        pass
                    elif inner_status == WorkerStatus.ZERO_TRADES:
                        pass
                    else:
                        pass

                _check_for_stale_workers()

        if heartbeat_monitor is not None:
            heartbeat_monitor.stop()

        worker_errors = collect_worker_error_files(worker_error_dir)
        if worker_errors:
            print(f"\n  [GUARD] {len(worker_errors)} worker(s) logged unhandled exceptions:")
            for wid, err_text in sorted(worker_errors.items()):
                print(f"  --- Worker {wid} ---")
                for line in err_text.splitlines()[-20:]:
                    print(f"    {line}")

        if completeness_check:
            tracker.check_completeness(total_combinations)

        print(f"\n  [GUARD] Result summary: {tracker.summary()}")

        results_df = pd.DataFrame(results)

        if not results_df.empty:
            positive_pnl = results_df[results_df["total_pnl"] > 0]

            if not positive_pnl.empty:
                results_df = positive_pnl.sort_values(["total_pnl", "win_rate_pct"], ascending=[False, False])
                results_df = results_df.reset_index(drop=True)
            else:
                results_df = results_df.sort_values(["total_pnl", "win_rate_pct"], ascending=[False, False])
                results_df = results_df.reset_index(drop=True)

            if export_dir:
                use_metadata = bool(getattr(base_config, "session_metadata_in_csv", True))
                write_csv_with_metadata(
                    os.path.join(export_dir, "parameter_optimization_results.csv"),
                    results_df,
                    add_metadata=use_metadata,
                )

                best = results_df.iloc[0].to_dict()
                best_params = {k: v for k, v in best.items() if k in param_names}
                with open(os.path.join(export_dir, "best_parameters.json"), "w") as f:
                    json.dump(best_params, f, indent=2)

                print(f"\nOptimization complete. Results saved to {export_dir}")
                print(f"Best parameters: {best_params}")
                print(f"Best PnL: {best['total_pnl']:.2f}, WR: {best['win_rate_pct']:.2f}%")

        return results_df

    def _test_single_combination(self, index, combination, params, base_config, total):
        cfg = self._create_config_with_params(base_config, params)
        timeframes = cfg.selected_timeframes or [TimeFrame.M15]
        tf_results = []

        for tf in timeframes:
            try:
                tf_cfg = replace(cfg, timeframe=tf)
                data = self._get_data_for_timeframe(tf_cfg, tf)

                if data is not None and not data.empty:
                    strategy = self.strategy_factory.create(cfg.strategy_type)
                    signals = strategy.generate_signals(data, tf_cfg)
                    if getattr(tf_cfg, "pre_backtest_data_validation", True):
                        validate_signals_dataframe(signals)
                    validate_no_nan(signals, context=f"param-{tf.value}", config=tf_cfg)
                    trades, _ = BacktestService(strategy).run(data, tf_cfg)

                    metrics = self.analyzer.analyze(trades, cfg.initial_capital)
                    metrics.update({
                        "timeframe": tf.value,
                        "params": str(params),
                        **params
                    })
                    tf_results.append(metrics)
            except Exception as e:
                print(f"  Error on {tf.value}: {e}")

        if tf_results:
            total_pnl = sum(r["total_pnl"] for r in tf_results)
            avg_wr = sum(r["win_rate_pct"] for r in tf_results) / len(tf_results)
            total_trades = sum(r["total_trades"] for r in tf_results)
            non_inf = [r for r in tf_results if r["profit_factor"] not in (float("inf"), float("-inf"))]
            avg_pf = (sum(r["profit_factor"] for r in non_inf) / len(non_inf)
                      if non_inf else 0.0)

            print(f"[{index+1}/{total}] Aggregate PnL: {total_pnl:.2f}, Avg WR: {avg_wr:.2f}%, Trades: {total_trades}")
            return {
                "combination_id": index + 1,
                "params": str(params),
                "total_pnl": total_pnl,
                "win_rate_pct": avg_wr,
                "total_trades": total_trades,
                "profit_factor": avg_pf,
                "timeframes_tested": len(tf_results),
                **params
            }
        else:
            print(f"[{index+1}/{total}] No valid results")
            return {
                "combination_id": index + 1,
                "params": str(params),
                **params,
                "total_pnl": 0,
                "win_rate_pct": 0,
                "total_trades": 0,
                "timeframes_tested": 0,
            }

    def _create_config_with_params(self, base_config: BacktestConfig, params: Dict) -> BacktestConfig:
        """Create a new config with overridden parameters."""
        cfg = base_config
        for param_name, param_value in params.items():
            if hasattr(cfg, param_name):
                cfg = replace(cfg, **{param_name: param_value})
        return cfg

    def _get_data_for_timeframe(self, config: BacktestConfig, timeframe: TimeFrame):
        """Get data for a specific timeframe."""
        tf_name = timeframe.value

        # Fetch base data
        if tf_name in ["1min", "2min", "3min", "5min", "10min", "15min", "30min"]:
            base_1m = self.repository.fetch_intraday(config.start_date, config.end_date, 1)
            if base_1m is None or base_1m.empty:
                return None

            # Resample to target timeframe
            rule_map = {
                "1min": "1min", "2min": "2min", "3min": "3min",
                "5min": "5min", "10min": "10min", "15min": "15min", "30min": "30min"
            }
            return base_1m.set_index("datetime").resample(rule_map[tf_name], closed="right", label="right").agg({
                "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"
            }).dropna().reset_index()
        elif tf_name in ["1h", "4h"]:
            base_1h = self.repository.fetch_intraday(config.start_date, config.end_date, 60)
            if base_1h is None or base_1h.empty:
                return None

            rule_map = {"1h": "1h", "4h": "4h"}
            return base_1h.set_index("datetime").resample(rule_map[tf_name], closed="right", label="right").agg({
                "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"
            }).dropna().reset_index()
        elif tf_name == "1d":
            return self.repository.fetch_daily(config.start_date, config.end_date)

        return None

    def get_default_param_ranges(self) -> Dict:
        """Get default parameter ranges for optimization."""
        return {
            "ema_fast_period": [7, 8, 9, 10, 11],
            "ema_slow_period": [13, 15, 17, 19, 21],
            "min_slope_degrees": [20, 25, 30, 35, 40],
            "risk_reward_ratio": [1.5, 2.0, 2.5, 3.0],
            "atr_sl_mult": [0.8, 1.0, 1.2, 1.5],
            "atr_tp_mult": [0.8, 1.0, 1.2, 1.5, 2.0],
            "big_body_multiplier": [1.2, 1.5, 1.8, 2.0],
        }

    def get_quick_param_ranges(self) -> Dict:
        """Get quick parameter ranges for faster optimization."""
        return {
            "ema_fast_period": [8, 9, 10],
            "ema_slow_period": [15, 17, 19],
            "min_slope_degrees": [25, 30, 35],
            "risk_reward_ratio": [2.0, 2.5, 3.0],
        }
