import json
import glob
import os
import shutil
import time
from dataclasses import replace
from datetime import date, datetime, timedelta

import pandas as pd

from src.factories import DependencyContainer
from src.models import TimeFrame
from src.services import TimeframeOptimizer, run_negative_shift_ban, run_normalization_lookahead_check, \
    run_merge_asof_direction_audit, setup_pandas_strict_mode, validate_signals_dataframe, validate_no_nan, \
    validate_config, print_validation_summary, safe_div, RealClock, ReplayClock, \
    LiveFeedDriver, ReplayFeedDriver
from src.services.json_loader import ConfigError, validate_param_ranges
from src.services.session_manager import (
    init_session, build_output_dir,
    archive_old_sessions, print_session_info, write_csv_with_metadata
)
from src.stability_engine import StabilityEngineMixin, PF_CAP
from src.ui import InputHandler
from src.ui.input_handler import RR_PRESETS, apply_preset_feature_overrides


def _time_until_close(dt=None) -> float:
    from src.services.ist_timezone import time_until_close
    return time_until_close(dt)


# Minimum #1 finishes before the stable-winner skip optimization activates
# (see _run_all_presets). Overridable via LIVE_SKIP_MIN_FIRSTS.
STABLE_WINNER_MIN_FIRSTS = 15


def _stage_sets():
    return [
        ("stage1_15m", [TimeFrame.M15]),
        ("stage2_5m_15m", [TimeFrame.M5, TimeFrame.M15]),
        ("stage3_3m_5m_15m", [TimeFrame.M3, TimeFrame.M5, TimeFrame.M15]),
        ("stage4_2m_3m_5m_15m", [TimeFrame.M2, TimeFrame.M3, TimeFrame.M5, TimeFrame.M15]),
        ("stage5_1m_2m_3m_5m_15m", [TimeFrame.M1, TimeFrame.M2, TimeFrame.M3, TimeFrame.M5, TimeFrame.M15]),
    ]


class Application(StabilityEngineMixin):
    def __init__(self):
        self.container = DependencyContainer()
        self.input_handler = InputHandler()
        self._clock = RealClock()

    def _now(self):
        return self._clock.now()

    def _today(self):
        return self._clock.today()

    def _date_str(self, fmt="%Y%m%d"):
        return self._now().strftime(fmt)

    @staticmethod
    def _config_replay_date(config):
        raw = str(getattr(config, "replay_date", "") or "").strip()
        if not raw:
            return None
        try:
            from datetime import date
            return date.fromisoformat(raw)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _ticks_cover_replay_date(ticks_path: str, replay_date) -> bool:
        """True when the recorded tick feed contains ticks for ``replay_date``.

        Used to guard against reusing a ticks file recorded on a different
        day: building 1m bars from another day's feed silently yields zero
        session bars and an empty replay output set.
        """
        try:
            series = pd.read_csv(
                ticks_path, comment="#", usecols=["exchange_ts"]
            )["exchange_ts"]
            if series.empty:
                return False
            stamps = pd.to_datetime(series, errors="coerce").dropna()
            if stamps.empty:
                return False
            if stamps.dt.tz is not None:
                from src.services.ist_timezone import IST
                stamps = stamps.dt.tz_convert(IST)
            target = (
                replay_date
                if isinstance(replay_date, date)
                else pd.Timestamp(replay_date).date()
            )
            return bool((stamps.dt.date == target).any())
        except Exception:
            return False

    def _config_target_date(self, config, target_date=None):
        if target_date is not None:
            return target_date
        replay_date = self._config_replay_date(config) if config is not None else None
        if replay_date is not None and bool(getattr(config, "replay_enabled", False)):
            return replay_date
        return self._today()

    def run_replay_menu(self):
        """Menu entry for replaying the live pipeline on a past date."""
        print()
        print("=== Replay live pipeline (market closed) ===")
        print("  [1] Live feed backtest replay")
        print("  [2] Live scanner replay (paper only)")
        choice = input("Choose replay mode [1/2] default 1: ").strip() or "1"
        scanner = choice == "2"
        config = self.input_handler.collect_replay(scanner=scanner)
        if config is None:
            return
        replay_dates = self._replay_session_dates(config)
        if not replay_dates:
            print("  [REPLAY] No replay session date was configured.")
            return

        total = len(replay_dates)
        if total > 1:
            print()
            print("=" * 78)
            print(f"  MULTI-SESSION REPLAY: {total} session(s)")
            for index, day in enumerate(replay_dates, 1):
                print(f"    [{index}/{total}] {day.isoformat()}")
            print("=" * 78)

        warmup_days = max(0, int(getattr(config, "live_feed_warmup_days", 10) or 0))
        for index, day in enumerate(replay_dates, 1):
            day_config = replace(
                config,
                replay_date=day.isoformat(),
                replay_dates=[day.isoformat()],
                start_date=(day - timedelta(days=warmup_days)).isoformat(),
                end_date=day.isoformat(),
            )
            if total > 1:
                print()
                print(
                    f"  [REPLAY] Session {index}/{total}: {day.isoformat()} "
                    f"(warm-up from {day_config.start_date})"
                )
            if scanner:
                self.run_live_scanner_replay(day_config, execution_mode=True)
            else:
                self.run_live_feed_backtest(day_config)
        if total > 1:
            print()
            print(
                f"  [REPLAY] Multi-session queue finished "
                f"({total} session(s) requested)."
            )

    def _replay_session_dates(self, config):
        """Return the ordered session dates queued for this replay run."""
        dates = []
        seen = set()
        for raw in list(getattr(config, "replay_dates", None) or []):
            try:
                day = date.fromisoformat(str(raw))
            except (TypeError, ValueError):
                continue
            if day not in seen:
                seen.add(day)
                dates.append(day)
        if not dates:
            single = self._config_replay_date(config)
            if single is not None:
                dates = [single]
        return dates

    def _prepare_backtest(self, config, context: str) -> bool:
        """Run the exact same setup/guards used by historical backtesting.

        Every entry point (historical, live feed, live scanner, and replay)
        must go through this helper so no path silently skips the look-ahead
        and data-integrity checks.
        """
        setup_pandas_strict_mode(config)
        run_negative_shift_ban(config)
        run_normalization_lookahead_check(config)
        run_merge_asof_direction_audit(config)
        validation_result = validate_config(config)
        print_validation_summary(validation_result, context=context)
        return not validation_result.has_errors

    def run_timeframe_optimization(self):
        try:
            config = self.input_handler.collect()
        except ConfigError as e:
            print(f"\n  [CONFIG ERROR] {e}")
            print("  Aborting optimization. Fix the config/template file and retry.")
            return
        if not self._prepare_backtest(config, config.preset_label or "main config"):
            print("  ABORT: Config validation errors must be fixed before running.")
            return
        if (getattr(config, "live_feed_enabled", False)
                or str(getattr(config, "data_source", "")).lower() == "dhan_live_feed"):
            self.run_live_feed_backtest(config, _validated=True)
            return
        if getattr(config, "run_all_presets", False):
            if config.today_only:
                self._run_all_presets(config, live_mode=False)
            else:
                from datetime import date, timedelta
                start = date.fromisoformat(config.start_date)
                end = date.fromisoformat(config.end_date)
                cur = start
                while cur < end:
                    day_cfg = replace(config,
                        start_date=(cur - timedelta(days=5)).isoformat(),
                        end_date=cur.isoformat())
                    print(f"\n{'=' * 80}")
                    print(f"  PER-DAY MODE: {cur.isoformat()}  (warmup from {day_cfg.start_date})")
                    print(f"{'=' * 80}")
                    self._run_all_presets(day_cfg, live_mode=False, per_day_date=cur)
                    cur += timedelta(days=1)
            return

        plan = (getattr(config, "run_plan", "gradual") or "gradual").lower()
        if plan == "optimize":
            self._run_parameter_optimization(config)
            return

        repo = self.container.repository(config.data_source)
        optimizer = TimeframeOptimizer(repo, self.container.strategy_factory)

        if plan == "single":
            self._run_single(optimizer, config)
        else:
            self._run_gradual(optimizer, config)

    def _run_all_presets(self, base_config, live_mode: bool, per_day_date=None,
                         per_scan_side_effects: bool = True,
                         base_dir_override: str | None = None,
                         state_dir_override: str | None = None):
        setup_pandas_strict_mode(base_config)
        run_negative_shift_ban(base_config)
        run_normalization_lookahead_check(base_config)
        run_merge_asof_direction_audit(base_config)
        repo = self.container.repository(base_config.data_source)
        optimizer = TimeframeOptimizer(repo, self.container.strategy_factory)

        results = []
        open_positions_all = []  # collected across presets (live mode)

        if per_scan_side_effects:
            init_session()
            session_mode = str(getattr(base_config, "session_output_mode", "timestamped_dir") or "timestamped_dir")
            base_dir = build_output_dir(
                base="exports",
                session_output_mode=session_mode,
                live_mode=live_mode,
            )
            if per_day_date is not None:
                date_str = per_day_date.strftime('%Y%m%d')
                base_dir = os.path.join(base_dir, date_str)
            os.makedirs(base_dir, exist_ok=True)

            if bool(getattr(base_config, "auto_archive_old_sessions", True)):
                archive_old_sessions(
                    base="exports",
                    session_output_mode=session_mode,
                    clear_non_session_dirs=False,
                )

            print_session_info(base_dir)

            if getattr(base_config, "stability_state_isolation_test", True):
                self._run_stability_isolation_test(base_config)
        else:
            base_dir = base_dir_override or os.path.join(
                "exports", f"live_feed_{self._date_str()}"
            )
            os.makedirs(base_dir, exist_ok=True)

        state_dir = state_dir_override or base_dir

        # Optimization: if a stable winner exists with 2+ #1 finishes,
        # only run that preset + top 2 runners-up to save computation.
        # Reads/writes the PERSISTENT state dir so the history survives
        # across scans (in replay the per-scan base dir is recreated every
        # sweep and would never accumulate a winner history).
        # Disable via config stable_winner_skip_enabled=False or env
        # LIVE_SKIP_PRESETS_ENABLED=false (then every preset runs each scan).
        skip_enabled = bool(getattr(base_config, "stable_winner_skip_enabled", True))
        env_skip = os.getenv("LIVE_SKIP_PRESETS_ENABLED", None)
        if env_skip is not None and str(env_skip).strip() != "":
            skip_enabled = str(env_skip).strip().lower() in ("1", "true", "yes", "on")
        # Minimum #1 finishes before the skip optimization may freeze the day
        # on a stable winner. Raised from 2 to 5 so early zero-stat noise
        # can't lock the session onto a default winner. Env override:
        # LIVE_SKIP_MIN_FIRSTS.
        min_firsts = STABLE_WINNER_MIN_FIRSTS
        env_min = os.getenv("LIVE_SKIP_MIN_FIRSTS", None)
        if env_min is not None and str(env_min).strip() != "":
            try:
                min_firsts = max(1, int(str(env_min).strip()))
            except ValueError:
                pass
        skip_presets = set()
        stable_winner = self._get_stable_winner(state_dir)
        stable_key = ""
        if stable_winner and stable_winner.get("times_first", 0) >= min_firsts:
            stable_key = str(stable_winner.get("preset", ""))
            if stable_key not in RR_PRESETS or stable_key == "6":
                print(f"  [OPT] Ignoring saved stable winner preset {stable_key}: "
                      f"preset is no longer configured.")
                stable_key = ""
        if skip_enabled and stable_key:
            # Get top 2 from last comparison
            runners_up = self._get_runners_up(state_dir, exclude=stable_key, count=2)
            allowed = {stable_key} | runners_up
            skip_presets = {k for k in RR_PRESETS if k not in allowed and k != "6"}
            if skip_presets:
                # Winner-flip close resolution: presets that currently have
                # open positions in the execution ledger must keep being
                # re-run so their trades CSVs stay fresh and carried
                # positions can be closed by their own rules on a flip.
                ledger_open = self._ledger_open_presets(state_dir)
                keep = {k for k in skip_presets if str(k) in ledger_open}
                if keep:
                    skip_presets -= keep
                    print(f"  [OPT] Keeping {len(keep)} preset(s) with open "
                          f"execution-ledger positions for close resolution: "
                          f"{sorted(keep)}")
                print(f"  [OPT] Stable winner preset {stable_key} ({stable_winner.get('times_first',0)}x) "
                      f"- skipping {len(skip_presets)} presets, running {len(RR_PRESETS)-1-len(skip_presets)}")

        # Run the stable winner FIRST so its execution state can be written
        # as soon as its row completes (~3-5s after bar close) instead of
        # after the whole sweep (~30s). The post-sweep write at the end of
        # the live iteration overwrites this file with the final ranked
        # winner if it changed.
        preset_items = list(RR_PRESETS.items())
        if stable_key:
            preset_items.sort(key=lambda kv: 0 if kv[0] == stable_key else 1)

        for key, (label, desc, p_sl, p_tp, p_rr, p_use_atr, p_high_wr) in preset_items:
            if key == "6":
                continue  # skip Custom
            if key in skip_presets:
                continue  # skip non-essential presets for performance

            cfg = replace(base_config,
                use_atr_sl_tp=bool(p_use_atr),
                atr_sl_mult=float(p_sl),
                atr_tp_mult=float(p_tp),
                risk_reward_ratio=float(p_rr),
                high_winrate_mode=bool(p_high_wr))
            cfg = apply_preset_feature_overrides(cfg, key, live=live_mode)

            preset_result = validate_config(cfg)
            if preset_result.has_errors:
                print(f"  SKIP Preset [{key}] {label} -- config validation errors:")
                for e in preset_result.errors:
                    print(f"    X [{e.param}] {e.message}")
                continue

            safe_label = label.replace(' ', '_').replace('(', '').replace(')', '')
            for _ch in [':', '/', '\\', '*', '?', '"', '<', '>', '|']:
                safe_label = safe_label.replace(_ch, '-')
            tag = f"preset{key}_{safe_label}"
            export_dir = os.path.join(base_dir, tag if not live_mode else f"live_{self._date_str()}_{tag}")

            print()
            print("=" * 80)
            print(f"PRESET [{key}] {label}  ({desc})")
            print("=" * 80)

            try:
                summary_df, top10, trades_by_tf = optimizer.optimize(
                    cfg, export_dir=export_dir, export_signals=True, export_trades=True,
                )
            except Exception as e:
                print(f"  ERROR preset [{key}]: {e}")
                continue
            if live_mode or per_day_date is not None:
                self._filter_to_today(export_dir, trades_by_tf, target_date=per_day_date, config=cfg)
                summary_df = self._recompute_summary_after_today_filter(summary_df, trades_by_tf, cfg)
                top10 = self._rebuild_top10(trades_by_tf)

            if live_mode:
                # Collect any positions where entry has fired today but exit is
                # still pending - these are the "live coming" trades.
                preset_open = self._collect_open_positions(trades_by_tf,
                                                           preset_key=key,
                                                           preset_label=label,
                                                           export_dir=export_dir)
                if not preset_open.empty:
                    open_positions_all.append(preset_open)
            self._print_and_save(optimizer, export_dir, summary_df, top10, trades_by_tf, cfg)

            best = optimizer.best(summary_df, cfg)
            if best:
                best_tf = best.get("timeframe")
                closed_df = self._closed_trades_df(trades_by_tf, timeframe=best_tf)
                if closed_df.empty:
                    closed_df = self._closed_trades_df(trades_by_tf, timeframe=None)

                stability_metrics = self._compute_stability_metrics(closed_df)
                total_closed_pnl = self._safe_float(stability_metrics.get("total_closed_pnl", 0), 0.0)

                # All-timeframe stats for ranking/display. The best-tf summary
                # row can show 0 trades while the preset trades actively on
                # other timeframes (e.g. best_tf=10min with all activity on
                # 1min). Ranking on best-tf-only zeros degenerates the table
                # into all-zero tie-breaks and makes the comparison look dead
                # even when presets are trading. All-tf values keep the
                # snapshot ranking and the comparison table meaningful.
                all_tf_closed = self._closed_trades_df(trades_by_tf, timeframe=None)
                if not all_tf_closed.empty:
                    pnl_all = pd.to_numeric(all_tf_closed["pnl"], errors="coerce").fillna(0.0)
                    wins = float((pnl_all > 0).sum())
                    gross_win = float(pnl_all[pnl_all > 0].sum())
                    gross_loss = float(abs(pnl_all[pnl_all < 0].sum()))
                    all_tf_pnl = round(float(pnl_all.sum()), 4)
                    all_tf_trades_closed = int(len(pnl_all))
                    all_tf_wr = round(wins / max(all_tf_trades_closed, 1) * 100.0, 2)
                    all_tf_pf = min(gross_win / gross_loss, PF_CAP) if gross_loss > 0 else 0.0
                else:
                    all_tf_pnl = 0.0
                    all_tf_trades_closed = 0
                    all_tf_wr = 0.0
                    all_tf_pf = 0.0

                # Count open positions for this preset
                open_positions_count = 0
                if live_mode and not preset_open.empty:
                    open_positions_count = len(preset_open)

                results.append({
                    "preset": key,
                    "label": label,
                    "best_tf": best_tf,
                    "win_rate_pct": all_tf_wr,
                    "total_trades": all_tf_trades_closed + open_positions_count,
                    "total_pnl": all_tf_pnl,
                    "total_closed_pnl": total_closed_pnl,
                    "profit_factor": all_tf_pf,
                    "export_dir": export_dir,
                    "_stability_metrics": stability_metrics,
                    "_has_open_positions": open_positions_count > 0,
                })

                # Fast path for the live option bridge: publish the stable
                # winner's execution state as soon as its row completes, so
                # exits are visible seconds after bar close instead of after
                # the whole sweep (~30s with all presets enabled). The
                # post-sweep write at the end of the live iteration
                # overwrites this file with the final ranked winner.
                if (live_mode and not per_scan_side_effects
                        and stable_key and key == stable_key):
                    try:
                        day = per_day_date or self._today()
                        self._write_backtest_execution_state(
                            base_dir, day, config=cfg,
                            winner=results[-1], state_dir=state_dir,
                            partial=True,
                        )
                        print(f"  [EXEC STATE] Early write after preset "
                              f"[{key}] {label}")
                    except Exception as exc:
                        print(f"  [EXEC STATE] Early write failed for "
                              f"preset [{key}]: {exc}")

        if not results:
            print("No preset produced results.")
            return

        # 1) Snapshot ranking for THIS scan (volatile - flips each minute).
        snapshot_ranked = sorted(
            results,
            key=lambda r: (
                min(self._safe_float(r.get("profit_factor", 0)), PF_CAP),
                r.get("win_rate_pct", 0),
                r.get("total_pnl", 0),
                r.get("total_trades", 0),
            ),
            reverse=True,
        )

        snapshot_winner = snapshot_ranked[0] if snapshot_ranked else None
        snapshot_winner_key = str(snapshot_winner["preset"]) if snapshot_winner else None
        # Zero-stat tie-break wins must not count toward the stable-winner
        # tally: a preset that "wins" only because every preset has identical
        # all-zero stats would otherwise lock the day's preset selection.
        winner_closed_trades = (
            int(snapshot_winner.get("_stability_metrics", {}).get("closed_trades", 0) or 0)
            if snapshot_winner else 0
        )
        win_counts = self._update_preset_winner_history(
            state_dir, snapshot_winner_key, live_mode,
            winner_closed_trades=winner_closed_trades,
        )

        for r in snapshot_ranked:
            r["times_first"] = int(win_counts.get(str(r["preset"]), 0))

        compare_df = self._apply_stability_engine_to_results(
            snapshot_ranked,
            base_dir=state_dir,
            live_mode=live_mode,
        )

        ranked = compare_df.to_dict("records")

        timestamp = self._now().strftime("%Y%m%d_%H%M%S")
        compare_path = os.path.join(base_dir, f"preset_comparison_{timestamp}.csv")
        self._write_comparison_csv_with_boundaries(compare_path, compare_df)
        if state_dir != base_dir:
            # Replay / per-scan dirs: also keep the comparison in the
            # persistent state dir so the stable-winner skip logic can see
            # the scan history across sweeps.
            self._write_comparison_csv_with_boundaries(
                os.path.join(state_dir, f"preset_comparison_{timestamp}.csv"),
                compare_df,
            )

        print()
        print("=" * 80)
        sort_desc = (
            "PRESET COMPARISON - STABILITY ENGINE "
            "(sorted by status, positive_closed_pnl, smoothed_score, confidence, pf_20, expectancy_20, total_closed_pnl)"
        )
        print(sort_desc)
        print("=" * 80)
        print(compare_df.to_string(index=False))
        print()
        winner = ranked[0]
        tag = f" [stable: #1 in {winner['times_first']} scans]" if live_mode else ""
        print(f"WINNER{tag}: Preset [{winner['preset']}] {winner['label']} | "
              f"STATUS={winner.get('status', 'NA')} | "
              f"SCORE={float(winner.get('smoothed_score', 0)):.2f} | "
              f"SIZE={float(winner.get('size_multiplier', 0)):.2f}x | "
              f"TF={winner['best_tf']} | "
              f"PnL={float(winner.get('total_closed_pnl', 0)):.2f} | "
              f"WR20={float(winner.get('wr_20', 0)):.2f}% | "
              f"PF20={float(winner.get('pf_20', 0)):.2f} | "
              f"EXP20={float(winner.get('expectancy_20', 0)):.2f} | "
              f"DD={float(winner.get('current_dd', 0)):.2f} | "
              f"LossStreak={int(winner.get('loss_streak', 0))} | "
              f"Reason={winner.get('status_reason', '')}")
        if live_mode and snapshot_winner_key and str(winner['preset']) != snapshot_winner_key:
            sw = next((r for r in snapshot_ranked if str(r["preset"]) == snapshot_winner_key), None)
            if sw:
                print(f"  (this-scan snapshot winner was Preset [{sw['preset']}] {sw['label']} - "
                      f"ignored to keep selection stable)")
        print(f"Saved: {compare_path}")

        # Copy winner's signals CSV to date-level directory
        import shutil
        winner_export_dir = str(winner.get("export_dir", ""))
        winner_tf = str(winner.get("best_tf", ""))
        if per_scan_side_effects and winner_export_dir and winner_tf:
            src_sig = os.path.join(winner_export_dir, f"signals_{winner_tf}.csv")
            if os.path.isfile(src_sig):
                live_date_dir = os.path.join(base_dir, f"live_{self._date_str()}")
                os.makedirs(live_date_dir, exist_ok=True)
                dst_sig = os.path.join(live_date_dir, f"signals_{winner_tf}.csv")
                shutil.copy2(src_sig, dst_sig)
                print(f"Saved: {dst_sig}")

        # Consolidated "OPEN POSITIONS" table across all presets - the trades
        # whose entry fired today but whose exit is still pending.
        if live_mode:
            if open_positions_all:
                combined_open = pd.concat(open_positions_all, ignore_index=True)
                # Order open positions to match PRESET COMPARISON ranking
                # (times_first, profit_factor, win_rate_pct, total_trades,
                # total_pnl) so the row of the strongest preset surfaces
                # first, then by most-recent entry within the same preset.
                preset_rank = {str(r["preset"]): i for i, r in enumerate(ranked)}
                combined_open["_preset_rank"] = combined_open["preset"].astype(str).map(
                    lambda k: preset_rank.get(k, len(preset_rank))
                )
                combined_open = combined_open.sort_values(
                    ["_preset_rank", "entry_time"], ascending=[True, False]
                ).drop(columns=["_preset_rank"]).reset_index(drop=True)
                open_path = os.path.join(base_dir, "open_positions_all_presets.csv")
                use_metadata = bool(getattr(base_config, "session_metadata_in_csv", True))
                write_csv_with_metadata(open_path, combined_open, add_metadata=use_metadata)
                self._print_open_positions(combined_open,
                                           title="OPEN POSITIONS ACROSS ALL PRESETS "
                                                 "(ordered by PRESET COMPARISON rank: "
                                                 "times_first, negative_pnl, profit_factor, "
                                                 "win_rate_pct, total_pnl)")
                print(f"Saved: {open_path}")

                # Per-preset aggregate of OPEN POSITIONS, mark-to-market against
                # the current price. Mirrors the PRESET COMPARISON metric set so
                # the user can rank open exposure the same way.
                summary_open = self._summarize_open_positions_by_preset(
                    combined_open, win_counts, base_dir,
                    live_mode=per_scan_side_effects,
                )
                if not summary_open.empty:
                    summary_path = os.path.join(base_dir, "open_positions_preset_summary.csv")
                    use_metadata = bool(getattr(base_config, "session_metadata_in_csv", True))
                    write_csv_with_metadata(summary_path, summary_open, add_metadata=use_metadata)
                    print()
                    print("=" * 80)
                    print("OPEN POSITIONS - PRESET SUMMARY (mark-to-market @ current price; "
                          "sorted by times_first, negative_pnl, profit_factor, win_rate_pct, total_pnl; "
                          "SL and Target from preset logic)")
                    print("=" * 80)
                    print(summary_open.to_string(index=False))
                    print(f"Saved: {summary_path}")
            else:
                print()
                print("OPEN POSITIONS: none - all today's trades have exit "
                      "times (none pending).")

        # New table: scan ACTIVE presets for live trade signals
        if live_mode:
            self._print_active_signal_table(ranked, base_dir)

        # Generate execution state JSON for backtesting days
        if per_day_date is not None:
            self._write_backtest_execution_state(base_dir, per_day_date, base_config)
        elif not live_mode:
            self._write_backtest_execution_state(
                base_dir, self._execution_state_date(base_config), base_config
            )

    def _best_across_comparisons(self, base_dir):
        """Scan all preset_comparison CSVs and return the best winner dict."""
        import glob
        best_winner = None
        best_key = -float('inf')  # total closed pnl

        for cf in sorted(glob.glob(os.path.join(base_dir, "preset_comparison_*.csv")), reverse=True):
            try:
                df = pd.read_csv(cf, comment="#")
                active = df[df["status"].astype(str).str.upper() != "OFF"].copy()
                if active.empty:
                    continue
                pnl_col = "total_closed_pnl" if "total_closed_pnl" in active.columns else "total_pnl"
                active["_total_pnl"] = pd.to_numeric(active[pnl_col], errors="coerce").fillna(float("-inf"))
                active = active.sort_values("_total_pnl", ascending=False)
                row = active.iloc[0]
                pnl = float(row.get(pnl_col, 0))
                if pnl > best_key:
                    best_key = pnl
                    best_winner = row.to_dict()
            except Exception:
                continue
        return best_winner

    @staticmethod
    def _exec_state_clear_stale_open(path):
        """Clear phantom open_positions from an execution-state file while
        preserving the closed-position history (and all other fields).

        Returns True when the file was rewritten (stale opens removed), False
        when there was nothing to clear or the file is missing/unreadable.
        """
        if not path or not os.path.isfile(path):
            return False
        import json
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            return False
        if not isinstance(data, dict):
            return False
        if not data.get("open_positions"):
            return False
        data["open_positions"] = []
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, default=str)
        except Exception:
            return False
        return True

    def _write_backtest_execution_state(self, base_dir, day_date, config=None,
                                        winner=None, state_dir=None,
                                        partial: bool = False,
                                        skip_day: bool = False):
        """Write execution_state_{date}.json for the best run under base_dir.

        ``winner`` may be passed explicitly (single-preset / live-feed runs);
        otherwise the best ACTIVE preset is picked from preset_comparison CSVs.
        ``partial=True`` marks an EARLY write (stable-winner fast path): the
        bridge should react to exits in it but only enter positions from
        complete (final) writes.
        ``skip_day=True`` records a no-trade session (winner had negative PnL
        and replay_skip_negative_days is enabled): the state is written with
        zero positions and realized_pnl=0 so the day is visible as skipped.
        """
        import json

        allow_long = bool(getattr(config, "allow_long", True)) if config is not None else True
        allow_short = bool(getattr(config, "allow_short", True)) if config is not None else True

        # Stale-open filter (live mode only): a newly promoted winner brings
        # its whole-day simulation with it, so open positions whose entry
        # fired more than live_feed_open_max_age_minutes ago must NOT be
        # published to the bridge (it would buy hours-old signals at current
        # prices). Positions carried over from earlier writes are exempt -
        # they were published when fresh and stay until closed.
        open_age_cutoff = None
        if config is not None and not bool(getattr(config, "replay_enabled", False)):
            max_open_age = int(getattr(config, "live_feed_open_max_age_minutes", 0) or 0)
            if max_open_age > 0:
                open_age_cutoff = (
                    self._now().replace(tzinfo=None) - timedelta(minutes=max_open_age)
                )

        iso_date = day_date.isoformat()
        out_dir = state_dir or base_dir
        os.makedirs(out_dir, exist_ok=True)
        state_path = os.path.join(out_dir, f"execution_state_{iso_date}.json")

        if winner is None:
            winner = self._best_across_comparisons(base_dir)
        if winner is None:
            # No tradable winner this scan: keep the existing ledger untouched.
            # Positions published as open earlier stay open until an explicit
            # close appears (the option bridge squares them at EOD).
            print(f"  [EXEC STATE] No winner -- keeping existing execution state")
            return

        if skip_day:
            state = {
                "executed_signals": [],
                "open_positions": [],
                "closed_positions": [],
                "realized_pnl": 0.0,
                "win_count": 0,
                "loss_count": 0,
                "order_count": 0,
                "partial": bool(partial),
                "skipped_day": True,
                "skip_reason": "negative_winner_pnl",
                "signal_info": {
                    "smoothed_score": float(winner.get("smoothed_score", 0) or 0),
                    "profit_factor": float(winner.get("profit_factor", 0) or 0),
                    "total_pnl": float(winner.get("total_pnl", 0) or 0),
                    "preset": str(winner.get("preset", "")),
                    "label": str(winner.get("label", "")),
                    "best_tf": str(winner.get("best_tf", "")),
                },
            }
            try:
                with open(state_path, "w", encoding="utf-8") as f:
                    json.dump(state, f, indent=2)
                print(
                    f"  [EXEC STATE] No-trade day {iso_date}: winner preset "
                    f"{state['signal_info']['preset']} "
                    f"({state['signal_info']['label']}) pnl "
                    f"{state['signal_info']['total_pnl']:.2f} < 0 -> "
                    f"skipped, realized_pnl=0"
                )
            except Exception as e:
                print(f"  [EXEC STATE] Error writing skip state: {e}")
            return

        export_dir = str(winner.get("export_dir", ""))
        best_tf = str(winner.get("best_tf", ""))

        state = {
            "executed_signals": [],
            "open_positions": [],
            "closed_positions": [],
            "realized_pnl": 0.0,
            "win_count": 0,
            "loss_count": 0,
            "order_count": 0,
            "partial": bool(partial),
            "signal_info": {
                "smoothed_score": float(winner.get("smoothed_score", 0)),
                "profit_factor": float(winner.get("profit_factor", 0)),
                "total_pnl": float(winner.get("total_pnl", 0)),
                "preset": str(winner.get("preset", "")),
                "label": str(winner.get("label", "")),
                "best_tf": best_tf,
            },
        }

        def _csv_str(val):
            s = str(val) if pd.notna(val) else ""
            return "" if s.lower() in ("nan", "nat", "none") else s

        # Read winner's trades CSV
        trades_path = os.path.join(export_dir, f"trades_{best_tf}.csv")
        if os.path.isfile(trades_path):
            try:
                tdf = pd.read_csv(trades_path, comment="#")
                if not tdf.empty:
                    trade_count = 0
                    for _, t in tdf.iterrows():
                        direction = _csv_str(t.get("trade_type")).upper()
                        if direction == "BUY" and not allow_long:
                            continue
                        if direction == "SELL" and not allow_short:
                            continue

                        entry_price = float(t.get("entry_price", 0))
                        pnl = t.get("pnl")
                        realized = round(float(pnl), 2) if pd.notna(pnl) else 0.0
                        exit_time = _csv_str(t.get("exit_time"))
                        exit_price = float(t.get("exit_price", 0)) if pd.notna(t.get("exit_price")) else None

                        is_open = not exit_time or exit_time.strip() == ""

                        label = str(winner.get("label", ""))
                        best_tf = str(winner.get("best_tf", ""))

                        pos = {
                            "direction": direction,
                            "quantity": int(t.get("quantity", 1)),
                            "entry_price": entry_price,
                            "entry_time": _csv_str(t.get("entry_time")),
                            "pattern": _csv_str(t.get("pattern")),
                            "label": label,
                            "best_tf": best_tf,
                            "preset": str(winner.get("preset", "")),
                            "export_dir": export_dir,
                        }

                        if is_open:
                            if open_age_cutoff is not None:
                                # entry_time is IST; compare naive against the
                                # naive wall-clock cutoff.
                                ts_str = str(t.get("entry_time") or "").strip().split("+")[0]
                                try:
                                    entry_ts = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S")
                                except ValueError:
                                    entry_ts = None
                                if entry_ts is not None and entry_ts < open_age_cutoff:
                                    print(
                                        f"  [EXEC STATE] Skipping stale open "
                                        f"{entry_ts} [{label} {best_tf}] - older "
                                        f"than the live publish window"
                                    )
                                    continue
                            pos["stop_loss"] = None
                            pos["target"] = None
                            pos["unrealized_pnl"] = realized
                            pos["created_at"] = _csv_str(t.get("entry_time"))
                            state["open_positions"].append(pos)
                        else:
                            pos["exit_price"] = exit_price
                            pos["exit_time"] = exit_time
                            pos["exit_reason"] = _csv_str(t.get("reason"))
                            pos["realized_pnl"] = realized
                            pos["best_tf"] = best_tf
                            pos["preset"] = str(winner.get("preset", ""))
                            pos["export_dir"] = export_dir
                            state["closed_positions"].append(pos)

                            if realized > 0:
                                state["win_count"] += 1
                            else:
                                state["loss_count"] += 1
                            state["realized_pnl"] += realized

                        trade_count += 1

                    state["order_count"] = trade_count
            except Exception as e:
                print(f"  [EXEC STATE] Error reading trades: {e}")

        # Populate executed_signals from winner's signals CSV
        sig_path = os.path.join(export_dir, f"signals_{best_tf}.csv")
        if os.path.isfile(sig_path):
            try:
                sdf = pd.read_csv(sig_path, comment="#")
                if not sdf.empty and "signal" in sdf.columns:
                    sig_rows = sdf[sdf["signal"].astype(int) != 0]
                    for _, row in sig_rows.iterrows():
                        dt = _csv_str(row.get("datetime"))
                        # Same live publish window as open positions: signals
                        # fired long ago must not keep appearing in the file.
                        if open_age_cutoff is not None:
                            try:
                                sig_ts = datetime.strptime(
                                    dt.strip().split("+")[0], "%Y-%m-%d %H:%M:%S"
                                )
                            except ValueError:
                                sig_ts = None
                            if sig_ts is not None and sig_ts < open_age_cutoff:
                                continue
                        sig = int(row.get("signal", 0))
                        if sig > 0 and not allow_long:
                            continue
                        if sig < 0 and not allow_short:
                            continue
                        ep = row.get("entry_price", 0)
                        entry_price = float(ep) if pd.notna(ep) else 0.0
                        key = f"{dt}|{sig}|{entry_price}"
                        state["executed_signals"].append({
                            "key": key,
                            **state["signal_info"],
                        })
            except Exception as e:
                print(f"  [EXEC STATE] Error reading signals: {e}")

        # ---- Ledger carry-forward ----
        # The file is a persistent ledger for the option bridge, not a fresh
        # snapshot: positions published as open earlier stay open until an
        # explicit close shows up, so trades never vanish between scans when
        # the winner preset flips or the re-simulation changes.
        #
        # Replay runs are the exception: each replay session is a self-contained
        # backtest. Carrying the previous run's positions forward would merge
        # trades from different configs (and even different quantities/units)
        # into one ledger, producing a meaningless mixed realized_pnl — the
        # exact failure observed when comparing live vs replay ledgers. Replay
        # therefore always writes a fresh ledger.
        is_replay = bool(config is not None and getattr(config, "replay_enabled", False))
        prev = None
        if not is_replay and os.path.isfile(state_path):
            try:
                prev = json.load(open(state_path, encoding="utf-8"))
            except Exception:
                prev = None
        if isinstance(prev, dict):
            prev_open = [p for p in (prev.get("open_positions") or []) if isinstance(p, dict)]
            prev_closed = [c for c in (prev.get("closed_positions") or []) if isinstance(c, dict)]

            def _pos_key(p):
                return f"{p.get('entry_time', '')}|{p.get('entry_price', '')}"

            def _trade_id(p):
                """Logical trade identity that tolerates the small entry-price
                drift between re-simulations (a trade entered on a forming bar
                gets a provisional fill price that shifts once the bar
                finalizes). Same entry_time + preset + best_tf + direction =
                same trade, regardless of the exact price."""
                preset = str(p.get("preset") or "").strip()
                tf = str(p.get("best_tf") or "").strip()
                direction = str(p.get("direction") or "").strip()
                if preset and tf and direction:
                    return f"{p.get('entry_time', '')}|{preset}|{tf}|{direction}"
                return _pos_key(p)  # legacy positions without preset/tf info

            prev_open_by_trade = {}
            for p in prev_open:
                prev_open_by_trade.setdefault(_trade_id(p), p)
            prev_closed_by_trade = {}
            for c in prev_closed:
                prev_closed_by_trade.setdefault(_trade_id(c), c)

            # Price-drift normalization: fresh positions that represent the
            # same logical trade as an already-published position keep the
            # ORIGINAL entry price. The option bridge identities positions by
            # entry_time|entry_price, so this is what makes closes match and
            # stops the bridge from re-entering the same trade at a drifted
            # price (the duplicate-entry override problem).
            for pos_list in (state["open_positions"], state["closed_positions"]):
                for p in pos_list:
                    ref = prev_open_by_trade.get(_trade_id(p))
                    if ref is None:
                        ref = prev_closed_by_trade.get(_trade_id(p))
                    if ref is None:
                        continue
                    try:
                        drifted = abs(
                            float(p.get("entry_price", 0) or 0)
                            - float(ref.get("entry_price", 0) or 0)
                        ) >= 0.01
                    except (TypeError, ValueError):
                        drifted = False
                    if drifted:
                        p["entry_price"] = ref.get("entry_price")

            closed_keys = {_pos_key(c) for c in state["closed_positions"]}
            open_keys = {_pos_key(p) for p in state["open_positions"]}
            # Heal pre-drift-fix duplicates: a position still listed as open
            # whose logical trade already appears closed (under a drifted
            # price) is stale - drop it so the bridge can phantom-retire it.
            closed_trade_ids = {_trade_id(c) for c in prev_closed}
            carried = [p for p in prev_open
                       if _pos_key(p) not in closed_keys
                       and _pos_key(p) not in open_keys
                       and _trade_id(p) not in closed_trade_ids]

            # Winner-flip close resolution: when the stability engine promotes
            # a different preset/timeframe, positions carried over from the
            # previous winner must be closed by THEIR OWN rules (the same
            # max_target_template multi-TP / SL logic their preset sim used),
            # not left orphaned until EOD. Each carried position is checked
            # against its own preset's latest trades CSV; if that sim has now
            # closed the trade, the close is applied here and the new winner's
            # open positions simply continue the flow.
            still_open = []
            for p in carried:
                close_info = self._resolve_carried_close(
                    state_dir or out_dir, p)
                if close_info is None:
                    still_open.append(p)
                    continue
                state["closed_positions"].append({
                    "direction": p.get("direction", ""),
                    "quantity": p.get("quantity", 1),
                    "entry_price": p.get("entry_price"),
                    "entry_time": p.get("entry_time", ""),
                    "pattern": p.get("pattern", ""),
                    "label": p.get("label", ""),
                    "best_tf": p.get("best_tf", ""),
                    "preset": p.get("preset", ""),
                    "export_dir": p.get("export_dir", ""),
                    "exit_price": close_info["exit_price"],
                    "exit_time": close_info["exit_time"],
                    "exit_reason": close_info["exit_reason"],
                    "realized_pnl": close_info["realized_pnl"],
                })
                print(
                    f"  [EXEC STATE] Winner flip: closed carried position "
                    f"{_pos_key(p)} [{p.get('label')} {p.get('best_tf')}] "
                    f"by its own rules -> exit={close_info['exit_time']} "
                    f"reason={close_info['exit_reason']} "
                    f"pnl={close_info['realized_pnl']}"
                )
            carried = still_open

            state["open_positions"] = carried + state["open_positions"]

            seen_closed = {_pos_key(c) for c in state["closed_positions"]}
            state["closed_positions"] += [
                c for c in prev_closed if _pos_key(c) not in seen_closed
            ]

            # Recompute the summary over the merged ledger
            state["realized_pnl"] = 0.0
            state["win_count"] = 0
            state["loss_count"] = 0
            for c in state["closed_positions"]:
                try:
                    rp = float(c.get("realized_pnl"))
                except (TypeError, ValueError):
                    rp = 0.0
                state["realized_pnl"] += rp
                if rp > 0:
                    state["win_count"] += 1
                else:
                    state["loss_count"] += 1
            state["order_count"] = len(state["closed_positions"]) + len(state["open_positions"])

        state["realized_pnl"] = round(state["realized_pnl"], 2)

        # Keep signal_info consistent with the actual ledger: total_pnl must
        # reflect the realized pnl of the published positions, not the
        # winner's whole-day all-timeframe stat (which counts trades the
        # ledger never contained and showed stale values all day).
        if isinstance(state.get("signal_info"), dict):
            state["signal_info"]["total_pnl"] = state["realized_pnl"]
            for entry in state.get("executed_signals") or []:
                entry["total_pnl"] = state["realized_pnl"]

        with open(state_path, "w") as f:
            json.dump(state, f, indent=2, default=str)
        if state["closed_positions"] or state["open_positions"]:
            print(f"Saved: {state_path}")
        return state_path

    def _resolve_carried_close(self, session_dir, pos):
        """Check a carried-open position against its own preset/timeframe
        trades CSV (latest available iteration) and return the close info
        when that sim has now closed the trade, else None.

        The per-preset trades CSVs are produced by the same backtest engine
        that applies the configured exit rules (max_target_template multi-TP
        levels, dynamic targets, trailing/breakeven), so a close taken from
        here is exactly the exit the position's own rules dictate.
        """
        if not session_dir or not os.path.isdir(session_dir):
            return None
        preset = str(pos.get("preset") or "").strip()
        tf = str(pos.get("best_tf") or "").strip()
        entry_time = str(pos.get("entry_time") or "").strip()
        direction = str(pos.get("direction") or "").strip().upper()
        if not (preset and tf and entry_time):
            return None
        try:
            entry_price = float(pos.get("entry_price"))
        except (TypeError, ValueError):
            return None

        # Newest-first scan of every per-iteration preset dir for this
        # preset key. Later run dirs sort higher (run_HHMMSS[_N]).
        pattern = os.path.join(session_dir, "run_*", f"live_*preset{preset}_*")
        for d in sorted(glob.glob(pattern), reverse=True):
            path = os.path.join(d, f"trades_{tf}.csv")
            if not os.path.isfile(path):
                continue
            try:
                tdf = pd.read_csv(path, comment="#")
            except Exception:
                continue
            if tdf.empty:
                continue
            row = None
            for _, t in tdf.iterrows():
                if str(t.get("entry_time") or "").strip() != entry_time:
                    continue
                ttype = str(t.get("trade_type") or "").strip().upper()
                if direction and ttype and ttype != direction:
                    continue
                try:
                    ep = float(t.get("entry_price"))
                except (TypeError, ValueError):
                    continue
                # Generous tolerance: the sim's fill price drifts by a few
                # points between scans when a trade entered on a forming bar
                # (provisional close -> finalized close).
                if abs(ep - entry_price) > 2.0:
                    continue
                row = t
                break
            if row is None:
                # The trade is no longer simulated by this preset/tf (the
                # signal re-evaluated away). Without its own rules there is
                # nothing to close on - keep it open (EOD square-off).
                return None
            exit_time = str(row.get("exit_time") or "").strip()
            if not exit_time or exit_time.lower() in ("nan", "none", "nat"):
                return None  # still open in its own sim - carry forward
            pnl = row.get("pnl")
            try:
                realized = round(float(pnl), 2) if pd.notna(pnl) else 0.0
            except (TypeError, ValueError):
                realized = 0.0
            exit_price = row.get("exit_price")
            try:
                exit_price = float(exit_price) if pd.notna(exit_price) else None
            except (TypeError, ValueError):
                exit_price = None
            return {
                "exit_price": exit_price,
                "exit_time": exit_time,
                "exit_reason": str(row.get("reason") or "Preset rules"),
                "realized_pnl": realized,
            }
        return None

    def _ledger_open_presets(self, state_dir):
        """Preset keys that currently have open positions in the session's
        execution_state ledger. Used to keep those presets running when the
        stable-winner skip optimization would otherwise freeze their CSVs."""
        if not state_dir or not os.path.isdir(state_dir):
            return set()
        found = set()
        for sp in sorted(glob.glob(os.path.join(state_dir, "execution_state_*.json"))):
            try:
                with open(sp, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception:
                continue
            if not isinstance(data, dict):
                continue
            for p in data.get("open_positions") or []:
                key = str(p.get("preset") or "").strip()
                if key:
                    found.add(key)
        return found

    def _execution_state_date(self, config):
        replay_date = self._config_replay_date(config)
        if replay_date is not None and bool(getattr(config, "replay_enabled", False)):
            return replay_date
        raw = str(getattr(config, "end_date", "") or "").strip()
        try:
            return datetime.fromisoformat(raw).date()
        except ValueError:
            return self._today()

    def _single_execution_winner(self, export_dir, best, config):
        """Normalize a TimeframeOptimizer.best() row into execution-state shape."""
        best = best or {}
        return {
            "export_dir": export_dir,
            "best_tf": str(best.get("timeframe", "") or ""),
            "smoothed_score": self._safe_float(best.get("smoothed_score", 0), 0.0),
            "profit_factor": self._safe_float(best.get("profit_factor", 0), 0.0),
            "total_pnl": self._safe_float(best.get("total_pnl", 0), 0.0),
            "preset": str(getattr(config, "preset_key", "") or ""),
            "label": str(getattr(config, "preset_label", "") or ""),
        }

    def _summarize_open_positions_by_preset(self, open_df, win_counts, base_dir, live_mode=False):
        """Aggregate open positions by preset, computing mark-to-market
        performance metrics (total_trades, winning_trades, win_rate_pct,
        total_pnl, profit_factor, times_first) from the current_price-based
        unrealized_pnl. Tracks a separate winner history for open positions:
        on each scan, the preset with the best profit_factor, win_rate_pct,
        total_pnl gets times_first incremented, then sorting uses that count
        as the primary stability metric. Negative PnL presets are pushed below
        positive PnL presets within the same times_first tier."""
        if open_df is None or open_df.empty:
            return pd.DataFrame()

        rows = []
        for preset_key, group in open_df.groupby("preset"):
            # Ensure unrealized_pnl is numeric; treat missing/empty as 0
            pnl = pd.to_numeric(group["unrealized_pnl"], errors="coerce").fillna(0.0)
            total_trades = len(group)
            winning_trades = int((pnl > 0).sum())
            losing_trades = total_trades - winning_trades
            win_rate_pct = float((winning_trades / total_trades * 100.0) if total_trades > 0 else 0.0)
            total_pnl = float(pnl.sum())
            gp = float(pnl[pnl > 0].sum())
            gl = float(-pnl[pnl <= 0].sum())
            profit_factor = safe_div(gp, gl, default=PF_CAP if gp > 0 else 0.0)
            preset_label = group["preset_label"].iloc[0] if "preset_label" in group.columns else ""
            # Get SL and Target values from preset logic
            sl_val = 0.0
            target_val = 0.0
            if preset_key in RR_PRESETS:
                preset_config = RR_PRESETS[preset_key]
                sl_val = preset_config[2] if preset_config[2] is not None else 0.0
                target_val = preset_config[3] if preset_config[3] is not None else 0.0

            rows.append({
                "preset": preset_key,
                "preset_label": preset_label,
                "total_trades": total_trades,
                "winning_trades": winning_trades,
                "losing_trades": losing_trades,
                "win_rate_pct": win_rate_pct,
                "total_pnl": total_pnl,
                "profit_factor": profit_factor,
                "SL": sl_val,
                "Target": target_val,
            })

        if not rows:
            return pd.DataFrame()

        summary = pd.DataFrame(rows)

        # Determine the current-scan winner based on profit_factor, win_rate_pct, total_pnl
        # (in that priority order). This is the "live winner" for open positions.
        if not summary.empty:
            # Sort by the live metrics to find the winner
            sorted_by_metrics = summary.sort_values(
                ["profit_factor", "win_rate_pct", "total_pnl"],
                ascending=[False, False, False],
            )
            current_winner_key = str(sorted_by_metrics.iloc[0]["preset"])
        else:
            current_winner_key = None

        # Load/update separate winner history for open positions
        today = self._date_str()
        hist_path = os.path.join(base_dir, f"open_positions_winner_history_{today}.csv")
        open_win_counts = {}
        if os.path.isfile(hist_path):
            try:
                hdf = pd.read_csv(hist_path, comment="#")
                open_win_counts = {str(k): int(v) for k, v in zip(hdf["preset"], hdf["times_first"])}
            except Exception:
                open_win_counts = {}

        # Increment the winner count in live mode
        if live_mode and current_winner_key is not None:
            open_win_counts[current_winner_key] = open_win_counts.get(current_winner_key, 0) + 1
            out = pd.DataFrame(
                [{"preset": k, "times_first": v} for k, v in open_win_counts.items()]
            ).sort_values("times_first", ascending=False).reset_index(drop=True)
            write_csv_with_metadata(hist_path, out)

        # Attach times_first to summary
        summary["times_first"] = summary["preset"].astype(str).map(
            lambda k: int(open_win_counts.get(str(k), 0))
        )

        # Sort by times_first (stability primary), then push negative-PnL presets
        # below positive ones, then by profit/win-rate/pnl.
        # Always keep times_first as the dominant axis so stable winners stay on top.
        summary = summary.copy()
        summary["_negative_pnl"] = summary["total_pnl"].apply(lambda x: x < 0 if pd.notna(x) else True)
        summary = summary.sort_values(
            ["times_first", "_negative_pnl", "profit_factor", "win_rate_pct", "total_pnl"],
            ascending=[False, True, False, False, False],
        ).reset_index(drop=True)
        summary = summary.drop(columns=["_negative_pnl"])
        return summary

    def _update_preset_winner_history(self, base_dir, winner_key, live_mode,
                                      winner_closed_trades: int = 0):
        """Increment a CSV-backed tally of how many scans each preset has been
        ranked #1 today. Returns a dict {preset_key: times_first}. In non-live
        mode the history is not updated (single-shot run) but any existing
        history is still loaded so that the comparison output remains
        consistent across runs in the same day.

        ``winner_closed_trades`` gates the tally: a #1 finish only counts when
        the winning preset has at least one closed trade, so all-zero
        tie-break wins (every preset with identical empty stats) never
        accumulate a fake stable winner.
        """
        today = self._date_str()
        hist_path = os.path.join(base_dir, f"preset_winner_history_{today}.csv")
        counts = {}
        if os.path.isfile(hist_path):
            try:
                hdf = pd.read_csv(hist_path, comment="#")
                counts = {str(k): int(v) for k, v in zip(hdf["preset"], hdf["times_first"])}
            except Exception:
                counts = {}
        if live_mode and winner_key is not None and winner_closed_trades >= 1:
            counts[str(winner_key)] = counts.get(str(winner_key), 0) + 1
            out = pd.DataFrame(
                [{"preset": k, "times_first": v} for k, v in counts.items()]
            ).sort_values("times_first", ascending=False).reset_index(drop=True)
            write_csv_with_metadata(hist_path, out)
        return counts

    def _run_single(self, optimizer, config, export_dir: str | None = None,
                    state_dir: str | None = None, state_date=None):
        if export_dir is None:
            init_session()
            session_mode = str(getattr(config, "session_output_mode", "timestamped_dir") or "timestamped_dir")
            export_dir = build_output_dir(
                base="exports",
                session_output_mode=session_mode,
                subdir="single",
            )
            print_session_info(export_dir)
        else:
            os.makedirs(export_dir, exist_ok=True)
        summary_df, top10, trades_by_tf = optimizer.optimize(config, export_dir=export_dir, export_signals=True, export_trades=True)
        if getattr(config, "today_only", False):
            self._filter_to_today(export_dir, trades_by_tf, config=config)
            summary_df = self._recompute_summary_after_today_filter(summary_df, trades_by_tf, config)
            top10 = self._rebuild_top10(trades_by_tf)
        self._print_and_save(optimizer, export_dir, summary_df, top10, trades_by_tf, config)
        best = optimizer.best(summary_df, config)
        self._write_backtest_execution_state(
            export_dir,
            state_date or self._execution_state_date(config),
            config,
            winner=self._single_execution_winner(export_dir, best, config),
            state_dir=state_dir,
        )
        return summary_df, top10, trades_by_tf

    # ------------------------------------------------------------------
    # Live market feed backtesting (DhanHQ MarketFeed v2)
    # ------------------------------------------------------------------
    def run_live_feed_backtest(self, config, _validated: bool = False):
        from src.repositories import (
            LiveFeedClient, apply_live_feed_env_overrides,
        )
        from src.services import LiveBarBuilder, LiveBarStore
        from src.services.ist_timezone import is_trading_day, ist_today

        config = apply_live_feed_env_overrides(config)
        if not bool(getattr(config, "replay_enabled", False)):
            # Keep start_date aligned with the effective warm-up window so the
            # LIVE_FEED_WARMUP_DAYS env override (applied above) actually
            # controls the live warm-up fetch: in live mode warm_up() reads
            # cfg.start_date, not live_feed_warmup_days. Only extend -- a
            # user-provided start_date older than the window is preserved.
            warmup_days = max(0, int(getattr(config, "live_feed_warmup_days", 10) or 0))
            eff_start = (ist_today() - timedelta(days=warmup_days)).isoformat()
            if str(getattr(config, "start_date", "")) > eff_start:
                config = replace(config, start_date=eff_start)
                print(f"  [LIVE-FEED] warm-up window extended to {warmup_days} "
                      f"day(s) -> {eff_start}")
        if not _validated:
            if not self._prepare_backtest(config, config.preset_label or "live feed"):
                print("  ABORT: Config validation errors must be fixed before running.")
                return
        snapshot_mode = (
            str(getattr(config, "live_feed_mode", "incremental") or "incremental").lower()
            == "snapshot"
        )
        builder = None
        repo = None
        plan = (getattr(config, "run_plan", "gradual") or "gradual").lower()
        if plan == "optimize":
            print("  [LIVE-FEED] plan=optimize is not supported for live-fed backtests. "
                  "Use single/gradual and optimize after the session.")
            return

        if bool(getattr(config, "replay_enabled", False)):
            self._run_live_feed_replay(config)
            return

        cfg = replace(
            config,
            live_feed_enabled=True,
            data_source="dhan_live_feed",
            live_mode=True,
            today_only=not bool(getattr(config, "live_feed_include_warmup_trades", False)),
        )
        session_dir = os.path.join(
            "exports", f"live_feed_{ist_today().strftime('%Y%m%d')}"
        )
        os.makedirs(session_dir, exist_ok=True)
        self._cleanup_live_feed_runs(session_dir, cfg)

        logger = lambda message: self._live_feed_log(session_dir, message)
        self._live_feed_log(
            session_dir,
            f"session start | symbol={cfg.symbol} | mode={cfg.live_feed_mode} "
            f"| trigger={cfg.live_feed_trigger_tf} | run_until={cfg.live_feed_run_until} "
            f"| warmup_days={getattr(cfg, 'live_feed_warmup_days', '?')} "
            f"| warmup_from={getattr(cfg, 'start_date', '?')}",
        )

        store = LiveBarStore(session_dir, config=cfg, logger=logger)
        try:
            try:
                repo = self.container.repository(
                    "dhan_live_feed", config=cfg, live_feed_store=store
                )
            except Exception as exc:
                logger(f"cannot initialize Dhan data source: {exc}")
                return
            repo.configure(cfg)
            repo.warm_up(cfg)
            logger(
                f"warm-up ready | warmup_bars={store.warmup_bar_count()} "
                f"| live_bars={store.live_bar_count()}"
            )
            builder = LiveBarBuilder(
                cfg, store, reconcile_fn=repo.reconcile_bar, logger=logger
            )

            if not self._live_market_open(cfg):
                if not is_trading_day(ist_today(), getattr(cfg, "nse_holidays_path", None)):
                    logger("market is closed today (holiday/weekend); using snapshot mode")
                choice = self._prompt_live_feed_closed()
                if choice == "exit":
                    return
                if choice == "wait":
                    if not self._wait_for_live_feed_market_open(session_dir, cfg):
                        logger("wait interrupted; running snapshot on available REST data")
                        result = self._run_live_feed_iteration(cfg, repo, session_dir, 1)
                        self._append_live_feed_summary(session_dir, result, mode="snapshot")
                        return

            if not self._live_market_open(cfg):
                logger("market closed - running one-shot snapshot on latest REST data")
                result = self._run_live_feed_iteration(cfg, repo, session_dir, 1)
                self._append_live_feed_summary(session_dir, result, mode="snapshot")
                return

            try:
                client = LiveFeedClient(cfg, logger=logger)
            except Exception as exc:
                logger(f"cannot start live feed (check Dhan credentials): {exc}")
                return

            deadline = self._live_feed_deadline(cfg)
            if deadline is not None:
                logger(f"run deadline: {deadline.strftime('%Y-%m-%d %H:%M:%S')} IST")

            driver = LiveFeedDriver(
                client, builder, store, deadline=deadline, logger=logger
            )
            try:
                driver.start()
                logger(f"live feed started | feed_mode={client.feed_mode}")
            except Exception as exc:
                logger(f"cannot start live feed (check Dhan credentials): {exc}")
                driver.stop()
                return

            self._run_live_feed_session(
                cfg, repo, store, driver, session_dir, logger, snapshot_mode
            )

        finally:
            store.close()

    def _run_live_feed_session(self, cfg, repo, store, driver, session_dir,
                               logger, snapshot_mode: bool):
        """Shared session loop for live feed and historical replay.

        Both modes use this exact trigger/iteration/final-report logic. The
        driver only supplies feed bars, deadline state, and pacing.
        """
        trigger_minutes = self._live_tf_minutes(cfg.live_feed_trigger_tf)
        interval_sec = max(1, int(getattr(cfg, "live_feed_recompute_interval_sec", 60) or 60))
        trigger_mode = str(getattr(cfg, "live_feed_recompute_on", "bar_close") or "bar_close").lower()

        iteration = 0
        last_backtest_count = 0
        pending_trigger = False
        last_run_marker = driver.now_marker()

        try:
            while True:
                if driver.finished:
                    break
                fatal = driver.fatal_error
                if fatal:
                    logger(f"feed aborted: {fatal}")
                    break
                if driver.deadline_reached():
                    logger("run deadline reached")
                    break
                if not driver.running:
                    logger("feed client stopped unexpectedly")
                    break

                new_bars = driver.poll()

                if not snapshot_mode and new_bars:
                    if trigger_mode == "interval":
                        if driver.elapsed_seconds(last_run_marker) >= interval_sec:
                            pending_trigger = True
                    elif any(
                        self._is_live_trigger_bar(bar.get("datetime"), trigger_minutes, cfg)
                        for bar in new_bars
                    ):
                        pending_trigger = True

                if pending_trigger:
                    pending_trigger = False
                    iteration += 1
                    run_started = time.monotonic()
                    last_run_marker = driver.now_marker()
                    result = self._run_live_feed_iteration(cfg, repo, session_dir, iteration)
                    last_backtest_count = store.live_bar_count()
                    self._append_live_feed_summary(session_dir, result, mode="incremental")
                    elapsed = time.monotonic() - run_started
                    expected = trigger_minutes * 60 if trigger_mode == "bar_close" else interval_sec
                    if expected > 0 and elapsed > expected:
                        logger(
                            f"backtest took {elapsed:.1f}s, longer than trigger "
                            f"interval {expected:.1f}s - triggers were coalesced"
                        )

                driver.pace()
        except KeyboardInterrupt:
            logger("Ctrl+C received - stopping feed and preparing final report")
        finally:
            driver.stop()

        if repo is not None:
            if store.live_bar_count() > last_backtest_count or snapshot_mode or iteration == 0:
                iteration += 1
                result = self._run_live_feed_iteration(cfg, repo, session_dir, iteration)
                self._append_live_feed_summary(session_dir, result, mode="final")
        logger(
            f"session finished | warmup_bars={store.warmup_bar_count()} "
            f"| live_bars={store.live_bar_count()} | ticks={store.tick_count()}"
        )

    def _run_live_feed_replay(self, config):
        """Replay the live-feed backtest loop on a past session."""
        from src.repositories import DhanRepository, HistoricalReplayFeed
        from src.services import LiveBarStore
        from src.services.ist_timezone import is_trading_day

        replay_date = self._config_replay_date(config)
        if replay_date is None:
            print("  [REPLAY] replay_date is required (YYYY-MM-DD).")
            return
        if replay_date > self._today():
            print(f"  [REPLAY] replay_date {replay_date} is in the future.")
            return
        holidays_path = getattr(config, "nse_holidays_path", None)
        if not is_trading_day(replay_date, holidays_path):
            print(f"  [REPLAY] {replay_date} is not an NSE trading day.")
            return
        if (bool(getattr(config, "replay_force_paper", True))
                and (os.getenv("EXECUTION_MODE", "paper") or "paper").strip().lower() == "live"):
            print("  [REPLAY] Refusing to run with EXECUTION_MODE=live. Replay is paper-only.")
            return

        run_until = str(getattr(config, "live_feed_run_until", "market_close") or "").strip()
        end_time = getattr(config, "replay_end_time", "") or ""
        if not end_time and run_until not in ("", "market_close", "close", "manual", "ctrl+c", "ctrlc"):
            end_time = run_until

        clock = ReplayClock(
            replay_date,
            start_time=getattr(config, "replay_start_time", "09:15") or "09:15",
            speed=getattr(config, "replay_speed", 60.0),
            end_time=end_time or None,
        )
        self._clock = clock

        warmup_days = max(0, int(getattr(config, "live_feed_warmup_days", 10) or 0))
        from datetime import timedelta
        start_date = (replay_date - timedelta(days=warmup_days)).isoformat()
        root_dir = os.path.join("exports", f"replay_{replay_date.strftime('%Y%m%d')}")
        feed_dir = os.path.join(root_dir, "feed_backtest")
        os.makedirs(feed_dir, exist_ok=True)
        logger = lambda message: self._live_feed_log(feed_dir, message)

        cfg = replace(
            config,
            replay_enabled=True,
            replay_date=replay_date.isoformat(),
            replay_now=clock.now(),
            replay_session_dir=root_dir,
            data_source="dhan_live_feed",
            live_feed_enabled=True,
            live_mode=True,
            today_only=True,
            start_date=start_date,
            end_date=replay_date.isoformat(),
            replay_chunk_days=max(
                1, int(getattr(config, "replay_chunk_days", 1) or 1)
            ),
            # Replay data loads are small and must not be dropped silently when
            # a single request is slow; retry the chunk once before giving up.
            chunk_missing_policy="retry",
            chunk_retry_count=max(1, int(getattr(config, "chunk_retry_count", 1) or 1)),
            chunk_fetch_timeout_sec=max(
                90.0, float(getattr(config, "chunk_fetch_timeout_sec", 90.0) or 90.0)
            ),
        )
        if str(getattr(cfg, "replay_mode", "bars") or "bars").lower() == "ticks":
            # Tick replay = "backtest exactly like the live run did". Prefer
            # the exact bars/warm-up the live session persisted; they are the
            # ground truth the live backtest consumed.
            live_session_dir = os.path.join(
                "exports", f"live_feed_{replay_date.strftime('%Y%m%d')}"
            )
            if not str(getattr(cfg, "replay_warmup_file", "") or "").strip():
                candidate = os.path.join(live_session_dir, "warmup_1m.csv")
                if os.path.isfile(candidate):
                    cfg = replace(cfg, replay_warmup_file=candidate)
            if not str(getattr(cfg, "replay_bars_file", "") or "").strip():
                candidate = os.path.join(live_session_dir, "bars_1m.csv")
                if os.path.isfile(candidate):
                    cfg = replace(cfg, replay_bars_file=candidate)

            # The recorded tick feed must belong to THIS replay date. A ticks
            # path captured for another date (multi-session replays share one
            # config) silently builds the wrong day's bars: the session ends
            # with zero bars and produces no outputs at all. Resolve per date
            # and fall back to REST bars when no recorded live data exists.
            expected_ticks = os.path.join(
                live_session_dir, f"ticks_{replay_date.strftime('%Y%m%d')}.csv"
            )
            ticks_path = str(getattr(cfg, "replay_ticks_path", "") or "").strip()
            if not ticks_path:
                cfg = replace(cfg, replay_ticks_path=expected_ticks)
                ticks_path = expected_ticks
            ticks_ok = os.path.isfile(ticks_path) and (
                os.path.abspath(ticks_path) == os.path.abspath(expected_ticks)
                or self._ticks_cover_replay_date(ticks_path, replay_date)
            )
            bars_file = str(getattr(cfg, "replay_bars_file", "") or "").strip()
            bars_ok = bool(bars_file) and os.path.isfile(bars_file)
            if ticks_ok:
                if ticks_path != expected_ticks:
                    logger(f"tick replay using provided ticks file | path={ticks_path}")
            elif bars_ok:
                if ticks_path and ticks_path != expected_ticks:
                    logger(
                        f"tick replay: {ticks_path} does not cover "
                        f"{replay_date.isoformat()} - using the live session's "
                        f"bars ({bars_file}) instead"
                    )
            else:
                message = (
                    f"tick replay requested but no recorded live data exists "
                    f"for {replay_date.isoformat()} (expected {expected_ticks} "
                    f"or {os.path.join(live_session_dir, 'bars_1m.csv')}); "
                    f"falling back to REST bars"
                )
                logger(f"WARNING: {message}")
                print(f"  [REPLAY] {message}")
                cfg = replace(cfg, replay_mode="bars", replay_ticks_path="")
        self._cleanup_live_feed_runs(feed_dir, cfg)

        snapshot_mode = (
            str(getattr(cfg, "live_feed_mode", "incremental") or "incremental").lower()
            == "snapshot"
        )
        cadence_minutes = max(
            1, int(getattr(cfg, "live_feed_recompute_interval_sec", 60) or 60) // 60
        )
        if not snapshot_mode:
            from src.services.replay_clock import replay_session_bounds
            open_t, close_t = replay_session_bounds(replay_date)
            session_minutes = int(
                (datetime.combine(replay_date, close_t)
                 - datetime.combine(replay_date, open_t)).total_seconds() // 60
            )
            sweeps = max(1, (session_minutes + cadence_minutes - 1) // cadence_minutes)
            if bool(getattr(cfg, "run_all_presets", False)):
                logger(
                    f"ALL presets incremental replay: one full preset sweep every "
                    f"{cadence_minutes} simulated minute(s) (~{sweeps} sweeps today). "
                    f"For a faster full-day pass use snapshot mode."
                )

        logger(
            f"replay session start | date={replay_date} | mode={cfg.live_feed_mode} "
            f"| trigger={cfg.live_feed_trigger_tf} "
            f"| recompute={cfg.live_feed_recompute_on} ({cadence_minutes}m) "
            f"| speed={clock.speed} | end={clock.end_time}"
        )

        store = LiveBarStore(feed_dir, config=cfg, logger=logger)
        warmup_file = str(getattr(cfg, "replay_warmup_file", "") or "").strip()
        bars_file = str(getattr(cfg, "replay_bars_file", "") or "").strip()
        repo = None
        try:
            try:
                repo = self.container.repository(
                    "dhan_live_feed", config=cfg, live_feed_store=store
                )
                repo.configure(cfg)
                if warmup_file:
                    warm_df = pd.read_csv(warmup_file, comment="#")
                    if "datetime" not in warm_df.columns:
                        raise ValueError(
                            f"replay warm-up file is missing 'datetime': {warmup_file}"
                        )
                    warm_df["datetime"] = pd.to_datetime(warm_df["datetime"])
                    warm = repo.seed_warmup(warm_df, persist=True)
                    logger(
                        f"warm-up loaded from file | path={warmup_file} "
                        f"| bars={len(warm_df)}"
                    )
                else:
                    warm = repo.warm_up(cfg)
            except Exception as exc:
                message = f"cannot initialize replay repository: {exc}"
                logger(message)
                print(f"  [REPLAY] {message}")
                return
            warm_bars = store.warmup_bar_count()
            if warm is None or warm.empty or warm_bars == 0:
                logger(
                    "WARNING: no warm-up 1m bars available; replay will start "
                    "with cold indicators"
                )
                print("  [REPLAY] WARNING: no warm-up bars available -- "
                      "indicators start cold. Check Dhan connectivity/credentials "
                      "or reduce LIVE_FEED_WARMUP_DAYS.")
            logger(f"warm-up ready | warmup_bars={warm_bars}")

            replay_bars = None
            if bars_file:
                try:
                    replay_bars = pd.read_csv(bars_file, comment="#")
                    if "datetime" not in replay_bars.columns:
                        raise ValueError(
                            f"replay bars file is missing 'datetime': {bars_file}"
                        )
                    replay_bars["datetime"] = pd.to_datetime(replay_bars["datetime"])
                    logger(
                        f"replay bars loaded from file | path={bars_file} "
                        f"| bars={len(replay_bars)}"
                    )
                except Exception as exc:
                    # A corrupted/truncated bars file must not kill the whole
                    # replay: tick mode can rebuild the bars from the recorded
                    # tick feed, and bars mode can still fetch REST data.
                    message = (
                        f"cannot load replay bars file: {exc} - continuing "
                        f"without it (tick feed/REST fallback will supply bars)"
                    )
                    logger(f"WARNING: {message}")
                    print(f"  [REPLAY] {message}")
                    replay_bars = None

            feed = HistoricalReplayFeed(
                cfg, bars=replay_bars,
                historical_repo=DhanRepository(), logger=logger
            )
            driver = ReplayFeedDriver(feed, clock, store, logger=logger)
            driver.start()
            if feed.fatal_error:
                logger(feed.fatal_error)
                print(f"  [REPLAY] {feed.fatal_error}")
                return
            try:
                source_bars = feed.all_bars_df()
                if not source_bars.empty:
                    out = source_bars.copy()
                    out["datetime"] = pd.to_datetime(out["datetime"]).astype(str)
                    out.to_csv(os.path.join(feed_dir, "source_bars_1m.csv"), index=False)
            except Exception as exc:
                logger(f"source bar audit write failed: {exc}")

            if snapshot_mode:
                # Snapshot replay only needs the final state; do not pace it.
                clock.speed = 0.0
            plan = (getattr(cfg, "run_plan", "single") or "single").lower()
            if plan == "gradual" and not snapshot_mode:
                logger(
                    "plan=gradual runs the full five-stage backtest on every "
                    "trigger; use snapshot mode for a faster full-day pass"
                )

            feed_started = time.monotonic()
            self._run_live_feed_session(
                cfg, repo, store, driver, feed_dir, logger, snapshot_mode
            )
            elapsed = time.monotonic() - feed_started
            logger(
                f"replay session finished | wall_elapsed={elapsed:.1f}s "
                f"| warmup_bars={store.warmup_bar_count()} "
                f"| replay_bars={store.live_bar_count()}"
            )
        finally:
            try:
                store.close()
            except Exception:
                pass
            self._clock = RealClock()

    def _run_live_feed_iteration(self, config, repo, session_dir, iteration):
        if bool(getattr(config, "replay_enabled", False)):
            config = replace(config, replay_now=self._now())
            configure = getattr(repo, "configure", None)
            if callable(configure):
                configure(config)
        replay_date = self._config_replay_date(config) if bool(
            getattr(config, "replay_enabled", False)
        ) else None

        logger = lambda message: self._live_feed_log(session_dir, message)
        state_date = replay_date or self._today()
        stamp = self._now().strftime("%H%M%S")
        tag = "all_presets" if getattr(config, "run_all_presets", False) else (
            f"preset{getattr(config, 'preset_key', '1') or '1'}"
        )
        run_dir = os.path.join(session_dir, f"run_{stamp}_{tag}")
        if os.path.isdir(run_dir):
            run_dir = f"{run_dir}_{iteration}"
        os.makedirs(run_dir, exist_ok=True)

        optimizer = TimeframeOptimizer(repo, self.container.strategy_factory)
        logger(f"backtest #{iteration} start -> {run_dir}")
        started = time.monotonic()
        result = {
            "iteration": iteration,
            "run_dir": run_dir,
            "preset": "ALL" if getattr(config, "run_all_presets", False) else config.preset_key,
            "timeframe": "",
            "trades": 0,
            "pnl": 0.0,
            "error": "",
        }
        try:
            if getattr(config, "run_all_presets", False):
                self._run_all_presets(
                    config,
                    live_mode=True,
                    per_day_date=replay_date,
                    per_scan_side_effects=False,
                    base_dir_override=run_dir,
                    state_dir_override=session_dir,
                )
                import glob
                comparisons = sorted(
                    glob.glob(os.path.join(run_dir, "preset_comparison_*.csv")),
                    reverse=True,
                )
                if comparisons:
                    try:
                        compare_df = pd.read_csv(comparisons[0], comment="#")
                        if not compare_df.empty:
                            # Respect the stability engine's verdict loosely:
                            # only presets the engine did not switch OFF are
                            # executable, and among them pick the one with the
                            # highest CLOSED PnL ("Try every preset and pick
                            # best PnL"). Closed PnL is what actually gets
                            # booked into realized_pnl, so a preset with big
                            # open (unrealized) gains cannot displace a
                            # better closed-PnL one. Fall back to the
                            # score-ranked first row when every preset is OFF
                            # (the negative-day skip guard then applies).
                            if "status" in compare_df.columns:
                                active_df = compare_df[
                                    compare_df["status"].astype(str).str.upper() != "OFF"
                                ]
                                if not active_df.empty:
                                    active_df = active_df.copy()
                                    pnl_col = (
                                        "total_closed_pnl"
                                        if "total_closed_pnl" in active_df.columns
                                        else "total_pnl"
                                    )
                                    active_df["_pnl_rank"] = pd.to_numeric(
                                        active_df[pnl_col],
                                        errors="coerce",
                                    ).fillna(float("-inf"))
                                    compare_df = active_df.sort_values(
                                        "_pnl_rank", ascending=False
                                    )
                            winner = compare_df.iloc[0]
                            winner_pnl = float(winner.get("total_closed_pnl",
                                                         winner.get("total_pnl", 0)) or 0.0)
                            skip_negative = bool(
                                getattr(config, "replay_skip_negative_days", True)
                            )
                            if (skip_negative
                                    and bool(getattr(config, "replay_enabled", False))
                                    and winner_pnl < 0):
                                logger(
                                    f"winner preset {winner.get('preset')} "
                                    f"({winner.get('label')}) pnl {winner_pnl:.2f} "
                                    f"< 0 -> no-trade session"
                                )
                                self._write_backtest_execution_state(
                                    run_dir, state_date, config,
                                    winner=winner.to_dict(), state_dir=session_dir,
                                    skip_day=True,
                                )
                                result.update({
                                    "preset": str(winner.get("preset", "ALL")),
                                    "timeframe": str(winner.get("best_tf", "")),
                                    "trades": 0,
                                    "pnl": 0.0,
                                })
                            else:
                                result.update({
                                    "preset": str(winner.get("preset", "ALL")),
                                    "timeframe": str(winner.get("best_tf", "")),
                                    "trades": int(winner.get("total_trades", 0) or 0),
                                    "pnl": float(winner.get("total_closed_pnl",
                                                            winner.get("total_pnl", 0)) or 0.0),
                                })
                                self._write_backtest_execution_state(
                                    run_dir, state_date, config,
                                    winner=winner.to_dict(), state_dir=session_dir,
                                )
                    except Exception:
                        pass
            else:
                plan = (getattr(config, "run_plan", "single") or "single").lower()
                if plan == "gradual":
                    stage = self._run_gradual(
                        optimizer, config, base_export=run_dir,
                        state_dir=session_dir, state_date=state_date,
                    )
                    if not stage:
                        raise RuntimeError("gradual plan produced no stage results")
                    summary_df = stage["summary_df"]
                    trades_by_tf = stage["trades_by_tf"]
                    best = stage["best"] or {}
                    output_dir = stage["export_dir"]
                    output_cfg = stage["config"]
                else:
                    summary_df, top10, trades_by_tf = self._run_single(
                        optimizer, config, export_dir=run_dir,
                        state_dir=session_dir, state_date=state_date,
                    )
                    best = optimizer.best(summary_df, config) or {}
                    output_dir = run_dir
                    output_cfg = config
                result.update({
                    "timeframe": str(best.get("timeframe", "")),
                    "trades": int(best.get("total_trades", 0) or 0),
                    "pnl": float(best.get("total_pnl", 0) or 0.0),
                })
                if summary_df is not None and not summary_df.empty:
                    latest_df = self._build_latest_values(output_dir, output_cfg)
                    self._print_latest_values(latest_df)
                    open_df = self._collect_open_positions(trades_by_tf, export_dir=output_dir)
                    self._print_open_positions(
                        open_df, title="OPEN POSITIONS (entry today, exit pending)"
                    )
                    self._print_single_signal_monitor(
                        output_dir, output_cfg, summary_df, optimizer
                    )
            result["elapsed_sec"] = round(time.monotonic() - started, 2)
            logger(f"backtest #{iteration} done in {result['elapsed_sec']}s")
        except Exception as exc:
            result["error"] = str(exc)
            result["elapsed_sec"] = round(time.monotonic() - started, 2)
            logger(f"backtest #{iteration} failed: {exc}")
        return result

    def _live_feed_log(self, session_dir, message):
        timestamp = self._now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"  [LIVE-FEED] {message}")
        try:
            path = os.path.join(session_dir, "live_feed_run.log")
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(f"[{timestamp}] {message}\n")
        except Exception:
            pass

    def _append_live_feed_summary(self, session_dir, result, mode):
        row = pd.DataFrame([{
            "timestamp": self._now().strftime("%Y-%m-%d %H:%M:%S"),
            "mode": mode,
            "iteration": result.get("iteration", ""),
            "preset": result.get("preset", ""),
            "timeframe": result.get("timeframe", ""),
            "trades": result.get("trades", 0),
            "pnl": result.get("pnl", 0.0),
            "elapsed_sec": result.get("elapsed_sec", 0.0),
            "run_dir": result.get("run_dir", ""),
            "error": result.get("error", ""),
        }])
        path = os.path.join(session_dir, "live_feed_session_summary.csv")
        row.to_csv(path, mode="a", header=not os.path.isfile(path), index=False)
        if "replay_" in session_dir.replace("\\", "/"):
            replay_path = os.path.join(session_dir, "replay_session_summary.csv")
            row.to_csv(
                replay_path, mode="a",
                header=not os.path.isfile(replay_path), index=False,
            )

    def _cleanup_live_feed_runs(self, session_dir, config):
        keep = int(getattr(config, "live_feed_keep_last_runs", 10) or 0)
        if keep <= 0:
            return
        try:
            runs = sorted(
                entry for entry in os.listdir(session_dir)
                if entry.startswith("run_") and os.path.isdir(os.path.join(session_dir, entry))
            )
            for entry in runs[:-keep]:
                shutil.rmtree(os.path.join(session_dir, entry), ignore_errors=True)
        except Exception:
            pass

    @staticmethod
    def _live_tf_minutes(value):
        mapping = {
            "1min": 1, "2min": 2, "3min": 3, "5min": 5, "10min": 10,
            "15min": 15, "30min": 30, "1h": 60, "4h": 240, "1d": 1440,
        }
        try:
            return mapping[TimeFrame.from_user_input(str(value)).value]
        except Exception:
            return 1

    @staticmethod
    def _is_live_trigger_bar(bar_datetime, trigger_minutes: int, config) -> bool:
        if trigger_minutes <= 1:
            return True
        if bar_datetime is None:
            return False
        bar_end = pd.Timestamp(bar_datetime) + pd.Timedelta(minutes=1)
        open_time = datetime.strptime(
            str(getattr(config, "session_open_time", "09:15")), "%H:%M"
        ).time()
        session_open = bar_end.replace(
            hour=open_time.hour, minute=open_time.minute, second=0, microsecond=0
        )
        minutes = (bar_end - session_open).total_seconds() / 60.0
        return minutes > 0 and minutes % trigger_minutes == 0

    def _live_feed_deadline(self, config):
        from src.services.ist_timezone import (
            SESSION_CLOSE, get_special_session, ist_now, parse_session_time,
        )
        mode = str(getattr(config, "live_feed_run_until", "market_close") or "market_close").strip()
        if mode.lower() in ("manual", "ctrl+c", "ctrlc"):
            return None
        now = ist_now()
        if mode.lower() in ("market_close", "close"):
            session = get_special_session(now.date())
            close_time = session[1] if session is not None else SESSION_CLOSE
        else:
            close_time = parse_session_time(mode, "15:30")
        return now.replace(hour=close_time.hour, minute=close_time.minute,
                           second=0, microsecond=0)

    def _prompt_live_feed_closed(self):
        print()
        print("  [LIVE-FEED] Market is closed right now.")
        print("    [W] Wait for the next session open")
        print("    [S] Snapshot on latest available REST data")
        print("    [E] Exit")
        try:
            choice = input("  Choose [W/S/E] default S: ").strip().lower() or "s"
        except (EOFError, KeyboardInterrupt):
            return "snapshot"
        if choice in ("w", "wait"):
            return "wait"
        if choice in ("e", "exit"):
            return "exit"
        return "snapshot"

    @staticmethod
    def _live_market_open(config=None):
        from src.services.ist_timezone import is_market_open, is_trading_day, ist_today
        if not is_market_open():
            return False
        holidays_path = getattr(config, "nse_holidays_path", None) if config is not None else None
        return is_trading_day(ist_today(), holidays_path)

    def _wait_for_live_feed_market_open(self, session_dir, config=None):
        logger = lambda message: self._live_feed_log(session_dir, message)
        logger("waiting for the next market open (Ctrl+C to snapshot/exit)")
        last_log = time.monotonic()
        try:
            while not self._live_market_open(config):
                time.sleep(15)
                if time.monotonic() - last_log >= 300:
                    logger("still waiting for market open...")
                    last_log = time.monotonic()
            return True
        except KeyboardInterrupt:
            return False

    def _run_parameter_optimization(self, config):
        param_ranges = getattr(config, "param_ranges", {})
        try:
            validate_param_ranges(param_ranges, path="parameter ranges")
        except ConfigError as e:
            print(f"ABORT: {e}")
            return
        if not param_ranges:
            print("No parameter ranges specified for optimization")
            return

        optimizer = self.container.parameter_optimizer()
        init_session()
        session_mode = str(getattr(config, "session_output_mode", "timestamped_dir") or "timestamped_dir")
        export_dir = build_output_dir(
            base="exports",
            session_output_mode=session_mode,
            subdir="parameter_optimization",
        )
        print_session_info(export_dir)
        os.makedirs(export_dir, exist_ok=True)

        print()
        print("=" * 80)
        print("PARAMETER OPTIMIZATION")
        print("=" * 80)

        num_workers = getattr(config, "num_workers", 4)
        results_df = optimizer.optimize(config, param_ranges, export_dir=export_dir, max_workers=num_workers)

        if not results_df.empty:
            print()
            print("=" * 80)
            print("OPTIMIZATION RESULTS (Top 10)")
            print("=" * 80)
            cols_to_show = ["combination_id", "total_pnl", "win_rate_pct", "total_trades", "profit_factor"]
            cols_to_show = [c for c in cols_to_show if c in results_df.columns]
            param_cols = [c for c in results_df.columns if c in param_ranges.keys()]
            display_cols = cols_to_show + param_cols
            print(results_df[display_cols].head(10).to_string(index=False))

            best = results_df.iloc[0]
            print()
            print("BEST PARAMETERS:")
            for param in param_ranges.keys():
                if param in best:
                    print(f"  {param}: {best[param]}")
            print(f"  Total PnL: {best['total_pnl']:.2f}")
            print(f"  Win Rate: {best['win_rate_pct']:.2f}%")
            print(f"  Total Trades: {int(best['total_trades'])}")
            print()
            print(f"Results saved to: {export_dir}")
        else:
            print("No optimization results generated")

    def _run_gradual(self, optimizer, config, base_export: str | None = None,
                     state_dir: str | None = None, state_date=None):
        """Run the gradual stage plan.

        Historical backtesting lets this method create its own session
        directory. Replay passes ``base_export``/``state_dir`` so it can run
        the exact same stage logic under ``exports/replay_*/``.
        """
        if base_export is None:
            init_session()
            session_mode = str(getattr(config, "session_output_mode", "timestamped_dir") or "timestamped_dir")
            base_export = build_output_dir(
                base="exports",
                session_output_mode=session_mode,
                subdir="gradual",
            )
            print_session_info(base_export)
        os.makedirs(base_export, exist_ok=True)

        combined = []
        last_stage = None
        for stage_name, tfs in _stage_sets():
            cfg = replace(config, selected_timeframes=tfs)

            export_dir = os.path.join(base_export, stage_name)
            summary_df, top10, trades_by_tf = optimizer.optimize(cfg, export_dir=export_dir, export_signals=True, export_trades=True)

            best = optimizer.best(summary_df, cfg)
            if best:
                combined.append(
                    f"{stage_name}: best={best.get('timeframe')} win_rate={float(best.get('win_rate_pct', 0)):.2f}% trades={int(best.get('total_trades', 0))}"
                )
            else:
                combined.append(f"{stage_name}: best=NA")

            if getattr(cfg, "today_only", False):
                self._filter_to_today(export_dir, trades_by_tf, config=cfg)
                summary_df = self._recompute_summary_after_today_filter(summary_df, trades_by_tf, cfg)
                top10 = self._rebuild_top10(trades_by_tf)
                best = optimizer.best(summary_df, cfg)

            print() 
            print("=" * 80)
            print(f"GRADUAL RUN: {stage_name} | TFs: {','.join([x.value for x in tfs])}")
            print("=" * 80)
            self._print_and_save(optimizer, export_dir, summary_df, top10, trades_by_tf, cfg)
            self._write_backtest_execution_state(
                export_dir,
                state_date or self._execution_state_date(cfg),
                cfg,
                winner=self._single_execution_winner(export_dir, best, cfg),
                state_dir=state_dir,
            )
            last_stage = {
                "stage": stage_name,
                "export_dir": export_dir,
                "config": cfg,
                "summary_df": summary_df,
                "top10": top10,
                "trades_by_tf": trades_by_tf,
                "best": best or {},
            }

        combined_path = os.path.join(base_export, "gradual_plan_summary.txt")
        with open(combined_path, "w", encoding="utf-8") as f:
            f.write("\n".join(combined))
        print() 
        print(f"Saved gradual plan summary: {combined_path}")
        return last_stage

    def _print_and_save(self, optimizer, export_dir, summary_df, top10, trades_by_tf, config):
        os.makedirs(export_dir, exist_ok=True)
        use_metadata = bool(getattr(config, "session_metadata_in_csv", True))
        write_csv_with_metadata(
            os.path.join(export_dir, "timeframe_optimization.csv"),
            summary_df, add_metadata=use_metadata,
        )

        print("=== Timeframe Optimization Summary ==="
              " (sorted by rankable, positive_pnl, win_rate_pct, total_pnl)")
        cols = ["timeframe","candles","buy_signals","sell_signals","total_signals","total_trades","winning_trades","losing_trades","win_rate_pct","total_pnl","profit_factor","rankable","error"]
        cols = [c for c in cols if c in summary_df.columns]
        print(summary_df[cols].to_string(index=False))

        mode = (config.evaluation_mode or "both").lower()
        if mode != "signals":
            print() 
            print("=== Trades Per Timeframe ===")
            order = [t.value for t in (config.selected_timeframes or config.timeframe.optimizer_set())]
            for tf in order:
                print() 
                print(f"--- {tf} ---")
                tdf = trades_by_tf.get(tf)
                if tdf is None or tdf.empty:
                    print("No trades")
                else:
                    cols2 = ["timeframe"] + [c for c in tdf.columns if c != "timeframe"]
                    print(tdf[cols2].to_string(index=False))

            top10_path = os.path.join(export_dir, "top10_trades_all_timeframes.csv")
            write_csv_with_metadata(top10_path, top10, add_metadata=use_metadata)
            print() 
            print(f"Saved: {top10_path}")

        best = optimizer.best(summary_df, config)
        if best:
            msg = (
                f"Best timeframe: {best.get('timeframe')} | win_rate={float(best.get('win_rate_pct', 0)):.2f}% | "
                f"trades={int(best.get('total_trades', 0))} | pnl={float(best.get('total_pnl', 0)):.2f}"
            )
            if getattr(config, "high_winrate_mode", False):
                msg += f" | target_wr={float(getattr(config,'target_win_rate_pct',80.0)):.0f}%"
            with open(os.path.join(export_dir, "best_timeframe.txt"), "w", encoding="utf-8") as f:
                f.write(msg)
            print() 
            print(msg)

    def _live_single_iteration(self, config, export_dir, iteration):
        repo = self.container.repository(config.data_source)
        optimizer = TimeframeOptimizer(repo, self.container.strategy_factory)
        summary_df, top10, trades_by_tf = optimizer.optimize(
            config, export_dir=export_dir, export_signals=True, export_trades=True,
        )
        if summary_df is not None and not summary_df.empty:
            self._filter_to_today(export_dir, trades_by_tf, config=config)
            summary_df = self._recompute_summary_after_today_filter(summary_df, trades_by_tf, config)
            top10 = self._rebuild_top10(trades_by_tf)
            self._print_live_table(summary_df, config, iteration)
            latest_df = self._build_latest_values(export_dir, config)
            self._print_latest_values(latest_df)
            open_df = self._collect_open_positions(trades_by_tf, export_dir=export_dir)
            self._print_open_positions(open_df,
                                       title="OPEN POSITIONS (entry today, exit pending)")
            self._print_and_save(optimizer, export_dir, summary_df, top10, trades_by_tf, config)
            self._export_live_params(export_dir, config, summary_df)
            self._print_single_signal_monitor(export_dir, config, summary_df, optimizer)

    def run_live_scanner_replay(self, config, execution_mode: bool = False):
        """Run the live scanner loop on a historical date (paper only)."""
        from src.repositories.live_feed_repository import apply_live_feed_env_overrides
        from src.services.ist_timezone import is_trading_day
        from datetime import timedelta

        config = apply_live_feed_env_overrides(config)
        if not self._prepare_backtest(config, "scanner replay"):
            print("  ABORT: Config validation errors must be fixed before running.")
            return
        replay_date = self._config_replay_date(config)
        if replay_date is None:
            print("  [REPLAY] replay_date is required (YYYY-MM-DD).")
            return
        if replay_date > self._today():
            print(f"  [REPLAY] replay_date {replay_date} is in the future.")
            return
        holidays_path = getattr(config, "nse_holidays_path", None)
        if not is_trading_day(replay_date, holidays_path):
            print(f"  [REPLAY] {replay_date} is not an NSE trading day.")
            return
        if (bool(getattr(config, "replay_force_paper", True))
                and (os.getenv("EXECUTION_MODE", "paper") or "paper").strip().lower() == "live"):
            print("  [REPLAY] Refusing to run with EXECUTION_MODE=live. Replay is paper-only.")
            return

        run_until = str(getattr(config, "live_feed_run_until", "market_close") or "").strip()
        end_time = getattr(config, "replay_end_time", "") or ""
        if not end_time and run_until not in ("", "market_close", "close", "manual", "ctrl+c", "ctrlc"):
            end_time = run_until

        clock = ReplayClock(
            replay_date,
            start_time=getattr(config, "replay_start_time", "09:15") or "09:15",
            speed=getattr(config, "replay_speed", 60.0),
            end_time=end_time or None,
        )
        self._clock = clock

        warmup_days = max(0, int(getattr(config, "live_feed_warmup_days", 10) or 0))
        start_date = (replay_date - timedelta(days=warmup_days)).isoformat()
        root_dir = os.path.join("exports", f"replay_{replay_date.strftime('%Y%m%d')}")
        scanner_dir = os.path.join(root_dir, "scanner")
        os.makedirs(scanner_dir, exist_ok=True)

        cfg = replace(
            config,
            replay_enabled=True,
            replay_date=replay_date.isoformat(),
            replay_now=clock.now(),
            replay_session_dir=root_dir,
            data_source="dhan_replay",
            live_mode=True,
            today_only=True,
            selected_timeframes=list(TimeFrame.optimizer_set()),
            start_date=start_date,
            end_date=replay_date.isoformat(),
            replay_chunk_days=max(
                1, int(getattr(config, "replay_chunk_days", 1) or 1)
            ),
            chunk_missing_policy="retry",
            chunk_retry_count=max(1, int(getattr(config, "chunk_retry_count", 1) or 1)),
            chunk_fetch_timeout_sec=max(
                90.0, float(getattr(config, "chunk_fetch_timeout_sec", 90.0) or 90.0)
            ),
        )
        logger = lambda message: self._live_feed_log(root_dir, message)
        logger(
            f"scanner replay start | date={replay_date} | speed={clock.speed} "
            f"| step={cfg.replay_step_minutes}m | executor={'paper' if execution_mode else 'off'}"
        )
        if bool(getattr(cfg, "run_all_presets", False)):
            logger(
                "ALL presets selected: every scan runs all presets. "
                "Use a single preset or a larger scan step for a faster replay."
            )

        repo = self.container.repository("dhan_replay", config=cfg)
        repo.configure(cfg)

        # Preflight the full replay range once. This fails fast with the real
        # Dhan error (auth/plan/network) instead of repeating it on every scan,
        # and it primes the as-of cache used by the loop below.
        try:
            probe_cfg = replace(cfg, replay_now=clock.deadline)
            probe = repo.fetch_intraday(
                str(cfg.start_date), str(cfg.end_date), 1, config=probe_cfg
            )
        except Exception as exc:
            message = f"ABORT: replay data fetch failed: {exc}"
            logger(message)
            print(f"  [REPLAY] {message}")
            self._clock = RealClock()
            return
        if probe is None or probe.empty:
            message = (
                f"ABORT: no 1m bars for {cfg.start_date} -> {cfg.end_date}. "
                "Check Dhan credentials/Data APIs plan and the replay date."
            )
            logger(message)
            print(f"  [REPLAY] {message}")
            self._clock = RealClock()
            return

        executor = None
        if execution_mode:
            from src.services import TradeExecutor
            executor = TradeExecutor(
                repo,
                config=cfg,
                state_dir=os.path.join(root_dir, "execution_state"),
            )
            print("  [REPLAY] Scanner execution is PAPER only.")
        else:
            print("  [REPLAY] Scanner is running in scan-only mode.")

        step = max(1, int(getattr(cfg, "replay_step_minutes", 1) or 1))
        iteration = 0
        try:
            while clock.now() < clock.deadline:
                iteration += 1
                current = replace(cfg, replay_now=clock.now())
                repo.configure(current)
                export_dir = os.path.join(
                    scanner_dir, f"scan_{clock.now().strftime('%H%M')}"
                )
                os.makedirs(export_dir, exist_ok=True)
                logger(
                    f"scan #{iteration} @ {clock.now().strftime('%Y-%m-%d %H:%M:%S')} "
                    f"-> {export_dir}"
                )
                try:
                    if bool(getattr(current, "run_all_presets", False)):
                        self._run_all_presets(
                            current,
                            live_mode=True,
                            per_day_date=replay_date,
                            per_scan_side_effects=False,
                            base_dir_override=export_dir,
                            state_dir_override=root_dir,
                        )
                    else:
                        self._live_single_iteration(current, export_dir, iteration)
                    if executor is not None:
                        self._execute_from_export(
                            current, executor, base_dir=export_dir,
                            replay_date=replay_date,
                        )
                except Exception as exc:
                    logger(f"scan #{iteration} failed: {exc}")
                clock.advance(step)
                clock.pace_until(clock.now())
        except KeyboardInterrupt:
            logger("Ctrl+C received - stopping scanner replay")
        finally:
            self._clock = RealClock()
        logger(f"scanner replay finished | scans={iteration}")

    def _build_latest_values(self, export_dir, config) -> pd.DataFrame:
        """Read the last bar from each signals_<tf>.csv and assemble a snapshot
        of the most recent indicator/price values per timeframe. Saved as
        latest_values.csv inside export_dir and returned for display."""
        rows = []
        order = [t.value for t in (config.selected_timeframes or [])]
        for tf_name in order:
            sig_path = os.path.join(export_dir, f"signals_{tf_name}.csv")
            if not os.path.isfile(sig_path):
                continue
            try:
                sdf = pd.read_csv(sig_path, comment="#")
                if sdf.empty:
                    continue
                last = sdf.iloc[-1]

                # Locate the most recent non-zero signal (buy=1, sell=-1).
                last_sig_val = 0
                last_sig_time = ""
                if "signal" in sdf.columns:
                    nonzero = sdf[sdf["signal"].fillna(0) != 0]
                    if not nonzero.empty:
                        ls = nonzero.iloc[-1]
                        last_sig_val = int(ls.get("signal", 0))
                        last_sig_time = str(ls.get("datetime", ""))

                rows.append({
                    "timeframe": tf_name,
                    "last_bar": str(last.get("datetime", "")),
                    "close": float(last.get("close", float("nan"))),
                    "ema_fast": float(last.get("ema_fast", float("nan"))),
                    "ema_slow": float(last.get("ema_slow", float("nan"))),
                    "ema_fast_slope_deg": float(last.get("ema_fast_slope_deg", float("nan"))),
                    "ema_slow_slope_deg": float(last.get("ema_slow_slope_deg", float("nan"))),
                    "last_signal": {1: "BUY", -1: "SELL", 0: "-"}.get(last_sig_val, "-"),
                    "last_signal_time": last_sig_time,
                })
            except Exception as e:
                rows.append({"timeframe": tf_name, "last_bar": "", "close": 0.0,
                             "ema_fast": 0.0, "ema_slow": 0.0,
                             "ema_fast_slope_deg": 0.0, "ema_slow_slope_deg": 0.0,
                             "last_signal": f"ERR:{e}", "last_signal_time": ""})

        latest_df = pd.DataFrame(rows)
        if not latest_df.empty:
            use_metadata = bool(getattr(config, "session_metadata_in_csv", True))
            write_csv_with_metadata(os.path.join(export_dir, "latest_values.csv"), latest_df, add_metadata=use_metadata)
        return latest_df

    def _print_latest_values(self, latest_df: pd.DataFrame):
        if latest_df is None or latest_df.empty:
            return
        print()
        print("=" * 130)
        print("  LATEST VALUES PER TIMEFRAME (refreshed every scan)")
        print("=" * 130)
        header = (
            f"{'TF':<7} {'LastBar':<20} {'Close':>10} {'EMA_F':>10} {'EMA_S':>10} "
            f"{'SlopeF':>8} {'SlopeS':>8} {'LastSig':>8} {'LastSigTime':<20}"
        )
        print(header)
        print("-" * 130)
        for _, r in latest_df.iterrows():
            print(
                f"{str(r.get('timeframe','')):<7} {str(r.get('last_bar','')):<20} "
                f"{float(r.get('close',0)):>10.2f} {float(r.get('ema_fast',0)):>10.2f} "
                f"{float(r.get('ema_slow',0)):>10.2f} {float(r.get('ema_fast_slope_deg',0)):>8.2f} "
                f"{float(r.get('ema_slow_slope_deg',0)):>8.2f} {str(r.get('last_signal','-')):>8} "
                f"{str(r.get('last_signal_time','')):<20}"
            )
        print("-" * 130)
        print()

    def _filter_to_today(self, export_dir, trades_by_tf, target_date=None, config=None):
        target_date = self._config_target_date(config, target_date)
        today_str = target_date.isoformat()
        use_metadata = bool(getattr(config, "session_metadata_in_csv", True)) if config is not None else True

        for tf_name, tdf in list(trades_by_tf.items()):
            if tdf is None or tdf.empty:
                continue
            mask = tdf["entry_time"].astype(str).str.startswith(today_str)
            filtered = tdf[mask].reset_index(drop=True).drop_duplicates()
            trades_by_tf[tf_name] = filtered
            write_csv_with_metadata(os.path.join(export_dir, f"trades_{tf_name}.csv"), filtered, add_metadata=use_metadata)

            sig_path = os.path.join(export_dir, f"signals_{tf_name}.csv")
            if os.path.isfile(sig_path):
                try:
                    sdf = pd.read_csv(sig_path, comment="#")
                    if "datetime" in sdf.columns:
                        sdf = sdf[sdf["datetime"].astype(str).str.startswith(today_str)].reset_index(drop=True)
                        write_csv_with_metadata(sig_path, sdf, add_metadata=use_metadata)
                except Exception:
                    pass

    def _recompute_summary_after_today_filter(self, summary_df, trades_by_tf, config):
        """After trades_by_tf has been filtered down to today's trades, the
        per-timeframe stats in summary_df (total_trades, wins, losses,
        win_rate_pct, total_pnl, profit_factor) must be recomputed so the
        console table matches the contents of trades_<tf>.csv on disk.

        Buy/sell/total signal counts and candle counts are left untouched as
        they reflect indicator output, not the today-filtered trade set."""
        if summary_df is None or summary_df.empty:
            return summary_df

        df = summary_df.copy()
        for idx, row in df.iterrows():
            tf_name = row.get("timeframe")
            tdf = trades_by_tf.get(tf_name)
            if tdf is None or tdf.empty:
                df.at[idx, "total_trades"] = 0
                df.at[idx, "winning_trades"] = 0
                df.at[idx, "losing_trades"] = 0
                df.at[idx, "win_rate_pct"] = 0.0
                df.at[idx, "total_pnl"] = 0.0
                df.at[idx, "profit_factor"] = 0.0
                continue

            closed = tdf[tdf["exit_time"].notna() & (tdf["exit_time"].astype(str) != "")]
            n = int(len(closed))
            if n == 0:
                df.at[idx, "total_trades"] = 0
                df.at[idx, "winning_trades"] = 0
                df.at[idx, "losing_trades"] = 0
                df.at[idx, "win_rate_pct"] = 0.0
                df.at[idx, "total_pnl"] = 0.0
                df.at[idx, "profit_factor"] = 0.0
                continue

            pnl = pd.to_numeric(closed["pnl"], errors="coerce").fillna(0.0)
            wins = int((pnl > 0).sum())
            losses = int((pnl <= 0).sum())
            gp = float(pnl[pnl > 0].sum())
            gl = float(-pnl[pnl <= 0].sum())
            df.at[idx, "total_trades"] = n
            df.at[idx, "winning_trades"] = wins
            df.at[idx, "losing_trades"] = losses
            df.at[idx, "win_rate_pct"] = float((wins / n) * 100.0)
            df.at[idx, "total_pnl"] = float(pnl.sum())
            df.at[idx, "profit_factor"] = safe_div(gp, gl, default=PF_CAP if gp > 0 else 0.0)

        # Re-rank using the freshly computed numbers so "best" and the table
        # order both reflect today's trades. Negative-PnL rows are pushed below
        # positive-PnL rows within the same rankable tier.
        min_trades = getattr(config, "min_trades_for_ranking", 5)
        if "total_trades" in df.columns:
            df["rankable"] = df["total_trades"].fillna(0) >= min_trades
            df["_neg_pnl"] = df["total_pnl"].apply(lambda x: x < 0 if pd.notna(x) else True)
            df = df.sort_values(
                ["rankable", "_neg_pnl", "win_rate_pct", "total_pnl"],
                ascending=[False, True, False, False],
            ).reset_index(drop=True)
            df = df.drop(columns=["_neg_pnl"])
        return df

    def _collect_open_positions(self, trades_by_tf, preset_key=None,
                                preset_label=None, export_dir=None) -> pd.DataFrame:
        """Return a DataFrame of trades whose entry has fired but exit is still
        pending (exit_time is null/empty). If export_dir is provided, the
        per-preset open positions are also written to open_positions.csv inside
        that directory."""
        rows = []
        tag = f"[preset={preset_key}]" if preset_key else ""
        for tf_name, tdf in trades_by_tf.items():
            if tdf is None or tdf.empty or "exit_time" not in tdf.columns:
                continue
            exit_str = tdf["exit_time"].astype(str).fillna("")
            open_mask = tdf["exit_time"].isna() | (exit_str == "") | (exit_str.str.lower() == "nan")
            opens = tdf[open_mask]
            n_open = len(opens)
            n_total = len(tdf)
            if n_open > 0:
                print(f"  {tag} {tf_name}: {n_open} open / {n_total} total trades (exit pending)")
            elif n_total > 0:
                print(f"  {tag} {tf_name}: 0 open / {n_total} total trades (all closed)")
            if opens.empty:
                continue

            # Current market price for this timeframe = last bar close from
            # the signals_<tf>.csv we just wrote. This lets us mark-to-market
            # every still-open trade so the OPEN POSITIONS table carries
            # unrealized pnl / pnl% alongside the entry details.
            current_price = self._latest_close_for_tf(export_dir, tf_name)

            for _, t in opens.iterrows():
                try:
                    entry_price = float(t.get("entry_price") or 0.0)
                except (TypeError, ValueError):
                    entry_price = 0.0
                try:
                    qty = float(t.get("quantity") or 0.0)
                except (TypeError, ValueError):
                    qty = 0.0
                ttype = str(t.get("trade_type", "")).upper()

                unrealized_pnl = ""
                unrealized_pnl_pct = ""
                if current_price is not None and entry_price > 0:
                    points = (current_price - entry_price) if ttype == "BUY" else (entry_price - current_price)
                    unrealized_pnl = float(points * qty)
                    unrealized_pnl_pct = float((points / entry_price) * 100.0)

                rows.append({
                    "preset": preset_key if preset_key is not None else "",
                    "preset_label": preset_label or "",
                    "timeframe": tf_name,
                    "entry_time": t.get("entry_time", ""),
                    "trade_type": ttype,
                    "entry_price": entry_price,
                    "quantity": qty,
                    "current_price": current_price if current_price is not None else "",
                    "unrealized_pnl": unrealized_pnl,
                    "unrealized_pnl_pct": unrealized_pnl_pct,
                    "pattern": t.get("pattern", ""),
                })

        df = pd.DataFrame(rows)
        if export_dir:
            write_csv_with_metadata(os.path.join(export_dir, "open_positions.csv"), df)
        return df

    def _latest_close_for_tf(self, export_dir, tf_name):
        """Return the close of the last bar in signals_<tf>.csv for this
        timeframe, or None if unavailable. Used to mark open positions to
        market in live mode."""
        if not export_dir:
            return None
        path = os.path.join(export_dir, f"signals_{tf_name}.csv")
        if not os.path.isfile(path):
            return None
        try:
            sdf = pd.read_csv(path, comment="#")
            if sdf.empty or "close" not in sdf.columns:
                return None
            return float(sdf["close"].iloc[-1])
        except Exception:
            return None

    def _print_open_positions(self, open_df: pd.DataFrame, title: str):
        if open_df is None or open_df.empty:
            return
        print()
        print("=" * 130)
        print(f"  {title}")
        print("=" * 130)
        cols = [c for c in ["preset", "preset_label", "timeframe", "entry_time",
                            "trade_type", "entry_price", "quantity", "current_price",
                            "unrealized_pnl", "unrealized_pnl_pct", "pattern"]
                if c in open_df.columns]
        disp = open_df[cols].copy()
        for c in ("entry_price", "current_price", "unrealized_pnl", "unrealized_pnl_pct"):
            if c in disp.columns:
                disp[c] = disp[c].apply(
                    lambda v: f"{float(v):.2f}" if isinstance(v, (int, float)) and not isinstance(v, bool) else v
                )
        print(disp.to_string(index=False))
        print("-" * 130)
        print(f"  Total open: {len(open_df)}")
        print()

    def _print_single_signal_monitor(self, export_dir, config, summary_df, optimizer):
        """For single-preset live mode, build a synthetic ranked entry and
        delegate to _print_active_signal_table."""
        if summary_df is None or summary_df.empty:
            return
        best = optimizer.best(summary_df, config)
        if not best:
            return

        best_tf = str(best.get("timeframe", ""))
        if not best_tf:
            return

        wr = float(best.get("win_rate_pct", 0))
        trades = int(best.get("total_trades", 0))
        pnl = float(best.get("total_pnl", 0))
        pf = float(best.get("profit_factor", 0))

        preset_key = str(getattr(config, "preset_key", "?"))
        label = getattr(config, "preset_label", "") or str(config.strategy_type or "")

        ranked_entry = {
            "preset": preset_key,
            "label": label,
            "best_tf": best_tf,
            "size_multiplier": 1.0,
            "smoothed_score": 0.0,
            "win_rate_pct": wr,
            "total_trades": trades,
            "total_closed_pnl": pnl,
            "pf_20": pf,
            "export_dir": export_dir,
            "status": "ACTIVE",
        }
        base_dir = os.path.dirname(export_dir) if os.path.isfile(export_dir) else export_dir
        self._print_active_signal_table([ranked_entry], base_dir)

    def _resolve_signal_path(self, export_dir, preset_key, label, best_tf, base_dir):
        """Try multiple locations for a signals CSV and return the first
        that exists, or None."""
        today_str = self._date_str()
        candidates = [
            os.path.join(export_dir, f"signals_{best_tf}.csv"),
        ]
        if preset_key and label:
            safe_label = label.replace(' ', '_').replace('(', '').replace(')', '')
            for ch in [':', '/', '\\', '*', '?', '"', '<', '>', '|']:
                safe_label = safe_label.replace(ch, '-')
            candidates += [
                os.path.join(base_dir, f"preset{preset_key}_{safe_label}", f"signals_{best_tf}.csv"),
                os.path.join(base_dir, f"live_{today_str}_preset{preset_key}_{safe_label}", f"signals_{best_tf}.csv"),
            ]
        for p in candidates:
            if os.path.isfile(p):
                return p
        return None

    def _print_active_signal_table(self, ranked, base_dir):
        """After PRESET COMPARISON and OPEN POSITIONS, scan each ACTIVE
        (and WARNING) preset's best timeframe for live trade signals on
        the latest bar. Shows entry details, risk metrics, position sizing."""
        today_str = self._date_str()
        term_width = shutil.get_terminal_size((120, 20)).columns
        capital = 100000.0
        rows = []

        for r in ranked:
            status = str(r.get("status", ""))
            if status not in ("ACTIVE", "WARNING"):
                continue

            preset_key = str(r.get("preset", ""))
            label = str(r.get("label", ""))
            best_tf = str(r.get("best_tf", ""))
            size_mult = float(r.get("size_multiplier", 0))
            score = float(r.get("smoothed_score", 0))
            wr = float(r.get("win_rate_pct", 0))
            trades = int(r.get("total_trades", 0))
            pnl = float(r.get("total_closed_pnl", 0))
            pf20 = float(r.get("pf_20", 0))
            export_dir = str(r.get("export_dir", ""))

            if not best_tf:
                continue

            sig_path = self._resolve_signal_path(export_dir, preset_key, label, best_tf, base_dir)
            if sig_path is None:
                continue

            try:
                sdf = pd.read_csv(sig_path, comment="#")
                if sdf.empty:
                    continue

                last = sdf.iloc[-1]
                last_bar = str(last.get("datetime", ""))
                sig_val = int(last.get("signal", 0))

                # Truncate label to fit terminal width
                max_label = max(12, term_width // 10)
                short_label = label if len(label) <= max_label else label[:max_label - 2] + ".."

                base_cols = {
                    "P": preset_key, "Label": short_label,
                    "TF": best_tf, "S": status[:3],
                    "WR": f"{wr:.0f}%", "PnL": f"{pnl:.0f}",
                    "PF": f"{pf20:.1f}", "Sc": f"{score:.0f}",
                    "Sz": f"{size_mult:.1f}x", "Bar": last_bar[-8:],
                }

                if sig_val == 0:
                    base_cols.update({"Sig": "--",
                        "Entry": "--", "SL": "--", "Tg": "--",
                        "SL%": "--", "RR": "--", "Patt": "--"})
                    rows.append(base_cols)
                    continue

                direction = "B" if sig_val == 1 else "S"
                entry = float(last.get("entry_price", 0))
                sl = float(last.get("stop_loss", 0))
                tgt = float(last.get("target", 0))
                pattern = str(last.get("pattern", ""))

                if sig_val == 1:
                    sl_dist = entry - sl
                    tgt_dist = tgt - entry
                else:
                    sl_dist = sl - entry
                    tgt_dist = entry - tgt

                sl_pct = (sl_dist / entry * 100) if entry > 0 else 0.0
                rr = (tgt_dist / sl_dist) if sl_dist > 0 else 0.0
                risk_per_trade = capital * 0.02 * size_mult
                position_qty = max(1, int(risk_per_trade / sl_dist)) if sl_dist > 0 else 0

                short_pat = pattern[:12] if pattern else "--"
                base_cols.update({
                    "Sig": direction,
                    "Entry": f"{entry:.1f}", "SL": f"{sl:.1f}" if sl else "--",
                    "Tg": f"{tgt:.1f}" if tgt else "--",
                    "SL%": f"{sl_pct:.1f}%", "RR": f"{rr:.1f}",
                    "Qty": position_qty,
                    "Patt": short_pat,
                })
                rows.append(base_cols)
            except Exception:
                continue

        sep = "=" * min(term_width, 140)
        sep2 = "-" * min(term_width, 140)

        print()
        print(sep)
        print("  SIGNAL MONITOR  (ACTIVE/WARNING presets \u2014 latest bar scan)  "
              "(sorted by status, positive_closed_pnl, smoothed_score, confidence, pf_20, expectancy_20, total_closed_pnl)")
        print(sep)

        statuses = set(str(r.get("status", "")) for r in ranked)
        mon_count = sum(1 for r in ranked if str(r.get("status", "")) in ("ACTIVE", "WARNING"))
        signal_count = sum(1 for row in rows if row.get("Sig", "--") != "--")
        no_signal_count = sum(1 for row in rows if row.get("Sig", "--") == "--")

        if not rows:
            if mon_count == 0:
                any_on = any(s in statuses for s in ("ACTIVE", "WARNING"))
                print(f"  No ACTIVE/WARNING presets ({len(ranked)} total in comparison).")
            else:
                print(f"  {mon_count} ACTIVE/WARNING preset(s) -- all signals CSV unavailable.")
            print()
            return

        df = pd.DataFrame(rows)
        sig_path = os.path.join(base_dir, f"active_signal_monitor_{today_str}.csv")
        write_csv_with_metadata(sig_path, df)

        print(df.to_string(index=False))
        print(sep2)
        print(f"  Monitored: {mon_count}  |  Signal: {signal_count}  |  No Signal: {no_signal_count}")
        print(f"Saved: {sig_path}")

    def _rebuild_top10(self, trades_by_tf):
        frames = [t for t in trades_by_tf.values() if t is not None and not t.empty]
        if not frames:
            return pd.DataFrame()
        all_trades = pd.concat(frames, ignore_index=True)
        exit_str = all_trades["exit_time"].astype(str).fillna("")
        closed_mask = all_trades["exit_time"].notna() & (exit_str != "") & (exit_str.str.lower() != "nan")
        closed = all_trades[closed_mask].copy()
        if closed.empty:
            return closed
        closed["pnl"] = pd.to_numeric(closed["pnl"], errors="coerce").fillna(0.0)
        return closed.sort_values("pnl", ascending=False).head(10).reset_index(drop=True)

    def _print_live_table(self, summary_df, config, iteration):
        os.system("cls" if os.name == "nt" else "clear")
        now = self._now()
        remaining = _time_until_close(now)
        mins, secs = divmod(int(remaining), 60)

        print()
        print("=" * 130)
        print(f"  LIVE EMA 9/15 SLOPE + PATTERN SCANNER  |  {now.strftime('%Y-%m-%d %H:%M:%S')}  |  Scan #{iteration}  |  Market closes in {mins}m {secs}s")
        print("=" * 130)

        header = (
            f"{'TF':<7} {'Candles':>8} {'BuySig':>7} {'SellSig':>7} {'TotalSig':>8} "
            f"{'Trades':>7} {'Wins':>6} {'Losses':>7} {'WinRate':>8} {'PnL':>10} {'PF':>7}"
        )
        print(header)
        print("-" * 130)

        for _, r in summary_df.iterrows():
            row = (
                f"{r.get('timeframe',''):<7} {int(r.get('candles',0)):>8} {int(r.get('buy_signals',0)):>7} "
                f"{int(r.get('sell_signals',0)):>7} {int(r.get('total_signals',0)):>8} "
                f"{int(r.get('total_trades',0)):>7} {int(r.get('winning_trades',0)):>6} "
                f"{int(r.get('losing_trades',0)):>7} {float(r.get('win_rate_pct',0)):>7.2f}% "
                f"{float(r.get('total_pnl',0)):>10.2f} {float(r.get('profit_factor',0)):>6.2f}"
            )
            print(row)

        print("-" * 130)
        print()

    def _export_live_params(self, export_dir, config, summary_df):
        best = summary_df.iloc[0].to_dict() if not summary_df.empty else {}
        params_row = {
            "timeframe": best.get("timeframe", config.timeframe.value),
            "target_win_rate_pct": float(getattr(config, "target_win_rate_pct", 80.0)),
            "min_trades_for_target": int(getattr(config, "min_trades_for_target", 50)),
            "min_slope_degrees": float(config.min_slope_degrees),
            "risk_reward_ratio": float(config.risk_reward_ratio),
            "confirm_next_bar": bool(getattr(config, "confirm_next_bar", False)),
            "stagnation_exit_enabled": bool(getattr(config, "stagnation_exit_enabled", False)),
            "stagnation_bars": int(getattr(config, "stagnation_bars", 0)),
            "cooldown_enabled": bool(getattr(config, "cooldown_enabled", False)),
            "cooldown_bars": int(getattr(config, "cooldown_bars", 0)),
            "achieved_win_rate_pct": "",
            "achieved_total_trades": "",
        }
        use_metadata = bool(getattr(config, "session_metadata_in_csv", True))
        write_csv_with_metadata(
            os.path.join(export_dir, "auto_optimizer_chosen_params.csv"),
            pd.DataFrame([params_row]),
            add_metadata=use_metadata,
        )

        plan_lines = [
            f"live_scan: best={best.get('timeframe', 'NA')} "
            f"win_rate={float(best.get('win_rate_pct', 0)):.2f}% "
            f"trades={int(best.get('total_trades', 0))}"
        ]
        with open(os.path.join(export_dir, "gradual_plan_summary.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(plan_lines))

    def _execute_from_export(self, config, executor, base_dir="exports", replay_date=None):
        """Read the latest preset comparison + signals and execute trades."""
        import glob
        try:
            target_date = replay_date or self._config_target_date(config)
            today_str = target_date.strftime("%Y%m%d")
            compare_files = sorted(glob.glob(os.path.join(base_dir, "preset_comparison_*.csv")),
                                   reverse=True)
            if compare_files:
                latest = compare_files[0]
                df = pd.read_csv(latest, comment="#")
                if df.empty:
                    return
                active_df = df[df["status"] == "ACTIVE"].copy()
                if active_df.empty:
                    print("  [SKIP] No ACTIVE presets available for execution")
                    return
                active_df["_total_pnl"] = pd.to_numeric(active_df["total_pnl"], errors="coerce").fillna(0.0)
                active_df = active_df.sort_values("_total_pnl", ascending=False).drop(columns=["_total_pnl"])
                winner = active_df.iloc[0].to_dict()  # highest total_pnl among ACTIVE
            else:
                # Single-preset replay scans do not write a preset comparison.
                # Build a synthetic winner from the run summary instead.
                if replay_date is None and not bool(getattr(config, "replay_enabled", False)):
                    return
                summary_path = os.path.join(base_dir, "timeframe_optimization.csv")
                if not os.path.isfile(summary_path):
                    return
                summary = pd.read_csv(summary_path, comment="#")
                if summary.empty:
                    return
                row = summary.iloc[0].to_dict()
                winner = {
                    "preset": str(getattr(config, "preset_key", "") or ""),
                    "label": str(getattr(config, "preset_label", "") or ""),
                    "best_tf": str(row.get("timeframe", "")),
                    "total_pnl": row.get("total_pnl", 0.0),
                    "status": "ACTIVE",
                    "export_dir": base_dir,
                }
            best_tf = str(winner.get("best_tf", ""))
            if not best_tf:
                return

            export_dir = str(winner.get("export_dir", ""))
            if not export_dir or not os.path.isdir(export_dir):
                export_dir = os.path.join(base_dir, f"live_{today_str}")

            sig_path = os.path.join(export_dir, f"signals_{best_tf}.csv")
            if not os.path.isfile(sig_path):
                # Try the all-presets path: presetX_label/signals_{tf}.csv
                preset = str(winner.get("preset", ""))
                label = str(winner.get("label", ""))
                safe_label = label.replace(' ', '_').replace('(', '').replace(')', '')
                for ch in [':', '/', '\\', '*', '?', '"', '<', '>', '|']:
                    safe_label = safe_label.replace(ch, '-')
                alt_dir = os.path.join(base_dir, f"preset{preset}_{safe_label}")
                sig_path = os.path.join(alt_dir, f"signals_{best_tf}.csv")
                if not os.path.isfile(sig_path):
                    live_dir = os.path.join(base_dir, f"live_{today_str}_preset{preset}_{safe_label}")
                    sig_path = os.path.join(live_dir, f"signals_{best_tf}.csv")

            if not os.path.isfile(sig_path):
                return

            # Copy signals CSV to date-level directory
            import shutil
            live_date_dir = os.path.join(base_dir, f"live_{today_str}")
            os.makedirs(live_date_dir, exist_ok=True)
            dst_sig = os.path.join(live_date_dir, f"signals_{best_tf}.csv")
            shutil.copy2(sig_path, dst_sig)

            signals_df = pd.read_csv(sig_path, comment="#")
            signals_df = signals_df.tail(10)

            if getattr(config, "pre_backtest_data_validation", True):
                validate_signals_dataframe(signals_df)

            validate_no_nan(signals_df, context="live-executor", config=config)

            print()
            print("--- Trade Execution ---")
            actions = executor.process_scan(winner, signals_df)
            for a in actions:
                t = a.get("type", "")
                if t == "skip":
                    print(f"  [SKIP] {a.get('reason', '')}")
                elif t == "fill":
                    print(f"  [FILL] {a.get('direction','')} {a.get('quantity',0)} @ {a.get('entry_price','')} at {a.get('fill_time','')}")
                elif t == "close":
                    print(f"  [CLOSE] {a.get('direction','')} {a.get('quantity',0)} @ {a.get('exit_price','')} ({a.get('reason','')}) PnL: {a.get('realized_pnl',0):+.2f}")
                elif t == "order":
                    st = a.get("status", "")
                    if "failed" in st:
                        print(f"  [FAIL] {a.get('direction','')} {a.get('quantity',0)} @ {a.get('entry_price','')} - {st}")
                    else:
                        print(f"  [OK]   {a.get('direction','')} {a.get('quantity',0)} @ {a.get('entry_price','')} - {st}")
            print()

        except Exception as e:
            print(f"  [EXECUTOR ERROR] {e}")

    def _run_stability_isolation_test(self, config):
        import pandas as pd
        try:
            print("  [STABILITY-ISO] Running state isolation test (A->B->A)...")
            df_a = pd.DataFrame({
                "pnl": [500.0, -200.0, 300.0, -100.0, -150.0, -50.0, 200.0, 100.0, -50.0, 80.0],
                "exit_time": pd.to_datetime([f"2025-01-{str(i+1).zfill(2)} 10:00:00" for i in range(10)]),
            })
            df_b = pd.DataFrame({
                "pnl": [-300.0, -200.0, -400.0, 100.0, -500.0],
                "exit_time": pd.to_datetime([f"2025-01-{str(i+1).zfill(2)} 10:00:00" for i in range(5)]),
            })
            score_a1 = self.evaluate_preset(df_a, "__iso_a", "__iso_test_A")
            self.evaluate_preset(df_b, "__iso_b", "__iso_test_B")
            score_a2 = self.evaluate_preset(df_a, "__iso_a", "__iso_test_A")
            if score_a1 != score_a2:
                print(f"  [STABILITY-ISO] FAIL: Preset A scores differ across runs! "
                      f"A1={score_a1.raw_score:.2f} A2={score_a2.raw_score:.2f} "
                      f"-- state leaked from preset B into A.")
            else:
                print(f"  [STABILITY-ISO] PASS: A1 == A2 (score={score_a1.raw_score:.2f})")
        except Exception as e:
            print(f"  [STABILITY-ISO] ERROR: {e}")

    def _write_comparison_csv_with_boundaries(self, path, df):
        if df is None or df.empty:
            write_csv_with_metadata(path, df, add_metadata=False)
            return

        preset_col = "preset"
        if preset_col not in df.columns:
            write_csv_with_metadata(path, df, add_metadata=False)
            return

        df.to_csv(path, index=False)

    def _winner_passes_edge_gate(self, winner: dict) -> tuple:
        """Edge gate: reject noise winners before they can trade.

        A winner must clear a minimum profit factor and a minimum smoothed
        stability score. Thresholds are tunable via LIVE_MIN_PROFIT_FACTOR and
        LIVE_MIN_SMOOTHED_SCORE (0 disables each check). Returns
        ``(passed, reason)``.
        """
        min_pf = float(os.getenv("LIVE_MIN_PROFIT_FACTOR", "1.05") or 1.05)
        min_score = float(os.getenv("LIVE_MIN_SMOOTHED_SCORE", "50.0") or 50.0)

        pf = float(winner.get("profit_factor", 0) or 0)
        if pf < min_pf:
            return False, f"edge_filter(profit_factor {pf:.2f} < {min_pf:.2f})"

        score = float(winner.get("smoothed_score", 0) or 0)
        if score < min_score:
            return False, f"edge_filter(smoothed_score {score:.2f} < {min_score:.2f})"

        return True, ""

    def _get_stable_winner(self, base_dir: str) -> dict | None:
        """Return the winner of the latest preset comparison and its
        cumulative #1 count (times_first).

        Comparison rows are already sorted by the stability engine, so the
        top row is the ranked winner (a legacy ``winner`` column is honored
        when present). Falls back to the preset winner tally when no
        comparison CSV exists yet.
        """
        import glob
        try:
            files = sorted(glob.glob(os.path.join(base_dir, "preset_comparison_*.csv")), reverse=True)
            if files:
                df = pd.read_csv(files[0], comment="#")
                if not df.empty:
                    row = None
                    if "winner" in df.columns:
                        winner_row = df[df["winner"] == True].head(1)
                        row = winner_row.iloc[0] if not winner_row.empty else None
                    if row is None:
                        row = df.iloc[0]
                    try:
                        times_first = int(float(row.get("times_first", 0)))
                    except (TypeError, ValueError):
                        times_first = 0
                    return {
                        "preset": str(row.get("preset", "")),
                        "label": str(row.get("label", "")),
                        "times_first": times_first,
                    }
            hist = os.path.join(base_dir, f"preset_winner_history_{self._date_str()}.csv")
            if os.path.isfile(hist):
                hdf = pd.read_csv(hist, comment="#")
                if not hdf.empty and "preset" in hdf.columns:
                    if "times_first" not in hdf.columns:
                        hdf["times_first"] = 0
                    hdf["times_first"] = pd.to_numeric(
                        hdf["times_first"], errors="coerce"
                    ).fillna(0)
                    best = hdf.sort_values("times_first", ascending=False).iloc[0]
                    return {
                        "preset": str(best.get("preset", "")),
                        "label": "",
                        "times_first": int(best["times_first"]),
                    }
        except Exception:
            return None
        return None

    def _get_runners_up(self, base_dir: str, exclude: str, count: int = 2) -> set:
        """Return the top runner-up preset keys from the latest comparison
        (or the winner tally when no comparison exists yet)."""
        import glob
        try:
            files = sorted(glob.glob(os.path.join(base_dir, "preset_comparison_*.csv")), reverse=True)
            if files:
                df = pd.read_csv(files[0], comment="#")
            else:
                hist = os.path.join(base_dir, f"preset_winner_history_{self._date_str()}.csv")
                if not os.path.isfile(hist):
                    return set()
                df = pd.read_csv(hist, comment="#")
            if df.empty or "preset" not in df.columns:
                return set()
            if "times_first" not in df.columns:
                df["times_first"] = 0
            df = df[df["preset"].astype(str) != exclude]
            df["times_first"] = pd.to_numeric(df["times_first"], errors="coerce").fillna(0)
            df = df.sort_values("times_first", ascending=False)
            return set(df["preset"].astype(str).head(count).tolist())
        except Exception:
            return set()
