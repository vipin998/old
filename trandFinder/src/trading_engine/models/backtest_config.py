from dataclasses import dataclass, field
from enum import Enum
from typing import List

class TimeFrame(str, Enum):
    M1 = "1min"
    M2 = "2min"
    M3 = "3min"
    M5 = "5min"
    M10 = "10min"
    M15 = "15min"
    M30 = "30min"
    H1 = "1h"
    H4 = "4h"
    D1 = "1d"

    @classmethod
    def optimizer_set(cls) -> List["TimeFrame"]:
        return [cls.M1, cls.M2, cls.M3, cls.M5, cls.M10, cls.M15, cls.M30, cls.H1, cls.H4, cls.D1]

    @classmethod
    def from_user_input(cls, value: str) -> "TimeFrame":
        raw = (value or "5m").strip().lower().replace(" ", "")
        aliases = {
            "1": cls.M1, "1m": cls.M1, "1min": cls.M1,
            "2": cls.M2, "2m": cls.M2, "2min": cls.M2,
            "3": cls.M3, "3m": cls.M3, "3min": cls.M3,
            "5": cls.M5, "5m": cls.M5, "5min": cls.M5,
            "10": cls.M10, "10m": cls.M10, "10min": cls.M10,
            "15": cls.M15, "15m": cls.M15, "15min": cls.M15,
            "30": cls.M30, "30m": cls.M30, "30min": cls.M30,
            "1h": cls.H1, "60": cls.H1, "60m": cls.H1,
            "4h": cls.H4, "240": cls.H4, "240m": cls.H4,
            "1d": cls.D1, "d": cls.D1, "day": cls.D1, "daily": cls.D1,
        }
        if raw in aliases:
            return aliases[raw]
        raise ValueError("Invalid timeframe. Try: 1m,2m,3m,5m,10m,15m,30m,1h,4h,1d")

@dataclass(frozen=True)
class BacktestConfig:
    symbol: str
    start_date: str
    end_date: str

    timeframe: TimeFrame = TimeFrame.M5
    strategy_type: str = "EMA"

    initial_capital: float = 100000.0
    quantity: int = 1

    ema_fast_period: int = 9
    ema_slow_period: int = 15
    min_slope_degrees: float = 30.0

    # Legacy candle-risk RR
    risk_reward_ratio: float = 2.0
    big_body_multiplier: float = 1.5
    require_ema_alignment: bool = True
    avoid_sideways_market: bool = True
    allow_short: bool = True
    allow_long: bool = True

    # High win-rate mode (aims for higher win rate, not guaranteed)
    high_winrate_mode: bool = False
    target_win_rate_pct: float = 80.0

    # Entry confirmation: signal candle -> enter only if next bar breaks trigger
    confirm_next_bar: bool = False

    # ---- Next-Bar Confirmation Entry (replaces confirm_next_bar=True behavior) ----
    # confirmation_entry_mode: how the entry price is determined on the confirmation bar.
    #   "next_bar_open"  → Entry at next bar's open (conservative; price you can get in live)
    #   "trigger_breach" → Entry at trigger price when next bar breaches signal bar high/low
    #   "next_bar_close" → Entry at next bar's close
    confirmation_entry_mode: str = "next_bar_open"

    # confirmation_trigger_pct: % above signal bar high / below signal bar low required
    #   to trigger entry. Only used when confirmation_entry_mode == "trigger_breach".
    #   e.g. 0.05 = 0.05% above high for longs, 0.05% below low for shorts.
    confirmation_trigger_pct: float = 0.05

    # confirmation_timeout: how long the signal remains pending before expiring.
    #   "one_bar"     → Signal expires after 1 confirmation bar
    #   "two_bars"    → Signal expires after 2 confirmation bars
    #   "no_timeout"  → Signal never expires; keeps waiting for confirmation
    confirmation_timeout: str = "one_bar"

    # confirmation_live_backtest_parity: when True, backtest and live mode use identical
    #   confirmation logic. Prevents backtest optimism bias where backtest gets ideal
    #   fills while live mode gets real (worse) fills.
    confirmation_live_backtest_parity: bool = True

    # ATR exits
    use_atr_sl_tp: bool = False
    atr_period: int = 14
    atr_sl_mult: float = 1.5
    atr_tp_mult: float = 0.6

    # Timeframe-normalized ATR: instead of a fixed period across all TFs,
    # derive atr_period from a fixed time window. Ensures the same amount
    # of market data is used regardless of bar size (e.g. 60 min window →
    # 1m=period60, 5m=period12, 15m=period4). Prevents TF-dependent risk drift.
    atr_time_window_minutes: int = 60
    atr_use_time_window: bool = True
    # Override forces a specific period regardless of TF (disables auto-derive).
    # None = use time-window (if enabled) or atr_period directly.
    atr_period_override: int | None = None

    # optimization
    min_trades_for_ranking: int = 5
    evaluation_mode: str = "both"  # signals | trades | both

    # Zero-trade safety
    zero_trade_handling: str = "observe"  # observe | off | skip
    zero_trade_min_bars_warning: bool = True
    safe_division_enabled: bool = True

    # Session management
    session_output_mode: str = "timestamped_dir"  # timestamped_dir | append | overwrite
    trade_id_style: str = "session_seq"  # uuid_short | session_seq | timestamp
    auto_archive_old_sessions: bool = True
    session_metadata_in_csv: bool = True

    # Backtest loop integrity
    backtest_loop_style: str = "numpy"  # numpy (fast), iterrows (safe), itertuples
    reset_index_before_backtest: bool = True
    index_integrity_check: bool = True
    bar_count_consistency_check: bool = True

    data_source: str = "dhan"
    eod_close: bool = True
    eod_time: str = "15:20"

    # ---- Live Market Feed Backtesting ----
    # When enabled, TimeframeOptimizer reads finalized bars from the DhanHQ
    # MarketFeed v2 WebSocket instead of REST-only history. Historical REST
    # warm-up is still used for indicator convergence.
    live_feed_enabled: bool = False
    live_feed_mode: str = "incremental"          # snapshot | incremental
    # Calendar days of history fetched for indicator warm-up. 10 covers the
    # strategy's 30-bar minimum on 1h; ~30 enables 4h and ~45 enables 1d
    # (larger windows re-backtest more bars on every scan).
    live_feed_warmup_days: int = 10
    live_feed_feed_mode: str = "quote"           # ticker | quote | full
    live_feed_trigger_tf: str = "1min"
    live_feed_recompute_on: str = "bar_close"    # bar_close | interval
    live_feed_recompute_interval_sec: int = 60
    live_feed_run_until: str = "market_close"    # market_close | manual | HH:MM
    live_feed_use_rest_reconcile: bool = True
    live_feed_rest_reconcile_retries: int = 2
    live_feed_stale_tick_timeout_sec: int = 30
    live_feed_reconnect_max_attempts: int = 10
    live_feed_reconnect_backoff_sec: float = 2.0
    live_feed_reconnect_backoff_max_sec: float = 60.0
    live_feed_persist_ticks: bool = True
    live_feed_persist_bars: bool = True
    live_feed_reconcile_tolerance_pts: float = 0.05
    live_feed_max_memory_bars: int = 20000
    # Per-iteration pruning of run_* directories. 0 = keep every run
    # (user-requested 2026-12-29; a full session then holds ~350 runs x
    # 32 presets x ~10 CSVs ≈ 52,683 files / ~238 MB). 3 = keep only the
    # 3 most recent (~2 MB). Env-overridable via LIVE_FEED_KEEP_LAST_RUNS.
    live_feed_keep_last_runs: int = 0
    live_feed_include_warmup_trades: bool = False
    # Minimum TP/SL ratio for a preset to run on sub-10min timeframes
    # (optimizer_tf suitability gate). Lowered for scalp/high-WR presets in
    # the live envelope (see presets.py) and env-overridable via
    # LIVE_TF_MIN_TP_SL.
    tf_suitability_min_tp_sl_ratio: float = 1.5

    # ---- DATA_MODE (LIVE | HISTORICAL) ----
    # HISTORICAL runs the identical live pipeline fed by recorded ticks
    # (ticks_YYYYMMDD.csv) instead of the Dhan WebSocket, with the ReplayClock
    # supplying historical timestamps. Outputs land in exports/replay_<date>/
    # so the optionChain bridge (which only scans exports/live_feed_*/) can
    # never see or act on them. Set via DATA_MODE / REPLAY_* env vars.
    data_mode: str = "LIVE"                       # LIVE | HISTORICAL
    replay_date: str = ""                         # YYYY-MM-DD (blank = today)
    replay_speed: float = 60.0                    # 0 = instant (poll-paced)
    replay_start_time: str = ""                   # HH:MM (blank = session open)
    replay_end_time: str = ""                     # HH:MM (blank = session close)
    replay_ticks_file: str = ""                   # blank = recorded ticks_<date>.csv
    replay_warmup_file: str = ""                  # blank = REST warm-up (live path)

    # ---- Session entry window ----
    # Only allow entries inside [session_entry_start, session_entry_end)
    # (IST, HH:MM). Empty string = no window (legacy behavior). Set via
    # --entry-start / --entry-end on the live-feed runner.
    session_entry_start: str = ""
    session_entry_end: str = ""

    # Rolling-chop entry veto (live, strategy level): suppress NEW
    # entries on bars whose rolling chop ratio exceeds live_chop_veto_max_chop.
    # The ratio is sum(|dClose|) over live_chop_veto_window bars divided by
    # the rolling high-low range. 0 = off. Existing open positions are
    # unaffected (exits still run), so this is exactly "stop opening new
    # option legs when the market whipsaws". Over 2026-10-01..2026-12-20 a
    # threshold of 12 flagged the two most extreme chop days (2026-11-16,
    # 2026-12-01, both losers) with zero collateral.
    live_chop_veto_max_chop: float = 0.0
    live_chop_veto_window: int = 60

    # ---- EOD (End-of-Day) Exit ----
    # How the backtest determines when to force-close open positions:
    #   "bar_close"      -> exit at the CLOSE of the session's last bar
    #                       (or eod_exit_bars_before_end bars earlier). Avoids
    #                       the timestamp fencepost error.
    #   "timestamp_check"-> legacy: exit when bar time >= eod_time
    #   "bar_count"      -> exit at a fixed bar-count position in the session
    eod_exit_mode: str = "bar_close"

    # Exit this many bars before the session's last bar (0 = exit on last bar).
    eod_exit_bars_before_end: int = 0

    # In live mode, place a market close order this many seconds before the
    # exchange close (15:30 IST) instead of waiting for a bar to close.
    eod_live_early_seconds: int = 5

    # When True, validate that the bars-per-session count matches the expected
    # (session_close - session_open) / timeframe value and warn if > 5% off.
    eod_session_bar_count_validation: bool = True

    # Live/replay flag - signals end-of-data behavior to the backtester.
    live_mode: bool = False

    selected_timeframes: List[TimeFrame] = field(default_factory=list)
    run_plan: str = "gradual"  # single|gradual

    # If True, only today's trades/signals are exported (used by days=0 / live)
    today_only: bool = False

    # Maximum stop loss allowed per timeframe (maps timeframe string to max SL value)
    # If set, calculated stop loss will be capped at this value for each timeframe
    max_stop_loss_per_timeframe: dict = field(default_factory=dict)

    # Maximum target (profit) allowed per timeframe (maps timeframe string to max target value)
    # If set, calculated target will be capped at this value for each timeframe
    max_target_per_timeframe: dict = field(default_factory=dict)

    # Enhanced target configuration loaded from JSON
    target_ranges_per_timeframe: dict = field(default_factory=dict)  # {tf: {min, max, percentage}}
    min_target_per_timeframe: dict = field(default_factory=dict)  # {tf: min_value}
    percentage_target_per_timeframe: dict = field(default_factory=dict)  # {tf: percentage}
    conditional_targets: dict = field(default_factory=dict)  # {pattern: multiplier}
    multiple_take_profit: dict = field(default_factory=dict)  # {enabled, levels}
    trailing_target: dict = field(default_factory=dict)  # {enabled, trail_after_profit_pct, trail_distance_pct}
    dynamic_targets: dict = field(default_factory=dict)  # {enabled, use_atr_multiplier, use_volatility_adjustment, use_slope_adjustment}
    validation_rules: dict = field(default_factory=dict)  # {min_target_to_sl_ratio, max_target_to_sl_ratio}

    # ---- Enhanced Entry Logic ----
    # EMA Crossover: classic fast/slow EMA crossover as alternative entry trigger
    allow_crossover_entry: bool = False
    # Minimum fast EMA slope (degrees) for crossover to count; 0 = no minimum
    crossover_min_slope: float = 0.0
    # Candle-body confluence for crossover entries: the crossing candle (or a
    # candle within crossover_candle_lookback_bars after it) must print a
    # decisive body in the trade direction (|candle_angle_atr_deg| >= min).
    # 0 disables the gate; NaN angles never qualify (never zero-filled).
    crossover_candle_angle_min: float = 0.0
    crossover_candle_lookback_bars: int = 0

    # Pullback-to-EMA: price pulls back to EMA in established trend
    allow_pullback_entry: bool = False
    # Max distance from EMA (in ATR units) to count as a pullback
    pullback_max_distance_atr: float = 0.5

    # Breakout: price breaks recent swing high/low in trend direction
    allow_breakout_entry: bool = False
    # Lookback bars for determining the recent range
    breakout_lookback_bars: int = 5

    # Pattern-free: allow entry without candle pattern when trend is very strong
    allow_pattern_free_entry: bool = False
    # Fast slope multiplier — fast EMA slope must exceed min_slope × this value
    pattern_free_strength_mult: float = 1.5

    # Quality gates for pattern-free ("Strong Trend") entries.
    # Historical replay evidence: Strong Trend entries are only consistently
    # profitable on the fastest timeframes and when price is not over-extended
    # from the fast EMA. Empty list = allow every timeframe.
    pattern_free_allowed_timeframes: List[str] = field(
        default_factory=lambda: ["1min", "2min"]
    )
    # Skip entries where price is more than N ATR away from the fast EMA.
    # 0 disables the distance check.
    pattern_free_max_extension_atr: float = 1.5

    # Candle-body confluence for pattern-free entries: also require a
    # decisive body in the trade direction (|candle_angle_atr_deg| >= min).
    # 0 disables the gate; NaN angles never qualify (never zero-filled).
    pattern_free_candle_angle_min: float = 0.0

    # Momentum-lead gate: require the fast EMA slope to lead the slow EMA
    # slope in the trade direction (fast >= slow for longs, fast <= slow for
    # shorts). A fading trend shows up first as the fast slope dropping below
    # the slow slope while both are still positive — the exact state of the
    # losing Strong Trend entries in the 2026-11-30 replay (13:32 fast 40.9
    # vs slow 54.1; 13:46 fast 31.6 vs slow 38.4), while every winning Strong
    # Trend entry that day had fast slope above slow slope. Legacy mode
    # ignores this gate, like the extension cap.
    pattern_free_momentum_lead: bool = True

    # Exact pattern labels to suppress after signal generation (case-insensitive).
    # Example: ["Strong Trend"] disables pattern-free entries even when the
    # entry method itself is enabled.
    blocked_patterns: List[str] = field(default_factory=list)

    # ---- Trade Quality Improvements ----
    # trail stop at trail_distance_pct below highest price (longs) /
    # above lowest price (shorts). Disabled when both are 0.
    trailing_stop: dict = field(default_factory=lambda: {
        "enabled": False,
        "trail_after_profit_pct": 0.5,   # activate after this profit %
        "trail_distance_pct": 0.3,        # stop trails this far behind
    })

    # When True, log the trailing stop price on the remaining position
    # after each partial exit. Helps verify trail is maintained correctly.
    trailing_log_on_partial: bool = True

    # When True, after a partial exit, assert that the trailing stop price
    # is consistent with the current price (trail_stop <= high for longs).
    # A violation means trail state was corrupted by the partial close.
    trailing_validate_post_partial: bool = True

    # Breakeven stop: move SL to entry price after profit reaches
    # breakeven_trigger_pct (e.g. 0.3 = 30% of target distance).
    # A small buffer can be added to avoid premature stop-outs.
    breakeven_stop: dict = field(default_factory=lambda: {
        "enabled": False,
        "breakeven_trigger_pct": 0.5,    # move SL after this fraction of target reached
        "breakeven_buffer_pct": 0.1,      # buffer above entry (e.g. 0.1 = 10% of distance)
    })

    # Volume confirmation: require entry bar volume > SMA × multiplier.
    # Set multiplier ≤ 0 to disable.
    volume_filter: dict = field(default_factory=lambda: {
        "enabled": False,
        "volume_sma_period": 20,
        "volume_multiplier": 1.2,         # require vol > SMA × this
    })

    # Volume-filter relaxation for index instruments (IDX_I). Index "volume"
    # from the feed is noisy/estimated, so a full-strength volume filter
    # rejects ~80% of otherwise valid entries. 1.0 = no relaxation,
    # 0.5 = half the threshold. Applied only when instrument_type == INDEX.
    volume_filter_index_relax: float = 1.0

    # Regime-based target scaling: multiply the (already widened) target by
    # the bar's market regime - bigger targets when the trade aligns with the
    # higher-timeframe trend, smaller in range/chop. Exit-side counterpart to
    # the chop veto on entries.
    regime_target_scaling: dict = field(default_factory=lambda: {
        "enabled": False,
        "trend_multiplier": 1.3,
        "sideways_multiplier": 0.8,
    })

    # Daily-bias direction gate: count today's bull vs bear bars; when one
    # side dominates beyond min_proportion, suppress entries against the
    # day's bias. Uses the strategy's own timeframe bars (today only).
    daily_bias_gate: dict = field(default_factory=lambda: {
        "enabled": False,
        "min_proportion": 0.6,
        "min_bars": 3,
    })

    # Slope mode for the trend-condition chain:
    #   "angle" - EMA slope in degrees per bar (legacy, price-scale dependent)
    #   "atr"   - EMA per-bar move normalized by ATR (comparable across
    #             instruments/volatility; threshold = min_slope_atr)
    slope_mode: str = "angle"
    min_slope_atr: float = 0.10

    # Market-state gate: five-state action rules from the market_state
    # column (STRONG_UP/STRONG_DOWN/SIDEWAYS/TRANSITION/HIGH_VOLATILITY).
    #   TRANSITION -> WAIT (all entries suppressed)
    #   SIDEWAYS   -> no trend-following entries (pattern-free/trend engine)
    #   HIGH_VOLATILITY -> logged only; risk rules via volatility_sl_adjust
    market_state_gate: dict = field(default_factory=lambda: {
        "enabled": False,
    })

    # Signal cooldown: minimum bars between consecutive signals
    # in the same direction. 0 = no cooldown.
    min_bars_between_trades: int = 0
    cooldown_enabled: bool = False
    cooldown_bars: int = 2

    # Same-direction loss lock: after N consecutive losing trades in one
    # direction, block new entries in that direction for this many minutes.
    # 0 disables the lock. The live/paper execution state uses the same rule.
    max_same_direction_losses: int = 2
    direction_lock_minutes: int = 60

    # Legacy entry emulation: reproduce the pre-November-2026 live-session
    # signal behaviour as closely as bar-local rules allow. Evidence-based
    # approximation (see scripts/fit_orig_rules2.py); the original generator
    # was stateful and cannot be reproduced exactly.
    # - pattern-free: raw min_slope (no per-timeframe slope multiplier),
    #   no price-extension cap (original fired at 2-3 ATR extensions)
    legacy_entry_mode: bool = False
    cooldown_bars_by_tf: dict = field(default_factory=lambda: {
        "1min": 3, "2min": 2, "3min": 2, "5min": 2,
        "10min": 1, "15min": 1, "30min": 1, "1h": 1,
        "4h": 0, "1d": 0,
    })

    # Trend strength filter: only enter when slope_deg >=
    # min_slope_degrees × strength_mult. 1.0 = same as min_slope.
    trend_strength_mult: float = 1.0

    # ---- Market Direction Filters ----
    # Require higher timeframe trend alignment for entries
    # Long only when htf_trend == 1, short only when htf_trend == -1
    require_htf_alignment: bool = False
    # Also require secondary HTF trend alignment (htf2_trend)
    require_htf2_alignment: bool = False
    # Lookahead bias detection: runs backtest twice with shifted HTF data
    # to verify no future data leaks into decisions.
    lookahead_check_enabled: bool = False
    lookahead_pnl_diff_threshold_pct: float = 1.0
    # Resample alignment: must always be "right" to prevent lookahead bias.
    resample_label: str = "right"
    resample_closed: str = "right"
    # Ban negative .shift(-N) in strategy/backtest code to prevent lookahead bias.
    # When True, a lint scan runs before any backtest and raises ValueError if any
    # .shift(-N) is found in src/strategies/ or src/services/ (except the lookahead
    # validator itself in backtest_service.py which is a meta-check, not trading logic).
    negative_shift_ban: bool = True
    # Normalization lookahead bias prevention.
    #   normalization_mode: "none" (default, safe), "expanding" (walk-forward compatible),
    #     "rolling" (window-based), or "full_illegal" (explicitly blocked).
    #   normalization_lookahead_test: if True, scans source code for scaler.fit()
    #     calls on full dataset and raises ValueError if found via lint check.
    #   normalization_warn_if_full_dataset: if True, prints a warning when scaler
    #     is imported but lint cannot verify train/test split safety.
    normalization_mode: str = "none"
    normalization_lookahead_test: bool = True
    normalization_warn_if_full_dataset: bool = True
    # MTF merge_asof direction: must always be "backward" for backtesting.
    # "forward" = look-ahead (HTF bar at time >= LTF bar — future data).
    # "nearest" = ambiguous at boundaries. Default: "backward" (safe).
    mtf_merge_asof_direction: str = "backward"
    # CI lint: scans source for merge_asof with non-backward direction.
    mtf_merge_direction_audit: bool = True
    # Negative test: if True, runs a second backtest with direction='forward'
    # and compares P&L. If forward P&L is much higher, confirms backward is correct.
    mtf_forward_merge_negative_test: bool = True
    # HTF lag bars: shift HTF data forward by N bars after merge_asof
    # so backtest only sees completed HTF bars (same as live mode).
    # 0 = no lag (HTF available at bar close), 1 = use previous completed HTF bar.
    htf_lag_bars: int = 1
    # LIVE-PARTY: match backtest HTF behavior to live mode (lag + no partial bars)
    htf_backtest_live_parity: bool = True
    # For longs: price must be above both EMAs. For shorts: below both EMAs.
    require_price_above_emas: bool = False
    require_price_below_emas: bool = False
    # Minimum consecutive bars with correct EMA slope direction before entry
    min_trend_bars: int = 1

    # ---- Regime Detection Core (5-minute regime router) ----
    # Master switch. When off, no regime columns, router, chop veto, or trend
    # engine are used. Preset 32 "Trend Ignition" sets True.
    regime_detection_enabled: bool = False
    # Timeframe used to build the regime. Smaller entry TFs are resampled to
    # this TF, then merged back with merge_asof(backward).
    regime_tf: str = "5min"
    regime_ema_fast: int = 5
    regime_ema_slow: int = 13
    regime_adx_period: int = 14
    # Minimum ADX to classify TREND_UP / TREND_DOWN.
    regime_adx_trend_min: float = 22.0
    # Below this ADX, plus a small EMA gap, the market is classified RANGE.
    regime_adx_chop_max: float = 18.0
    # Minimum abs(EMA_fast - EMA_slow) / ATR for a trend.
    regime_gap_atr_trend: float = 0.20
    # Maximum abs(EMA gap) / ATR for RANGE.
    regime_gap_atr_chop: float = 0.15
    # Minimum (DI+ - DI-) / (DI+ + DI-) to confirm direction.
    regime_di_spread_min: float = 0.05
    # Extra regime-bar shift before merging back (0 = just-closed regime bar).
    regime_lag_bars: int = 0

    # ---- Regime Router / Vetoes / Time Filters ----
    # Blocks counter-regime entries: no longs when regime_dir < 0, no shorts
    # when regime_dir > 0.
    regime_router_enabled: bool = True
    # When true, base/scalp entries are suppressed unless the regime is RANGE
    # (or regime data is not yet valid). Trend-engine entries remain.
    regime_scalp_only_in_range: bool = False
    # When true, no entries are allowed until the regime has enough bars for ADX.
    regime_require_valid_entry: bool = False
    # Chop veto: suppress scalp entries when the entry-timeframe ADX/gap shows
    # chop. Only applies when the regime is valid. Trend entries are exempt.
    chop_veto_enabled: bool = True
    # Use entry-timeframe ADX/gap for the chop veto instead of regime-TF values.
    regime_use_execution_chop: bool = True
    regime_exec_adx_period: int = 14
    # Entry-TF ADX below which a bar is considered chop.
    regime_exec_adx_chop_max: float = 20.0
    # Entry-TF abs(EMA gap) / ATR below which a bar is considered chop.
    regime_exec_gap_atr_chop: float = 0.30
    # Blocks new RANGE scalps during lunch. Trend entries are exempt.
    regime_lunch_block_enabled: bool = True
    chop_block_start: str = "11:45"
    chop_block_end: str = "13:15"
    # Opening range used by trend ignition.
    orb_start_time: str = "09:15"
    orb_end_time: str = "09:30"

    # ---- Trend-Engine Entries (active only when regime detection is on) ----
    trend_engine_enabled: bool = True
    # First close through the opening range in the regime direction.
    trend_ignition_entry: bool = True
    # First close through the session anchored mean in the regime direction.
    trend_vwap_break_entry: bool = True
    # Pullback to the 5m slow EMA followed by a continuation candle.
    trend_pullback_entry: bool = True
    # Reclaim of the 5m fast EMA in the trend direction after a bounce.
    trend_resumption_entry: bool = True
    # First bar where the 5m regime flips to TREND_UP / TREND_DOWN with price
    # on the correct side of the session mean.
    trend_regime_flip_entry: bool = True
    # How close to the regime slow EMA counts as a pullback, in base-TF ATR.
    trend_pullback_atr: float = 0.25

    # ---- Trend Execution & Risk ----
    trend_sl_atr_mult: float = 1.3
    trend_tp_atr_mult: float = 4.0
    trend_trail_atr_mult: float = 1.3
    # Move the stop to entry after this many ATR of favorable movement.
    trend_breakeven_atr: float = 1.0
    trend_atr_trail_enabled: bool = True
    # Close a trend trade when the 5m regime turns against it.
    trend_exit_on_regime_flip: bool = True

    # ---- MTF Anchor & Veto Improvements ----
    # "global" = whole-range trend proportion (legacy). "rolling" = recent window.
    mtf_strength_mode: str = "global"
    mtf_strength_lookback_bars: int = 12
    # Primary / secondary HTF anchors for 1m-class entries. Preset 32 uses
    # 5min / 15min so the anchor can flip earlier than the legacy 15m/1h.
    mtf_anchor_1m_primary: str = "15min"
    mtf_anchor_1m_secondary: str = "1h"
    # Minimum opposing-anchor strength required to veto a trade.
    mtf_veto_min_strength: float = 0.55
    # Opposing anchors below this strength are ignored (neutral). 0 disables.
    mtf_neutral_pass_strength: float = 0.0
    # Allow a counter-anchor entry when the fast regime strongly supports it.
    mtf_transition_pass_enabled: bool = False
    mtf_transition_min_gap_atr: float = 0.20
    mtf_transition_min_adx: float = 25.0
    # Position-size multiplier for transition-pass entries.
    mtf_transition_size_mult: float = 0.5
    # "degrees" = legacy arctan(ema.diff()). "atr" = ema.diff() / ATR (scale-free).
    mtf_slope_mode: str = "degrees"
    mtf_slope_atr_min: float = 0.10

    # ---- ATR Trailing (engine-aware) ----
    # Apply ATR trailing to non-trend ("scalp") trades too, using the defaults
    # below. Trend trades use trend_* settings instead.
    atr_trail_all_engines: bool = False
    atr_trail_mult_default: float = 1.5
    atr_breakeven_mult_default: float = 1.0

    # ---- Ride-The-Trend Mode ----
    # When True, entries are NOT closed at the fixed target: the position is
    # held and trailed (ATR trail + ATR breakeven) until the trail is hit,
    # an MTF/regime flip fires, or the session ends. Prevents the "book
    # profit, re-enter, book profit" scalping loop and lets winners run.
    ride_trend_mode: bool = False

    # ---- Structural Breakout (fractal swing levels) ----
    # When True, breakout entries must break the most recent *confirmed*
    # fractal swing high/low (Williams fractal, 2 bars each side) instead of
    # a rolling N-bar high/low. Fractal confirmation introduces a 2-bar lag,
    # which is exactly what live trading sees. Preset 32 enables this.
    breakout_use_fractal_levels: bool = False
    # Bars each side required to confirm a fractal pivot.
    breakout_fractal_lookback: int = 2

    # ---- Pullback Requires Established Trend ----
    # When True, pullback entries require the fast EMA slope to have pointed in
    # the trade direction for the last N bars — pullbacks only work inside an
    # established trend, not at the very start of a tentative move.
    pullback_require_established_trend: bool = False
    pullback_min_trend_bars: int = 3

    # ---- False Signal Reduction Filters ----
    # Slope acceleration: only enter when fast EMA slope is accelerating
    # (current bar slope >= average of previous N bars). 0 = disabled.
    slope_acceleration_lookback: int = 2

    # Pattern position filter: clear candle patterns when price is more
    # than N × ATR away from the fast EMA.
    # Patterns at extreme distances are often exhaustion signals. 0 = disabled.
    pattern_position_atr_mult: float = 1.5

    # ---- Anti Stop-Loss Hunting ----
    # Extra buffer as fraction of SL distance (e.g., 0.2 = 20% wider stop).
    # Moves SL further from entry to avoid being stopped by random noise.
    sl_buffer_mult: float = 0.0
    # Use swing low/high based SL instead of entry bar extreme.
    # Places SL at the lowest low / highest high of the last N bars.
    use_swing_sl: bool = False
    swing_lookback: int = 5
    # Scale SL distance by current ATR relative to its 20-period SMA.
    # Widens stops during high volatility, tightens during low volatility.
    volatility_sl_adjust: bool = False
    # Skip entry when bar range (high-low) < N × ATR.
    # Prevents entering on low-volatility bars where stops are easily hit.
    min_range_atr_mult: float = 0.2

    # Minimum ATR value filter - skip signals when ATR is below this threshold.
    # Helps avoid low-volatility noise. 0 = disabled.
    min_atr_filter: float = 0.0

    # Absolute minimum EMA slope (degrees) regardless of trend_strength_mult.
    # Provides a hard floor on slope quality. 0 = disabled.
    absolute_min_slope: float = 0.0

    # Stagnation exit: close trade if it hasn't completed after N bars.
    # Helps avoid holding positions that are going nowhere.
    stagnation_exit_enabled: bool = False
    stagnation_bars: int = 5  # close after this many bars without hitting SL/target
    stagnation_bars_by_tf: dict = field(default_factory=lambda: {
        "1min": 8, "2min": 6, "3min": 5, "5min": 5,
        "10min": 4, "15min": 4, "30min": 3, "1h": 3,
        "4h": 2, "1d": 2,
    })

    # Partial take-profit: execute partial exits at multiple TP levels.
    # Each level defines fraction of position to close.
    # Overrides the base target when enabled.
    partial_exits: dict = field(default_factory=lambda: {
        "enabled": False,
        "levels": [
            {"fraction": 0.33, "multiplier": 1.0},
            {"fraction": 0.33, "multiplier": 2.0},
            {"fraction": 0.34, "multiplier": 3.0},
        ],
    })

    # ---- Gap-Aware Multi-TP Resolution ----
    # multi_tp_gap_resolution: controls how multiple TP levels hit on the same
    #   gap bar are resolved. Prevents phantom P&L from staged fills at prices
    #   the market never traded at along a continuous path.
    #   "fill_at_first_available" → All exits fill at bar.open (first price after gap)
    #   "sequential"            → TP1 at TP1 price, TP2 at TP2 price (current behavior)
    #   "ignore_gap"            → Same as sequential; gap is ignored
    multi_tp_gap_resolution: str = "fill_at_first_available"

    # max_partial_exits_per_bar: limit on how many partial exits can occur
    #   on a single bar. Default 1 means at most one TP level can be hit per bar,
    #   forcing the next level to wait for the next bar. Prevents staged-exit
    #   gap-optimism where a single gap bar fills all levels at ideal prices.
    max_partial_exits_per_bar: int = 1

    # tp_gap_alert_enabled: when True, logs a warning when a bar gaps past
    #   multiple TP levels, indicating the actual fill would have been at
    #   the first available price (bar.open), not at the individual TP levels.
    tp_gap_alert_enabled: bool = True

    # tp_gap_threshold_pct: minimum % difference between bar.open and
    #   prev_bar.close to classify a bar as a "gap". e.g., 0.003 = 0.3%.
    tp_gap_threshold_pct: float = 0.003

    # Preset identification (set by caller for single-preset live mode)
    preset_key: str = ""
    preset_label: str = ""
    run_all_presets: bool = False

    # When True, once a stable winner (2+ #1 finishes) emerges only it plus
    # the top 2 runners-up are computed each scan (performance). Set False
    # (or env LIVE_SKIP_PRESETS_ENABLED=false) to run/compare every preset.
    stable_winner_skip_enabled: bool = True

    # live_feed_open_max_age_minutes: open positions older than this many
    # minutes are NOT published to execution_state in live mode. A newly
    # promoted winner brings its whole-day simulation with it, so without
    # this cap the bridge would see (and enter) signals that fired hours
    # ago. Carried-over positions already published stay until closed.
    # 0 or negative disables the filter. Env: LIVE_FEED_OPEN_MAX_AGE_MINUTES.
    live_feed_open_max_age_minutes: int = 10

    # ---- Sweep performance / shared cache / parallel workers (75Seconds) ----
    # sweep_perf_enabled: low-overhead per-scan stage timer + [PERF] summary.
    #   Env SWEEP_PERF_ENABLED. False disables with negligible overhead.
    sweep_perf_enabled: bool = True
    # sweep_shared_cache_enabled: shared per-scan market-data snapshot and
    #   feature cache (frames, HTF anchors/merges, indicators). Env
    #   SWEEP_SHARED_CACHE_ENABLED. False forces the legacy per-call compute.
    sweep_shared_cache_enabled: bool = True
    # live_backtest_workers: requested worker count for parallel preset
    #   execution. 1 (default) keeps scans serial.
    live_backtest_workers: int = 1
    # parallel_preset_enabled: master opt-in for parallel preset execution
    #   (experimental; off by default). Env PARALLEL_PRESET_ENABLED.
    parallel_preset_enabled: bool = False
    # parallel_worker_max: hard ceiling on effective workers.
    parallel_worker_max: int = 4
    # parallel_reserved_cpu_cores: logical CPUs reserved for the live feed /
    #   main process when admitting parallel workers.
    parallel_reserved_cpu_cores: int = 2
    # parallel_reserved_ram_gb: RAM (GB) reserved for the live feed / main
    #   process when admitting parallel workers.
    parallel_reserved_ram_gb: float = 4.0
    # parallel_snapshot_cache_enabled: persistent worker-local snapshot cache
    #   keyed by snapshot revision.
    parallel_snapshot_cache_enabled: bool = True
    # sweep_export_mode: full | summary | none. full is the live default
    #   until the option-bridge/audit contract is signed off; none is
    #   forbidden in live / option-bridge sessions.
    sweep_export_mode: str = "full"
    # replay_export_mode: export mode for HISTORICAL replay sessions
    #   (SWEEP_EXPORT_MODE wins when both are set).
    replay_export_mode: str = "full"
    # sweep_log_profile: verbose | routine. routine suppresses high-volume
    #   per-bar/per-preset DEBUG (live + replay); TRADING_ENGINE_TRACE=1
    #   forces verbose.
    sweep_log_profile: str = "verbose"

    # Parameter optimization settings
    num_workers: int = 4  # Number of parallel workers for optimization
    param_ranges: dict = field(default_factory=dict)  # Parameter ranges for optimization

    # ---- JSON Config Loading (fail-loud parsing) ----
    # json_strict_parse: when True, a JSONDecodeError in any config/template file
    #   raises ConfigError with file/line/column instead of being swallowed.
    json_strict_parse: bool = True
    # json_schema_validate: validate parsed config/template JSON against its schema.
    json_schema_validate: bool = True
    # json_encoding_autodetect: detect BOM/encoding before parse and convert to UTF-8.
    json_encoding_autodetect: bool = True
    # json_preflight_combinations: number of parameter combinations to test-generate
    #   and validate before starting optimization.
    json_preflight_combinations: int = 5

    # ---- Worker Resilience ----
    worker_heartbeat_enabled: bool = True
    worker_heartbeat_timeout_sec: float = 30.0
    worker_result_completeness_check: bool = True
    worker_error_log_per_worker: bool = True
    worker_future_timeout_sec: float = 0.0  # 0 = no timeout; >0 = per-future timeout in seconds

    # ---- Worker File-Read Resilience ----
    # When True, config/template files are preloaded into an in-process cache in
    # the main process before optimization workers spawn, so workers read from
    # memory instead of re-opening the same files (avoids Windows file-lock
    # contention / PermissionError [Errno 13]).
    worker_file_preload: bool = True

    # Number of retry attempts when a file read hits a transient OS file lock
    # (PermissionError) on Windows.
    windows_file_retry_attempts: int = 3

    # Backoff (milliseconds) between file-read retries (linear: 1x, 2x, ...).
    windows_file_retry_backoff_ms: int = 100

    # ---- Transaction Costs & Slippage ----
    # Slippage as a percentage of price per side (e.g. 0.001 = 0.1%)
    slippage_pct: float = 0.0
    # Fixed slippage in price points per side
    slippage_points: float = 0.0
    # Transaction cost as a percentage of trade value per order (STT + brokerage + exchange fees)
    transaction_cost_pct: float = 0.0
    # Fixed transaction cost per order (in account currency)
    transaction_cost_fixed: float = 0.0

    # Instrument type: "index" (computed value, zero slippage) or "futures" /
    # "equity" / "options" (executable, real slippage).
    instrument_type: str = "futures"

    # When True, validates that per-trade slippage accounting reconciles
    # (entry slippage + sum of exit-lot slippage matches the per-order model).
    pnl_validate_slippage: bool = True

    # When True, logs entry slippage and each exit slippage separately
    # per trade. Makes slippage cost visible for audit purposes.
    slippage_log_detailed: bool = True

    # ---- Pandas Safety & Data Validation ----
    # strict_pandas_mode: when True, elevates SettingWithCopyWarning to an error
    # so chained assignments (df[mask][col] = val) crash instantly during dev
    # instead of silently producing incorrect results.
    strict_pandas_mode: bool = False

    # pre_backtest_data_validation: when True, runs a sanity check on the signals
    # DataFrame before feeding it into the backtest loop. Catches NaN indicators,
    # implausible slope values (>90 deg), and mismatched signal/SL/TP columns.
    pre_backtest_data_validation: bool = True

    # allow_chained_assignment: controls pd.set_option('mode.chained_assignment').
    #   False = "raise" (recommended; crash on any chained assignment)
    #   True  = "warn"  (print warning but continue; useful for gradual migration)
    #   None  = leave at pandas default (warn, but easy to miss in noisy output)
    allow_chained_assignment: bool = False

    # ---- NaN / Inf Propagation Guard ----
    # nan_guard_enabled: when True, sanitize indicator columns after calculation:
    #   replace inf/-inf with NaN, forward-fill up to ffill_limit bars,
    #   then back-fill any remaining NaN from the first valid value.
    nan_guard_enabled: bool = True

    # nan_guard_ffill_limit: max consecutive bars to forward-fill NaN before
    #   falling back to back-fill. 5 bars covers most intraday data gaps.
    nan_guard_ffill_limit: int = 5

    # nan_guard_max_nan_pct: if the fraction of NaN bars in any indicator column
    #   exceeds this after sanitization, the run is aborted with ValueError.
    #   This catches fundamentally broken data (e.g. 50% NaN from a bad source).
    nan_guard_max_nan_pct: float = 5.0

    # nan_guard_min_warmup_mult: require data bars >= largest indicator period ×
    #   this multiplier before allowing signal computation. Default 3 means
    #   at least 3× the longest EMA/ATR period of data must exist.
    nan_guard_min_warmup_mult: int = 2

    # ---- Warm-Up / Indicator Convergence ----
    # When True, suppress all signals during the warm-up period where
    # indicators have not yet converged to statistically meaningful values.
    # Prevents garbage slope values and random entries in the first N bars.
    warmup_enforcement_enabled: bool = True

    # Global multiplier applied to the max indicator period to determine
    # total warm-up bars. Higher = more conservative. Overridden by
    # per-indicator multipliers when they produce a larger value.
    warmup_multiplier: float = 2.0

    # Absolute minimum warm-up bars regardless of indicator periods.
    # Prevents zero-warmup on extremely short timeframe data.
    min_warmup_bars: int = 10

    # Minimum bars required AFTER warm-up for the backtest to proceed.
    # Prevents statistically meaningless backtests (e.g. 200 bar total
    # with 150 bar warm-up leaves only 50 bars for trading).
    warmup_min_trade_bars: int = 50

    # Per-indicator warm-up multipliers (bars = indicator_period × multiplier).
    # These overrule warmup_multiplier when they produce a larger value
    # for their specific indicator.
    # EMA converges to ~95% after 3N bars with adjust=False.
    warmup_ema_mult: float = 2.0
    # ATR Wilder smoothing (alpha=1/N) converges faster than EMA.
    warmup_atr_mult: float = 1.5
    # RSI Wilder smoothing on average gain/loss is slow to converge.
    warmup_rsi_mult: float = 5.0
    # MACD warmup based on the slowest EMA period (signal line = 9).
    warmup_macd_mult: float = 3.0
    # ADX needs DI+, DI- and triple smoothing — very slow.
    warmup_adx_mult: float = 5.0
    # KAMA based on efficiency ratio smoothing.
    warmup_kama_mult: float = 3.0

    # ---- Live-Scan Bar Completion ----
    # When True (live mode), only generate signals on completed bars
    # (exclude the currently-forming bar). Prevents entries based on
    # incomplete OHLC data that will change by bar close.
    live_only_closed_bars: bool = True

    # Alert multiplier for forming bar range expansion.
    # If the forming bar's range (high-low) expands by this factor
    # compared to the previous poll, log a warning.
    live_forming_bar_alert_range_mult: float = 3.0

    # Seconds before market close to force-resolve the forming bar
    # as effectively closed. Prevents missing last signal of the day.
    live_eod_early_resolve_seconds: int = 5

    # Polling interval in seconds for the live scanner loop.
    # Should be >= 60 to align with bar closes.
    live_poll_interval_sec: int = 60

    # ---- Floating-Point Price Comparison ----
    # price_comparison_tolerance: tolerance in price points for SL/TP exit
    #   triggers. Prevents floating-point rounding (e.g. NIFTY at 22500.35 vs
    #   SL at 22500.350000000002) from silently failing exit checks.
    price_comparison_tolerance: float = 0.05

    # use_decimal_for_prices: when True, SL/TP/target prices are rounded to
    #   2 decimal places after every arithmetic operation to eliminate
    #   floating-point drift. Applies to ATR-based SL/TP, trailing stops, etc.
    use_decimal_for_prices: bool = True

    # log_near_miss_exits: when True, logs a warning if a bar's price came
    #   within 0.10 points of an exit trigger but didn't cross it —
    #   indicates a potential floating-point near-miss.
    log_near_miss_exits: bool = True

    # exit_resolution_order: controls which exit wins when SL and TP are both
    #   hit within the same bar (bar range spans both levels).
    #   "most_conservative" = prefer SL (worse outcome, safer for backtest)
    #   "ohlc_chronological" = use open-proximity heuristic
    #   "conservative" = same as "most_conservative"
    #   "optimistic" = prefer TP (best outcome)
    #   "ohlc_traversal" = simulate O->L->H->C (bull) or O->H->L->C (bear) path
    #   "neutral" = exit at (SL + TP) / 2 midpoint
    #   "split" = 50% exited at TP, 50% at SL (requires partial exit support)
    exit_resolution_order: str = "most_conservative"

    # log_same_bar_sl_tp: when True, prints a warning whenever both SL and TP
    #   levels were breached inside a single bar — indicates stops too tight.
    log_same_bar_sl_tp: bool = True

    # ---- DataFrame Isolation / In-Place Mutation Guard ----
    # defensive_copy_enabled: when True, module-boundary functions that receive
    #   a shared DataFrame will call .copy() before any mutation. Prevents
    #   cross-contamination where component A's column additions leak into
    #   component B's view of the same underlying data.
    defensive_copy_enabled: bool = True

    # read_only_dataframe: when True (debug mode), marks DataFrames passed
    #   across components as writeable=False. Any in-place modification raises
    #   ValueError immediately. Only enable during debugging — impacts performance.
    read_only_dataframe: bool = False

    # backtest_isolation_mode: controls how base OHLCV data is isolated between
    #   consecutive optimization/backtest runs to prevent indicator column leakage.
    #   "strict"  = deep-copy the base DataFrame before each run (safest)
    #   "shared"  = no copy; trust that components handle copying (fastest)
    #   "minimal" = copy only OHLCV columns, drop all indicator columns
    backtest_isolation_mode: str = "strict"

    # ---- State Isolation Between Preset/Backtest Runs ----
    # state_isolation_mode: controls how instance state is reset between runs.
    #   "strict"    = call reset() on every stateful service before each run
    #   "cache_only"= only clear internal caches, keep service instances
    #   "none"      = no reset; rely on fresh instantiation (current behavior)
    state_isolation_mode: str = "strict"

    # cache_namespace_by_preset: when True, cache keys include preset_id or
    #   config hash to prevent preset N's data from being served to preset N+1.
    cache_namespace_by_preset: bool = True

    # isolation_test_on_startup: when True, runs the same backtest config twice
    #   sequentially and asserts the two results are identical. If they differ,
    #   state from run 1 leaked into run 2.
    isolation_test_on_startup: bool = False

    # ---- Stability Engine Per-Preset State Isolation ----
    # stability_per_preset_fresh_state: when True, the stability engine
    #   instantiates fresh metric state at the start of each preset evaluation.
    #   Prevents preset B from inheriting preset A's loss streak, rolling
    #   window trades, or score momentum.
    stability_per_preset_fresh_state: bool = True

    # stability_state_isolation_test: when True, runs the stability engine on
    #   preset A, then preset B, then preset A again, and asserts preset A's
    #   score is identical both times. If not, state leaked from B into A.
    stability_state_isolation_test: bool = True

    # stability_immutable_score: when True, returns a frozen PresetScore
    #   dataclass instead of a mutable dict. Prevents the caller from
    #   accidentally mutating the engine's internal state via the returned object.
    stability_immutable_score: bool = True

    # ---- P&L Accounting ----
    # When True, the fixed transaction cost is charged once per trade (at entry).
    # When False, it is charged on each partial exit instead.
    pnl_fixed_cost_per_trade: bool = True

    # When True, slippage is calculated and applied to each partial exit
    # proportionally to the exited quantity. When False, slippage is only
    # applied at entry.
    pnl_slippage_per_exit: bool = True

    # When True, after a trade closes the backtester asserts that
    # entry_quantity == sum(exit_quantities). A mismatch marks the trade
    # as CORRUPTED (pnl=0) and logs a warning.
    pnl_validate_quantity_reconciliation: bool = True

    # When True, the final P&L value is rounded to 2 decimal places
    # (NIFTY paise precision).
    pnl_round_to_paise: bool = True

    # ---- Config Integrity ----
    # When True, the config is deep-copied when crossing module boundaries
    # (e.g. optimizer → backtest, backtest → executor). Prevents reference
    # sharing between components that each expect an isolated config.
    config_deep_copy_at_boundary: bool = True

    # When True, a hash of the config is computed at entry and compared at
    # exit. If the hash changed, the run is aborted — config was mutated
    # mid-run (parameter leak from another component).
    config_hash_integrity_check: bool = True

    # ---- Timestamp & Timezone Alignment ----
    # When True, enforce IST tz-aware timestamps at all module boundaries.
    # All naive timestamps crossing component boundaries raise a ValueError.
    timestamp_strict_mode: bool = True

    # When True, auto-detect whether Dhan API epoch values are UTC or IST.
    # If the first bar's time maps to 09:00-16:00 IST, it's IST epoch.
    # If it maps to 03:30-10:30 UTC, it's UTC epoch.
    timestamp_epoch_autodetect: bool = True

    # Path to NSE holiday calendar CSV. On holidays, data fetch is skipped
    # entirely (no data = no wasted API calls). Format: one column 'date'
    # with YYYY-MM-DD strings.
    nse_holidays_path: str = "config/nse_holidays.csv"

    # Market session times (IST). Used by live scanner and EOD logic.
    session_open_time: str = "09:15"
    session_close_time: str = "15:30"

    # ---- Partial-Session Handling ----
    # How to handle backtest ranges that begin/end mid-session:
    #   "trim"      -> drop partial first/last days, run on full days only
    #   "include"   -> keep partial days, suppress signals on them, warn
    #   "warn_only" -> keep partial days, no signal suppression (just warn)
    partial_session_handling: str = "trim"

    # When True, add an is_partial_session boolean column to the signals
    # DataFrame marking bars that belong to a partial trading day.
    partial_session_marker_column: bool = True

    # Maximum % of the date range that may be partial before printing a
    # significant-partial-day warning.
    partial_session_max_pct: float = 20.0

    # Minutes of slack after session_open / before session_close used to
    # classify a day as partial. A first bar later than open+margin or a last
    # bar earlier than close-margin marks the day partial.
    partial_session_margin_minutes: int = 5

    # ---- Multi-Timeframe Resample Suitability ----
    # Minimum bars required per timeframe (keyed by minutes) for meaningful
    # signal generation. Daily bars use the "1D" key. TFs not listed here fall
    # back to built-in defaults.
    tf_min_bars: dict = field(default_factory=lambda: {
        "1": 100, "5": 30, "15": 15, "60": 5, "240": 3, "1D": 2,
    })

    # When True, skip a timeframe entirely when the date range is too short to
    # produce at least tf_min_bars bars (instead of running with too few bars
    # and reporting a misleading "0 trades").
    tf_skip_on_insufficient_data: bool = True

    # When True, fall back to the nearest lower timeframe when a higher one
    # cannot be resampled for the given range.
    tf_fallback_enabled: bool = False

    # ---- TF Warm-Up REST Backfill ----
    # When True, a TF whose frame cannot reach the strategy's warm-up minimum
    # (e.g. 4h/1d on a short date range) gets a wider Dhan REST window fetched
    # instead of a skip. Offline stubs (empty fetches) and failures leave the
    # frame untouched so the TF takes its one-line warm-up skip.
    tf_warmup_backfill_rest: bool = True
    # Calendar days added before start_date for the backfill fetch window.
    tf_warmup_backfill_days: int = 60

    # Status token used when a backtest is refused for insufficient bars.
    empty_df_result_status: str = "insufficient_data"

    # ---- Column Namespacing & Collision Guard ----
    # When True, columns added via column_registry.add_column() are prefixed
    # with their owning component's name (e.g. ema_strategy_signal).
    column_namespace_enabled: bool = True

    # When True, validate that no DataFrame contains duplicate column names
    # after case/underscore normalization (ema_signal == EMA_Signal).
    column_collision_check_enabled: bool = True

    # When True, strip component prefixes from column names before CSV export
    # (cosmetic; internal columns keep prefixes for debugging).
    column_export_strip_prefix: bool = True

    # ---- Repository Cache (live-scanner date awareness) ----
    # When True, include the trading date in repository cache keys so a cache
    # entry from a previous trading day is never served for today's request.
    cache_date_aware_keys: bool = True

    # When True, purge the repository cache when a new trading session is
    # detected (session-start boundary).
    cache_purge_at_session_start: bool = True

    # Maximum cache age (minutes) before a cache entry is considered stale and
    # refetched.
    cache_max_age_minutes: float = 5.0

    # When True, reject cached DataFrames that contain bars from a different
    # trading date than requested (contamination check).
    cache_contamination_check: bool = True

    # Config validation (moved from earlier section for grouping)
    config_validation_enabled: bool = True
    config_validation_strict_mode: bool = False
    config_validation_schema_path: str = "config/schema.json"

    # ---- Data Integrity Checks on Fetch ----
    # When True, validate data after every API fetch (completeness, duplicates,
    # monotonicity, price spikes, zero-volume streaks, OHLC consistency).
    data_integrity_check_enabled: bool = True

    # Minimum percentage of expected bars required. If actual < this %, retry
    # once. If still insufficient, log warning and proceed with available data.
    data_completeness_min_pct: float = 90.0

    # Percentage price change from previous close to flag as a price spike.
    # Spikes are replaced with a flat bar (previous close) and flagged.
    data_price_spike_pct: float = 5.0

    # Maximum number of consecutive zero-volume bars before aborting the
    # backtest for this date range (likely holiday or data gap).
    data_zero_volume_streak_max: int = 20

    # When True, verify O <= H, O >= L, and L <= C <= H for every bar.
    # Corrupt bars are dropped.
    data_ohlc_consistency_check: bool = True

    # ---- Chunked Fetch Integrity ----
    # When True, sort the merged DataFrame by timestamp after assembling
    # parallel-fetched chunks. Cheap insurance against out-of-order chunk
    # completion corrupting indicators and backtest results.
    chunk_sort_after_merge: bool = True

    # When True, deduplicate overlapping bars at chunk boundaries (keep first).
    chunk_overlap_dedup: bool = True

    # Timeout (seconds) applied to each individual chunk fetch in the parallel
    # fetcher. A chunk exceeding this is handled per chunk_missing_policy.
    # Must stay above the Dhan SDK HTTP timeout (60s), otherwise a slow but
    # successful response is reported as a timeout and its chunk is dropped.
    chunk_fetch_timeout_sec: float = 90.0

    # Policy when a chunk fetch fails or times out:
    #   "skip"  -> proceed with the remaining chunks (leaves a gap in data)
    #   "retry" -> retry that specific chunk before giving up
    #   "abort" -> raise and fail the entire fetch
    chunk_missing_policy: str = "skip"

    # Number of times a failed chunk is retried when the policy is "retry".
    # Kept separate from DHAN_MAX_RETRIES (SDK-level retries).
    chunk_retry_count: int = 1

    # ---- Volume Data Quality ----
    # How to handle volume=0 bars (anomaly, distinct from volume=NaN which is
    # treated as a missing field via carry-forward):
    #   "median"       -> fill with the 20-bar median of non-zero volume
    #   "carry_forward"-> fill with the previous non-zero bar's volume
    #   "skip"         -> leave as 0 (flagged, not filled)
    volume_zero_fill_method: str = "median"

    # When True, volume-dependent calculations (e.g. volume filter thresholds)
    # are weighted by the volume_quality flag so estimated bars have reduced
    # impact on decisions.
    volume_quality_weight_enabled: bool = True

    # Bars with volume below this value are treated as having unreliable volume
    # data; volume-based filters are skipped (treated as passed) for them.
    min_volume_for_filter: float = 100.0

    # When True, a zero-volume bar whose price moved (ATR/range is normal) is
    # considered a data-feed glitch and filled with an ATR/range-proportional
    # estimate instead of a flat median.
    volume_crosscheck_with_atr: bool = True

    # ---- Date Range Guard ----
    # Maximum days into the future allowed for end_date. Prevents accidentally
    # running backtests with future dates that return empty data silently.
    date_max_future_window_days: int = 1

    # When True, if end_date exceeds today + date_max_future_window_days,
    # auto-trim to yesterday with a warning instead of aborting entirely.
    date_auto_trim_future: bool = True

    # Window around today (days) for empty-data detection. When the API returns
    # no data and end_date falls within this many days of today, a warning is
    # logged — the dates may be future or too recent for the data provider.
    date_empty_near_present_window_days: int = 5

    # ---- Trade SL/TP NaN Guard ----
    # When True, validate SL/TP are non-NaN at trade creation. If either is NaN,
    # apply fallback SL/TP or reject the trade.
    trade_validate_sl_tp: bool = True

    # Fallback SL as a fraction of entry_price. Used when ATR-based SL produces
    # NaN (e.g., warm-up bars with insufficient data). e.g. 0.01 = 1% from entry.
    fallback_sl_pct: float = 0.01

    # Minimum SL distance in NIFTY points. If abs(entry_price - sl_price) < this,
    # the SL is widened outward to meet the minimum. Prevents stops so tight
    # they are triggered by random noise.
    min_sl_distance_points: float = 5

    # ---- EMA NaN Propagation Guard ----
    # When True, seed EMA with the first valid (non-NaN) close value instead of
    # letting NaN propagate through the entire EMA series.
    ema_seed_first_valid: bool = True

    # When True, use adjust=True in ewm(). Provides a proper weighted average of
    # all previous bars instead of the recursive heuristic. More robust to edge
    # cases but slightly slower.
    ema_adjust_true: bool = False

    # When True, assert that EMA columns have zero NaN values beyond the warm-up
    # window. Catches seed-NaN propagation failures post-calculation.
    ema_nan_check_post: bool = True

    # ---- Candle angle (ATR-normalized; batch/incremental parity) ----
    # Master switch for the candle-angle quality columns + hard input gates.
    candle_angle_enabled: bool = True
    # Inclusive ATR floor: bars whose ATR is below this never produce an angle.
    candle_angle_min_atr: float = 0.0
    # Strict body floor: |body/ATR| must EXCEED this (doji excluded at 0).
    candle_angle_min_body_atr: float = 0.0
    # ATR volatility-outlier multiplier (> 0 enables; 0 disables).
    candle_angle_atr_outlier_mult: float = 0.0
    # Max share (%) of invalid (non-finite / <=0) ATR bars tolerated by the
    # hard input gate (leading warm-up seed NaN included).
    candle_angle_max_bad_atr_pct: float = 5.0
    # Inclusive formation threshold in degrees for event logging.
    candle_angle_min_deg: float = 15.0
    log_candle_angle_events: bool = True
    log_ema_crossovers: bool = True

    # ---- Indicator DAG (Declarative Dependencies) ----
    # When True, compute indicators using a dependency-ordered DAG instead of
    # the inline ordered computation. Slower but guarantees correctness.
    # Topological sort ensures all dependencies are computed before dependents.
    indicator_dag_mode: bool = True
    # When True, verify each indicator column was computed in the current
    # pipeline (not stale from a previous DataFrame reuse).
    indicator_freshness_check: bool = True
    # When True, assert all declared dependencies exist in the DataFrame
    # before computing each indicator. Errors on missing deps.
    indicator_dependency_validation: bool = True

    # ---- Improvement plan (Phases 1-4) -------------------------------------
    # Additive diagnostics / raw-pattern preservation (safe defaults).
    preserve_raw_patterns: bool = True
    pattern_diagnostics_enabled: bool = True
    # New behavior flags (all off by default; legacy parity preserved).
    pattern_detector_v2_enabled: bool = False
    signal_decision_engine_enabled: bool = False
    early_entries_enabled: bool = False
    pattern_quality_filters_enabled: bool = False
    raw_candidates_enabled: bool = False
    config_validation_strict: bool = False
    strict_htf_conflict_veto: bool = True
    engulfing_same_session_only: bool = True
    orb_asof_enabled: bool = True

    # Pattern-eligibility quality thresholds (Phase 4).
    engulf_min_body_ratio: float = 1.2
    engulf_strict: bool = False
    big_body_lookback: int = 10
    big_body_min_history: int = 10
    bull_close_location_min: float = 0.75
    bear_close_location_max: float = 0.25
    body_position_enabled: bool = False
    buy_body_above_ema_pct: float = 75.0
    sell_body_below_ema_pct: float = 75.0
    body_position_ema_mode: str = "BOTH_EMAS"
    # Per-filter quality flags (all default off; require
    # pattern_quality_filters_enabled=True).
    big_body_historical_baseline_enabled: bool = False
    big_body_close_location_enabled: bool = False
    big_body_body_atr_min: float = 0.5
    pin_bar_quality_enabled: bool = False
    pin_bar_wick_quality_enabled: bool = False
    engulfing_quality_enabled: bool = False
    ema_extension_evidence_enabled: bool = False

    # SignalDecisionEngine stage thresholds / arbitration priority (Phase 3).
    stage_early_adx_min: float = 15.0
    stage_confirmed_adx_min: float = 22.0
    stage_strong_adx_min: float = 25.0
    candidate_method_priority: List[str] = field(
        default_factory=lambda: [
            "CANDLE_PATTERN", "TREND_ENGINE", "BREAKOUT",
            "PULLBACK", "EMA_CROSSOVER", "PATTERN_FREE",
        ]
    )

    # ---- Corrective plan v2 flags (docs/Download change.md__.md §12) ----
    # All default OFF: legacy read-only ranking/reporting behavior is the
    # baseline; each flag releases one independent layer.
    # P0: separate ranking / stability / eligibility / authorization + the
    # entry-only circuit breakers (plan §3/§4).
    decision_gate_v2: bool = False
    # P0/P1: qualified timeframe separate from the research best TF (plan §5).
    qualified_tf_v2: bool = False
    # P1: append-only event ledger with immutable trade IDs (plan §8).
    ledger_v2: bool = False
    # P1: stability switching hysteresis + cooldown + challenger policy (§7).
    stability_hysteresis_v2: bool = False
    # P2: shared indicator cache instrumentation / promotion (plan §9).
    shared_indicator_cache_v2: bool = False
    # ---- Corrective plan v2 knobs (provisional, not validated thresholds) --
    # Minimum closed trades in the rolling window for performance promotion;
    # below this the timeframe/preset reports INSUFFICIENT (plan §5).
    performance_min_closed_trades: int = 20
    performance_min_profit_factor: float = 1.0
    performance_min_expectancy: float = 0.0
    performance_max_loss_streak: int = 5
    # Paper-trading risk defaults (plan §4; configurable, not log-derived).
    risk_per_trade_pct: float = 0.25          # % of allocated strategy capital
    daily_loss_limit_pct: float = 1.0         # realized + worst-case open
    breaker_max_consecutive_losses: int = 3
    breaker_cooldown_minutes: int = 15
    breaker_max_positions: int = 5
    breaker_min_seconds_between_entries: float = 5.0
    # Stability hysteresis (plan §7; test parameters).
    hysteresis_promotion_improvement_pct: float = 10.0
    hysteresis_min_scans_before_promotion: int = 3
    hysteresis_cooldown_minutes: int = 15

    # ---- Section 18 runtime compatibility (LIVE / HISTORICAL / PAPER) ------
    section18_enabled: bool = False
    execution_mode: str = "paper"  # paper | live_bridge
    paper_trading: bool = True
    live_order_execution_enabled: bool = False
    section18_mtf_timeframes: str = "1,2,3,5"
    section18_forming_bars: bool = True
    section18_incremental_indicators: bool = True
    section18_early_entry: bool = True
    section18_early_entry_allow_provisional: bool = True
    section18_early_entry_expiry_bars: int = 3
    section18_signal_registry: bool = True
    section18_latency_monitoring: bool = True
    section18_stale_feed_degradation: bool = True
    section18_operational_metrics: bool = True
    section18_shadow_mode: bool = False
    section18_paper_slippage_points: float = 0.0
    section18_min_warmup_bars: int = 30

    # ---- Reversal-early entries (late-entry fix; see docs/Download reversal.md) ----
    # When enabled, at most one entry per fresh EMA-crossover event is
    # re-instated into the legacy signal path when completed-bar evidence is
    # strong (engulfing/big-body candle, turning slope, not over-extended)
    # and every hard safety gate passes.  Quality filters (trend alignment,
    # volume, market state, regime router) are bypassed for that single bar
    # only.  Expired crossover events can never be revived.
    reversal_early_enabled: bool = False
    # Bars after the crossover during which the event may still fire.
    reversal_max_cross_age_bars: int = 5
    # Min candle body in ATR for the raw-candle evidence fallback.
    reversal_body_atr_min: float = 0.5
    # Min fast-EMA slope (per bar, in ATR) turning in the entry direction.
    reversal_min_slope_atr: float = 0.05
    # Max distance of close from the fast EMA (in ATR) to enter.
    reversal_max_extension_atr: float = 2.5
    # Only the first qualifying bar of a crossover event may enter.
    reversal_one_entry_per_event: bool = True
    # Hard chop veto still blocks reversal-early entries.
    reversal_respect_chop_veto: bool = True
