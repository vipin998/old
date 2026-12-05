"""Debug one grid config."""
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
import sys, os
sys.path.insert(0, os.path.abspath("."))
from src.models import BacktestConfig, TimeFrame
from src.strategies.ema_strategy import EMAStrategy

ORIG = r"exports-reply-old\live_feed_20261111\run_153000_all_presets\live_20261111_preset14_Ultra_Tight_Scalp\signals_1min.csv"
cols = ["datetime", "open", "high", "low", "close", "volume", "volume_quality",
        "htf_trend", "htf_slope", "htf_strength", "htf2_trend", "htf2_slope", "htf2_strength",
        "signal", "pattern"]
data = pd.read_csv(ORIG, comment="#")[cols]
data["datetime"] = pd.to_datetime(data["datetime"])
data = data.drop(columns=["signal", "pattern"])

cfg = BacktestConfig(
    symbol="NIFTY", start_date="2026-11-06", end_date="2026-11-11",
    live_mode=True, today_only=True, timeframe=TimeFrame.M1,
    min_slope_degrees=45, pattern_free_strength_mult=1.0,
    pattern_free_max_extension_atr=3.0, pattern_free_allowed_timeframes=["1min"],
    slope_acceleration_lookback=3, min_trend_bars=2,
    crossover_min_slope=60.0, require_htf2_alignment=True,
    allow_crossover_entry=True, allow_pattern_free_entry=True,
    use_atr_sl_tp=True, atr_sl_mult=0.5, atr_tp_mult=0.75,
    risk_reward_ratio=1.5, high_winrate_mode=True,
    allow_long=True, allow_short=True,
    live_feed_persist_ticks=False, live_feed_persist_bars=False,
)
try:
    out = EMAStrategy().generate_signals(data.copy(), cfg)
    print("OK", len(out), int((out["signal"].fillna(0) != 0).sum()))
except Exception as exc:
    import traceback
    traceback.print_exc()
