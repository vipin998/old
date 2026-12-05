"""Verify legacy_entry_mode + htf2 + crossover_min_slope in isolation."""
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
    min_slope_degrees=39.0, pattern_free_strength_mult=1.0,
    pattern_free_max_extension_atr=0.0,
    pattern_free_allowed_timeframes=["1min"],
    crossover_min_slope=60.0, require_htf2_alignment=True,
    legacy_entry_mode=True,
    allow_crossover_entry=True, allow_pattern_free_entry=True,
    use_atr_sl_tp=True, atr_sl_mult=0.5, atr_tp_mult=0.75,
    risk_reward_ratio=1.5, high_winrate_mode=True,
    allow_long=True, allow_short=True,
    live_feed_persist_ticks=False, live_feed_persist_bars=False,
)
out = EMAStrategy().generate_signals(data.copy(), cfg)
sig = out["signal"].fillna(0).astype(int)
pat = out["pattern"].fillna("").astype(str)
t = out["datetime"].dt.strftime("%H:%M")

print("cluster bars (legacy in isolation):")
for bar in ["10:55", "10:56", "10:57", "11:15", "11:16", "11:33", "11:40", "11:48", "11:49", "11:59"]:
    m = t == bar
    print(f"  {bar}: sig={int(sig[m].iloc[0])} pat={pat[m].iloc[0]!r}")

sells_before_15 = ((sig < 0) & (t < "15:01")).sum()
print(f"\nSELL signals before 15:01: {sells_before_15}")
print(f"SELL signals after 15:00: {int((sig < 0).sum()) - sells_before_15}")
