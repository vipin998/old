"""Detail cluster hits for the best grid config, at signal level."""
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
orig_sig = data["signal"].fillna(0).astype(int)
orig_pat = data["pattern"].fillna("").astype(str)
data = data.drop(columns=["signal", "pattern"])

def run(min_slope, ext_cap, accel, trend):
    cfg = BacktestConfig(
        symbol="NIFTY", start_date="2026-11-06", end_date="2026-11-11",
        live_mode=True, today_only=True, timeframe=TimeFrame.M1,
        min_slope_degrees=min_slope, pattern_free_strength_mult=1.0,
        pattern_free_max_extension_atr=ext_cap,
        pattern_free_allowed_timeframes=["1min"],
        slope_acceleration_lookback=accel, min_trend_bars=trend,
        crossover_min_slope=60.0, require_htf2_alignment=True,
        allow_crossover_entry=True, allow_pattern_free_entry=True,
        use_atr_sl_tp=True, atr_sl_mult=0.5, atr_tp_mult=0.75,
        risk_reward_ratio=1.5, high_winrate_mode=True,
        allow_long=True, allow_short=True,
        live_feed_persist_ticks=False, live_feed_persist_bars=False,
    )
    return EMAStrategy().generate_signals(data.copy(), cfg)

out = run(39, 3.0, 0, 0)
sig = out["signal"].fillna(0).astype(int)
pat = out["pattern"].fillna("").astype(str)
t = out["datetime"].dt.strftime("%H:%M")

print("Cluster comparison (orig vs fitted):")
for bar in ["10:55", "10:56", "10:57", "11:15", "11:16", "11:33", "11:40", "11:48", "11:49", "11:59"]:
    m = t == bar
    o = f"{int(orig_sig[m].iloc[0])}/{orig_pat[m].iloc[0]}"
    n = f"{int(sig[m].iloc[0])}/{pat[m].iloc[0]}"
    mark = "  <-- CLUSTER" if bar in {"10:56", "11:16", "11:33", "11:40", "11:48"} else ""
    print(f"  {bar}: orig={o:<22} fitted={n:<22}{mark}")
