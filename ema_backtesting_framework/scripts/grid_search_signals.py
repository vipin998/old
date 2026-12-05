"""Grid-search strategy configs against the original signal set."""
import pandas as pd
import numpy as np
import itertools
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

cluster = {"10:56", "11:16", "11:33", "11:40", "11:48"}
times = data["datetime"].dt.strftime("%H:%M")
is_cluster = times.isin(cluster)

def run_cfg(min_slope, ext_cap, accel, trend_bars):
    cfg = BacktestConfig(
        symbol="NIFTY",
        start_date="2026-11-06", end_date="2026-11-11",
        live_mode=True, today_only=True,
        timeframe=TimeFrame.M1,
        min_slope_degrees=min_slope,
        pattern_free_strength_mult=1.0,
        pattern_free_max_extension_atr=ext_cap,
        pattern_free_allowed_timeframes=["1min"],
        slope_acceleration_lookback=accel,
        min_trend_bars=trend_bars,
        crossover_min_slope=60.0,
        require_htf2_alignment=True,
        allow_crossover_entry=True,
        allow_pattern_free_entry=True,
        use_atr_sl_tp=True, atr_sl_mult=0.5, atr_tp_mult=0.75,
        risk_reward_ratio=1.5, high_winrate_mode=True,
        allow_long=True, allow_short=True,
        live_feed_persist_ticks=False, live_feed_persist_bars=False,
    )
    out = EMAStrategy().generate_signals(data.copy(), cfg)
    return out

results = []
for min_slope, ext_cap, accel, trend_bars in itertools.product(
        [39, 40, 45], [0.0, 0.5, 0.8, 1.5, 3.0], [0, 3], [0, 1, 2]):
    try:
        out = run_cfg(min_slope, ext_cap, accel, trend_bars)
        sig = out["signal"].fillna(0).astype(int).values
        pat = out["pattern"].fillna("").astype(str).values
        osig = orig_sig.values
        opat = orig_pat.values
        # match: same sign and same label
        match = (sig == osig) & (pat == opat)
        tp = int((match & (osig != 0)).sum())
        fn = int(((osig != 0) & ~match).sum())
        fp = int(((sig != 0) & ~match).sum())
        cluster_hits = int((is_cluster.values & match).sum())
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0
        results.append((f1, cluster_hits, tp, fp, fn, min_slope, ext_cap, accel, trend_bars))
    except Exception as exc:
        results.append((-1, 0, 0, 0, 0, min_slope, ext_cap, accel, trend_bars))
        import traceback
        traceback.print_exc()

results.sort(reverse=True)
print(f"{'f1':>6} {'clust':>5} {'tp':>4} {'fp':>4} {'fn':>4}  min_sl ext  accel  trend")
for f1, ch, tp, fp, fn, ms, ec, ac, tb in results[:20]:
    print(f"{f1:>6.3f} {ch:>5} {tp:>4} {fp:>4} {fn:>4}  {ms:>5} {ec:>4} {ac:>6} {tb:>5}")
