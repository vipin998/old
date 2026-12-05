"""Print htf columns around stubborn bars."""
import pandas as pd

ORIG = r"exports-reply-old\live_feed_20261111\run_153000_all_presets\live_20261111_preset14_Ultra_Tight_Scalp\signals_1min.csv"
cols = ["datetime", "close", "htf_trend", "htf_slope", "htf_strength",
        "htf2_trend", "htf2_slope", "htf2_strength",
        "ema_fast_slope_deg", "ema_slow_slope_deg", "atr", "signal", "pattern"]
df = pd.read_csv(ORIG, comment="#")[cols]
df["datetime"] = pd.to_datetime(df["datetime"])
df = df.sort_values("datetime").reset_index(drop=True)

for lo, hi in [("09:55", "10:00"), ("10:08", "10:13"), ("12:10", "12:17")]:
    print(f"\n=== {lo}-{hi} ===")
    m = (df["datetime"].dt.strftime("%H:%M") >= lo) & (df["datetime"].dt.strftime("%H:%M") <= hi)
    for _, r in df[m].iterrows():
        t = r["datetime"].strftime("%H:%M")
        print(f"  {t} C={r['close']:.2f} htf={int(r['htf_trend'])} htf_slope={r['htf_slope']:.2f} "
              f"htf_str={r['htf_strength']:.3f} htf2={int(r['htf2_trend'])} htf2_slope={r['htf2_slope']:.2f} "
              f"fsl={r['ema_fast_slope_deg']:+.1f} ssl={r['ema_slow_slope_deg']:+.1f} "
              f"sig={int(r['signal'])} pat={r['pattern']}")
