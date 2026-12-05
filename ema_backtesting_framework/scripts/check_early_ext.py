"""Check ext/fsl/ssl for bars 09:31-09:48 and 11:40 in the original data."""
import pandas as pd

ORIG = r"exports-reply-old\live_feed_20261111\run_1530001000_preset14_Ultra_Tight_Scalp\signals_1min.csv"
ORIG = r"exports-reply-old\live_feed_20261111\run_153000_all_presets\live_20261111_preset14_Ultra_Tight_Scalp\signals_1min.csv"
cols = ["datetime", "close", "ema_fast", "ema_slow", "ema_fast_slope_deg",
        "ema_slow_slope_deg", "atr", "signal", "pattern"]
df = pd.read_csv(ORIG, comment="#")[cols]
df["datetime"] = pd.to_datetime(df["datetime"])
df["ext"] = (df["close"] - df["ema_fast"]) / df["atr"]

for lo, hi in [("09:30", "09:49"), ("11:38", "11:42")]:
    print(f"\n=== {lo}-{hi} ===")
    m = (df["datetime"].dt.strftime("%H:%M") >= lo) & (df["datetime"].dt.strftime("%H:%M") <= hi)
    for _, r in df[m].iterrows():
        t = r["datetime"].strftime("%H:%M")
        print(f"  {t} C={r['close']:.2f} F={r['ema_fast']:.2f} fsl={r['ema_fast_slope_deg']:+.1f} "
              f"ssl={r['ema_slow_slope_deg']:+.1f} ext={r['ext']:+.3f} sig={int(r['signal'])} pat={r['pattern']}")
