"""Print original signal CSV rows around key crossover fires to derive the formula."""
import pandas as pd

ORIG = r"exports-reply-old\live_feed_20261111\run_153000_all_presets\live_20261111_preset14_Ultra_Tight_Scalp\signals_1min.csv"
cols = ["datetime", "open", "high", "low", "close", "ema_fast", "ema_slow",
        "ema_fast_slope_deg", "ema_slow_slope_deg", "signal", "pattern"]
df = pd.read_csv(ORIG, comment="#")[cols]
df["datetime"] = pd.to_datetime(df["datetime"])

df["f_prev"] = df["ema_fast"].shift(1)
df["s_prev"] = df["ema_slow"].shift(1)
df["fsl_prev"] = df["ema_fast_slope_deg"].shift(1)
df["ssl_prev"] = df["ema_slow_slope_deg"].shift(1)
df["close_prev"] = df["close"].shift(1)

windows = [("09:53", "09:59"), ("10:08", "10:12"), ("10:42", "10:45"),
           ("11:00", "11:03"), ("11:31", "11:34")]
for lo, hi in windows:
    print(f"\n=== {lo}-{hi} ===")
    m = (df["datetime"].dt.strftime("%H:%M") >= lo) & (df["datetime"].dt.strftime("%H:%M") <= hi)
    for _, r in df[m].iterrows():
        t = r["datetime"].strftime("%H:%M")
        print(f"  {t} close={r['close']:.2f} fast={r['ema_fast']:.2f}(prev {r['f_prev']:.2f}) "
              f"slow={r['ema_slow']:.2f}(prev {r['s_prev']:.2f}) "
              f"fsl={r['ema_fast_slope_deg']:+.2f}(prev {r['fsl_prev']:+.2f}) "
              f"ssl={r['ema_slow_slope_deg']:+.2f}(prev {r['ssl_prev']:+.2f}) "
              f"sig={int(r['signal'])} pat={r['pattern']}")
