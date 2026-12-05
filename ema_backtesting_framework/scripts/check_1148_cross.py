"""Fast/slow EMA values around 11:47-11:49 and 10:54-10:56."""
import pandas as pd

ORIG = r"exports-reply-old\live_feed_20261111\run_153000_all_presets\live_20261111_preset14_Ultra_Tight_Scalp\signals_1min.csv"
cols = ["datetime", "close", "ema_fast", "ema_slow", "signal", "pattern"]
df = pd.read_csv(ORIG, comment="#")[cols]
df["datetime"] = pd.to_datetime(df["datetime"])

for lo, hi in [("10:53", "10:57"), ("11:46", "11:50")]:
    print(f"\n=== {lo}-{hi} ===")
    m = (df["datetime"].dt.strftime("%H:%M") >= lo) & (df["datetime"].dt.strftime("%H:%M") <= hi)
    for _, r in df[m].iterrows():
        t = r["datetime"].strftime("%H:%M")
        rel = "F>S" if r["ema_fast"] > r["ema_slow"] else ("F<S" if r["ema_fast"] < r["ema_slow"] else "F=S")
        print(f"  {t} C={r['close']:.2f} F={r['ema_fast']:.3f} S={r['ema_slow']:.3f} {rel} "
              f"sig={int(r['signal'])} pat={r['pattern']}")
