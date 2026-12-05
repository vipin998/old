"""Print full neighborhoods around morning crossover fires."""
import pandas as pd

ORIG = r"exports-reply-old\live_feed_20261111\run_153000_all_presets\live_20261111_preset14_Ultra_Tight_Scalp\signals_1min.csv"
cols = ["datetime", "open", "high", "low", "close", "ema_fast", "ema_slow",
        "ema_fast_slope_deg", "ema_slow_slope_deg", "signal", "pattern"]
df = pd.read_csv(ORIG, comment="#")[cols]
df["datetime"] = pd.to_datetime(df["datetime"])
df = df.sort_values("datetime").reset_index(drop=True)

windows = [("09:54", "10:00"), ("10:08", "10:13"), ("10:41", "10:46"), ("11:00", "11:04"), ("11:30", "11:35")]
for lo, hi in windows:
    print(f"\n=== {lo}-{hi} ===")
    m = (df["datetime"].dt.strftime("%H:%M") >= lo) & (df["datetime"].dt.strftime("%H:%M") <= hi)
    for _, r in df[m].iterrows():
        t = r["datetime"].strftime("%H:%M")
        hf = "H>F" if r["high"] > r["ema_fast"] else "h<f"
        lf = "L>F" if r["low"] > r["ema_fast"] else "l<f"
        hs = "H>S" if r["high"] > r["ema_slow"] else "h<s"
        ls = "L>S" if r["low"] > r["ema_slow"] else "l<s"
        print(f"  {t} O={r['open']:.2f} H={r['high']:.2f} L={r['low']:.2f} C={r['close']:.2f} "
              f"F={r['ema_fast']:.2f} S={r['ema_slow']:.2f} | {hf} {lf} {hs} {ls} "
              f"sig={int(r['signal'])} pat={r['pattern']}")
