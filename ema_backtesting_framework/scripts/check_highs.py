"""Check close-vs-prev-high at Strong Trend BUY fire bars and near-miss bars."""
import pandas as pd

ORIG = r"exports-reply-old\live_feed_20261111\run_153000_all_presets\live_20261111_preset14_Ultra_Tight_Scalp\signals_1min.csv"
cols = ["datetime", "open", "high", "low", "close", "ema_fast", "ema_slow",
        "ema_fast_slope_deg", "ema_slow_slope_deg", "atr", "signal", "pattern"]
df = pd.read_csv(ORIG, comment="#")[cols]
df["datetime"] = pd.to_datetime(df["datetime"])
df = df.sort_values("datetime").reset_index(drop=True)

windows = [("10:54", "11:00"), ("11:46", "11:51"), ("12:09", "12:16"), ("14:55", "15:00")]
for lo, hi in windows:
    print(f"\n=== {lo}-{hi} ===")
    m = (df["datetime"].dt.strftime("%H:%M") >= lo) & (df["datetime"].dt.strftime("%H:%M") <= hi)
    rows = df[m]
    for i, (_, r) in enumerate(rows.iterrows()):
        t = r["datetime"].strftime("%H:%M")
        prev = rows.iloc[i - 1] if i > 0 else None
        above_prev_high = "C>PH" if prev is not None and r["close"] > prev["high"] else ""
        new_low = "L<PL" if prev is not None and r["low"] < prev["low"] else ""
        ext = (r["close"] - r["ema_fast"]) / r["atr"]
        print(f"  {t} O={r['open']:.2f} H={r['high']:.2f} L={r['low']:.2f} C={r['close']:.2f} "
              f"fsl={r['ema_fast_slope_deg']:+.1f} ssl={r['ema_slow_slope_deg']:+.1f} ext={ext:+.2f} "
              f"{above_prev_high} {new_low} sig={int(r['signal'])} pat={r['pattern']}")
