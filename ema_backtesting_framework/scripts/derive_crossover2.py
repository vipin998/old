"""Print full bars around original crossover fires, plus candidate condition checks."""
import pandas as pd
import numpy as np

ORIG = r"exports-reply-old\live_feed_20261111\run_153000_all_presets\live_20261111_preset14_Ultra_Tight_Scalp\signals_1min.csv"
cols = ["datetime", "open", "high", "low", "close", "ema_fast", "ema_slow",
        "ema_fast_slope_deg", "ema_slow_slope_deg", "signal", "pattern"]
df = pd.read_csv(ORIG, comment="#")[cols]
df["datetime"] = pd.to_datetime(df["datetime"])

for c in ["open", "high", "low", "close", "ema_fast", "ema_slow"]:
    df[f"{c}_prev"] = df[c].shift(1)

# candidates
df["c_close_x_fast"] = ((df["close"] > df["ema_fast"]) & (df["close_prev"] <= df["ema_fast_prev"])) | \
                       ((df["close"] < df["ema_fast"]) & (df["close_prev"] >= df["ema_fast_prev"]))
df["c_high_x_slow"] = ((df["high"] > df["ema_slow"]) & (df["high_prev"] <= df["ema_slow_prev"])) | \
                      ((df["low"] < df["ema_slow"]) & (df["low_prev"] >= df["ema_slow_prev"]))
df["c_open_x_slow"] = ((df["open"] > df["ema_slow"]) & (df["open_prev"] <= df["ema_slow_prev"])) | \
                      ((df["open"] < df["ema_slow"]) & (df["open_prev"] >= df["ema_slow_prev"]))
df["c_fast_x_slow"] = ((df["ema_fast"] > df["ema_slow"]) & (df["ema_fast_prev"] <= df["ema_slow_prev"])) | \
                      ((df["ema_fast"] < df["ema_slow"]) & (df["ema_fast_prev"] >= df["ema_slow_prev"]))

fire = df["pattern"] == "EMA Crossover"
print(f"{'time':<7} {'o':>8} {'h':>8} {'l':>8} {'c':>8} {'fast':>8} {'slow':>8} "
      f"c_x_fast h/l_x_slow o_x_slow fast_x_slow")
for _, r in df[fire].iterrows():
    t = r["datetime"].strftime("%H:%M")
    print(f"{t:<7} {r['open']:>8.2f} {r['high']:>8.2f} {r['low']:>8.2f} {r['close']:>8.2f} "
          f"{r['ema_fast']:>8.2f} {r['ema_slow']:>8.2f} "
          f"{bool(r['c_close_x_fast'])!s:>8} {bool(r['c_high_x_slow'])!s:>13} "
          f"{bool(r['c_open_x_slow'])!s:>8} {bool(r['c_fast_x_slow'])!s:>11}")

for cand in ["c_close_x_fast", "c_high_x_slow", "c_open_x_slow", "c_fast_x_slow"]:
    fp = int((df[cand] & fire).sum()); fn = int((~df[cand] & fire).sum())
    extra = int((df[cand] & ~fire).sum())
    print(f"\n{cand}: fires covered={fp}/{fire.sum()} missed={fn} extra_bars={extra}")
