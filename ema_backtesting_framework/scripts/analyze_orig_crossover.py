"""Analyze original crossover signal rows: derive the firing condition."""
import pandas as pd

ORIG = r"exports-reply-old\live_feed_20261111\run_153000_all_presets\live_20261111_preset14_Ultra_Tight_Scalp\signals_1min.csv"

cols = ["datetime", "open", "high", "low", "close", "ema_fast", "ema_slow",
        "ema_fast_slope_deg", "ema_slow_slope_deg", "signal", "pattern", "entry_price"]
df = pd.read_csv(ORIG, comment="#")[cols]
df["datetime"] = pd.to_datetime(df["datetime"])
df = df.sort_values("datetime").reset_index(drop=True)

# fast/slow relationship and cross events
df["fast_above"] = df["ema_fast"] > df["ema_slow"]
df["fast_below"] = df["ema_fast"] < df["ema_slow"]
df["cross_up"] = df["fast_above"] & ~df["fast_above"].shift(1).fillna(False)
df["cross_dn"] = df["fast_below"] & ~df["fast_below"].shift(1).fillna(False)

xo = df[df["pattern"] == "EMA Crossover"]
print("ORIGINAL EMA Crossover signals:")
print(f"{'time':<7} {'close':>9} {'fast':>9} {'slow':>9} {'fslope':>7} {'sslope':>7} cross_up cross_dn prev_above sig")
for _, r in xo.iterrows():
    t = r["datetime"].strftime("%H:%M")
    pa = df["fast_above"].shift(1).iloc[r.name]
    print(f"{t:<7} {r['close']:>9.2f} {r['ema_fast']:>9.2f} {r['ema_slow']:>9.2f} "
          f"{r['ema_fast_slope_deg']:>7.2f} {r['ema_slow_slope_deg']:>7.2f} "
          f"{str(bool(r['cross_up'])):>7} {str(bool(r['cross_dn'])):>8} {str(bool(pa)):>10} {int(r['signal'])}")

# For comparison: all raw cross bars (what the current code would fire)
allcross = df[df["cross_up"] | df["cross_dn"]]
print("\nALL raw cross bars (current-code fires):")
for _, r in allcross.iterrows():
    print(f"  {r['datetime'].strftime('%H:%M')} cross_up={bool(r['cross_up'])} cross_dn={bool(r['cross_dn'])}")
