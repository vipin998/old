"""Check htf columns and slope relationships at original crossover fires."""
import pandas as pd

ORIG = r"exports-reply-old\live_feed_20261111\run_153000_all_presets\live_20261111_preset14_Ultra_Tight_Scalp\signals_1min.csv"
cols = ["datetime", "close", "ema_fast", "ema_slow", "htf_trend", "htf_slope",
        "htf_strength", "htf2_trend", "htf2_slope", "htf2_strength",
        "ema_fast_slope_deg", "ema_slow_slope_deg", "signal", "pattern"]
df = pd.read_csv(ORIG, comment="#")[cols]
df["datetime"] = pd.to_datetime(df["datetime"])
df = df.sort_values("datetime").reset_index(drop=True)

df["htf_trend_prev"] = df["htf_trend"].shift(1)
df["htf2_trend_prev"] = df["htf2_trend"].shift(1)
df["fsl_prev"] = df["ema_fast_slope_deg"].shift(1)
df["ssl_prev"] = df["ema_slow_slope_deg"].shift(1)

fire = df["pattern"] == "EMA Crossover"
print(f"{'time':<7} {'htf':>3} {'htf_prev':>8} {'htf2':>4} {'htf2_prev':>9} {'fsl':>7} {'fsl_prev':>8} {'ssl':>7} {'ssl_prev':>8}")
for _, r in df[fire].iterrows():
    t = r["datetime"].strftime("%H:%M")
    print(f"{t:<7} {int(r['htf_trend']):>3} {int(r['htf_trend_prev']):>8} {int(r['htf2_trend']):>4} "
          f"{int(r['htf2_trend_prev']):>9} {r['ema_fast_slope_deg']:>+7.1f} {r['fsl_prev']:>+8.1f} "
          f"{r['ema_slow_slope_deg']:>+7.1f} {r['ssl_prev']:>+8.1f}")

# where does htf_trend flip?
flips = df[df["htf_trend"] != df["htf_trend_prev"]]
print("\nhtf_trend flips:")
for _, r in flips.iterrows():
    print(f"  {r['datetime'].strftime('%H:%M')} {int(r['htf_trend_prev'])}->{int(r['htf_trend'])} fired={r['pattern']=='EMA Crossover'}")
