"""Print EMA fast/slow + slopes around key bars from both signal CSVs."""
import pandas as pd

ORIG = r"exports-reply-old\live_feed_20261111\run_153000_all_presets\live_20261111_preset14_Ultra_Tight_Scalp\signals_1min.csv"
REPL = r"exports\replay_20261111\feed_backtest\run_153000_preset14\stage5_1m_2m_3m_5m_15m\signals_1min.csv"

cols = ["datetime", "ema_fast", "ema_slow", "ema_fast_slope_deg", "ema_slow_slope_deg", "signal", "pattern"]

o = pd.read_csv(ORIG, comment="#")[cols]
r = pd.read_csv(REPL, comment="#")[cols]
o["datetime"] = pd.to_datetime(o["datetime"]).dt.strftime("%H:%M")
r["datetime"] = pd.to_datetime(r["datetime"]).dt.strftime("%H:%M")

def show(df, start, end, label):
    m = (df["datetime"] >= start) & (df["datetime"] <= end)
    print(f"--- {label} ---")
    for _, row in df[m].iterrows():
        print(f"  {row['datetime']} fast={row['ema_fast']:.2f} slow={row['ema_slow']:.2f} "
              f"fslope={row['ema_fast_slope_deg']:.2f} sslope={row['ema_slow_slope_deg']:.2f} "
              f"sig={int(row['signal'])} pat={row['pattern']}")

show(o, "10:55", "11:16", "ORIGINAL")
show(r, "10:55", "11:16", "REPLAY")

# verify EMA columns identical across the whole day
ef = (o["ema_fast"].round(10) != r["ema_fast"].round(10)).sum()
es = (o["ema_slow"].round(10) != r["ema_slow"].round(10)).sum()
print(f"\nEMA fast mismatches across day: {ef} | EMA slow mismatches: {es} | rows={len(o)}")
