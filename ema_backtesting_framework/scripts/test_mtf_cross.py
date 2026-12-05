"""Test MTF cross hypotheses: 1m close vs 1h-EMA, and 1m EMA9 vs 1h EMA."""
import pandas as pd
import numpy as np

ORIG = r"exports-reply-old\live_feed_20261111\run_153000_all_presets\live_20261111_preset14_Ultra_Tight_Scalp\signals_1min.csv"
cols = ["datetime", "open", "high", "low", "close", "ema_fast", "ema_slow",
        "ema_fast_slope_deg", "ema_slow_slope_deg", "signal", "pattern"]
df = pd.read_csv(ORIG, comment="#")[cols]
df["datetime"] = pd.to_datetime(df["datetime"])
df = df.sort_values("datetime").reset_index(drop=True)

# 1h resample (right-closed, label right) using only completed 1m bars
h = df.set_index("datetime").resample("1h", closed="right", label="right").agg(
    {"open": "first", "high": "max", "low": "min", "close": "last"}
).dropna()
h["ema9"] = h["close"].ewm(span=9, adjust=False).mean()
h["ema15"] = h["close"].ewm(span=15, adjust=False).mean()

# map htf ema to each 1m bar: the htf value known at that 1m time (only from CLOSED htf bars)
def asof_map(series):
    out = {}
    prev_val = np.nan
    for ts, v in series.items():
        out[ts] = prev_val  # known as of the moment the htf bar closes? or next bar
        prev_val = v
    return out

# simpler: attach each htf EMA to the 1m bars that FOLLOW the htf close
# (correct approach: for each 1m bar, use the last htf bar that closed strictly before it)
htf9 = np.full(len(df), np.nan); htf15 = np.full(len(df), np.nan)
for i, ts in enumerate(df["datetime"]):
    prior = h[h.index < ts]
    if not prior.empty:
        htf9[i] = prior["ema9"].iloc[-1]
        htf15[i] = prior["ema15"].iloc[-1]
df["htf9"] = htf9
df["htf15"] = htf15

C = df["close"]
df["c_x_htf9"] = ((C > df["htf9"]) & (C.shift(1) <= df["htf9"].shift(1))) | \
                 ((C < df["htf9"]) & (C.shift(1) >= df["htf9"].shift(1)))
df["c_x_htf15"] = ((C > df["htf15"]) & (C.shift(1) <= df["htf15"].shift(1))) | \
                  ((C < df["htf15"]) & (C.shift(1) >= df["htf15"].shift(1)))

for label, mask in [("EMA X SHORT", (df["pattern"] == "EMA Crossover") & (df["signal"] < 0)),
                    ("EMA X LONG", (df["pattern"] == "EMA Crossover") & (df["signal"] > 0))]:
    fires = df[mask]
    for col in ["c_x_htf9", "c_x_htf15"]:
        tp = int((df[col].fillna(False) & mask).sum())
        print(f"{label} vs {col}: covered {tp}/{len(fires)} fires")
    print("  fire bars and their c_x_htf9/c_x_htf15:")
    for _, r in fires.iterrows():
        print(f"    {r['datetime'].strftime('%H:%M')} htf9={r['htf9']:.1f} htf15={r['htf15']:.1f} "
              f"c={r['close']:.2f} x9={bool(r['c_x_htf9'])} x15={bool(r['c_x_htf15'])}")
