"""Check where EMA/close/open diffs occur: morning (pre-12:34) vs afternoon."""
import pandas as pd

ORIG = r"exports-reply-old\live_feed_20261111\run_153000_all_presets\live_20261111_preset14_Ultra_Tight_Scalp\signals_1min.csv"
REPL = r"exports\replay_20261111\feed_backtest\run_153000_preset14\stage5_1m_2m_3m_5m_15m\signals_1min.csv"

cols = ["datetime", "open", "close", "ema_fast", "ema_slow", "atr"]
o = pd.read_csv(ORIG, comment="#")[cols]
r = pd.read_csv(REPL, comment="#")[cols]
for df in (o, r):
    df["datetime"] = pd.to_datetime(df["datetime"])
m = o.merge(r, on="datetime", suffixes=("_o", "_r"))

cut = pd.Timestamp("2026-11-11 12:34").tz_localize("Asia/Kolkata")
for c in ["open", "close", "ema_fast", "ema_slow", "atr"]:
    d = (m[f"{c}_o"] - m[f"{c}_r"]).abs()
    morning = (m["datetime"] < cut) & (d > 1e-9)
    afternoon = (m["datetime"] >= cut) & (d > 1e-9)
    print(f"{c}: morning diffs={int(morning.sum())} afternoon diffs={int(afternoon.sum())}")
    if morning.any():
        print("  morning rows:", [t.strftime('%H:%M') for t in m.loc[morning, "datetime"]][:15])
