"""Quantify EMA differences between original and replay signal CSVs."""
import pandas as pd

ORIG = r"exports-reply-old\live_feed_20261111\run_153000_all_presets\live_20261111_preset14_Ultra_Tight_Scalp\signals_1min.csv"
REPL = r"exports\replay_20261111\feed_backtest\run_153000_preset14\stage5_1m_2m_3m_5m_15m\signals_1min.csv"

cols = ["datetime", "open", "close", "ema_fast", "ema_slow", "atr"]
o = pd.read_csv(ORIG, comment="#")[cols]
r = pd.read_csv(REPL, comment="#")[cols]
o["datetime"] = pd.to_datetime(o["datetime"])
r["datetime"] = pd.to_datetime(r["datetime"])
m = o.merge(r, on="datetime", suffixes=("_o", "_r"))

for c in ["open", "close", "ema_fast", "ema_slow", "atr"]:
    d = (m[f"{c}_o"] - m[f"{c}_r"]).abs()
    nz = (d > 0)
    print(f"{c}: rows differ={int(nz.sum())}/{len(m)}  maxdiff={d.max():.3e}  "
          f"meandiff={d[nz].mean() if nz.any() else 0:.3e}")

# show the biggest EMA diffs with times
m["d"] = (m["ema_fast_o"] - m["ema_fast_r"]).abs()
top = m.nlargest(8, "d")
print("\nBiggest ema_fast diffs:")
for _, row in top.iterrows():
    print(f"  {row['datetime'].strftime('%H:%M')} orig={row['ema_fast_o']:.6f} repl={row['ema_fast_r']:.6f} diff={row['d']:.6f}")

# where are the diffs located (time ranges)
m["hm"] = m["datetime"].dt.strftime("%H:%M")
nz_mask = (m["ema_fast_o"] - m["ema_fast_r"]).abs() > 1e-9
groups = []
for idx in m[nz_mask].index:
    groups.append(m.loc[idx, "hm"])
print(f"\nDiff rows: {groups[:40]}")
