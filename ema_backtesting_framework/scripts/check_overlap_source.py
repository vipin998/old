"""Determine which bar source the original 15:30 run used for 12:34-14:40 minutes."""
import pandas as pd

WARM = r"exports-reply-old\live_feed_20261111\warmup_1m.csv"
BARS = r"exports-reply-old\live_feed_20261111\bars_1m.csv"
ORIG = r"exports-reply-old\live_feed_20261111\run_153000_all_presets\live_20261111_preset14_Ultra_Tight_Scalp\signals_1min.csv"

w = pd.read_csv(WARM, comment="#")
b = pd.read_csv(BARS, comment="#")
o = pd.read_csv(ORIG, comment="#")[["datetime", "open", "close"]]

for df in (w, b, o):
    df["datetime"] = pd.to_datetime(df["datetime"])

w = w.set_index("datetime")
b = b.set_index("datetime")
o = o.set_index("datetime")

lo = pd.Timestamp("2026-11-11 12:34").tz_localize("Asia/Kolkata")
hi = pd.Timestamp("2026-11-11 14:40").tz_localize("Asia/Kolkata")
w = w[(w.index >= lo) & (w.index <= hi)]
b = b[(b.index >= lo) & (b.index <= hi)]

n = 0
for ts in sorted(w.index.union(b.index)):
    wc = w.loc[ts, "close"] if ts in w.index else None
    bc = b.loc[ts, "close"] if ts in b.index else None
    if wc is None or bc is None or abs(wc - bc) <= 1e-9:
        continue
    n += 1
    orig_close = o.loc[ts, "close"] if ts in o.index else None
    which = "?"
    if orig_close is not None:
        d1 = abs(orig_close - wc); d2 = abs(orig_close - bc)
        which = "WARMUP" if d1 < d2 else "BARS"
    print(f"  {ts.strftime('%H:%M')} warmup_close={wc:.2f} bars_close={bc:.2f} orig_close={orig_close} -> {which}")
print(f"overlap bars where warmup != bars_1m: {n}")
