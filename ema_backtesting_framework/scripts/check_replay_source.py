"""Check replay merged close values at 12:34-14:40 vs warmup and bars sources."""
import pandas as pd

WARM = r"exports-reply-old\live_feed_20261111\warmup_1m.csv"
BARS = r"exports-reply-old\live_feed_20261111\bars_1m.csv"
REPL = r"exports\replay_20261111\feed_backtest\run_153000_preset14\stage5_1m_2m_3m_5m_15m\signals_1min.csv"

w = pd.read_csv(WARM, comment="#")
b = pd.read_csv(BARS, comment="#")
r = pd.read_csv(REPL, comment="#")[["datetime", "open", "close"]]
for df in (w, b, r):
    df["datetime"] = pd.to_datetime(df["datetime"])

w = w.set_index("datetime")["close"]
b = b.set_index("datetime")["close"]
r = r.set_index("datetime")["close"]

lo = pd.Timestamp("2026-11-11 12:34").tz_localize("Asia/Kolkata")
hi = pd.Timestamp("2026-11-11 14:40").tz_localize("Asia/Kolkata")
rwin = r[(r.index >= lo) & (r.index <= hi)]

from_warmup = from_bars = 0
for ts in sorted(rwin.index):
    rc = rwin.loc[ts]
    wc = w.loc[ts] if ts in w.index else None
    bc = b.loc[ts] if ts in b.index else None
    if wc is None or abs(rc - wc) > 1e-9:
        if bc is not None and abs(rc - bc) <= 1e-9:
            from_bars += 1
        else:
            print(f"  {ts.strftime('%H:%M')} replay={rc:.2f} warmup={wc} bars={bc} -> NEITHER/other")
    else:
        from_warmup += 1
print(f"replay used WARMUP on {from_warmup} of {len(rwin)} bars, BARS on {from_bars}")
