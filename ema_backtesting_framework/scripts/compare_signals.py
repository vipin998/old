"""Compare original live-run signals vs replay signals for 2026-11-11 preset14 1min."""
import pandas as pd
import sys

ORIG = r"exports-reply-old\live_feed_20261111\run_153000_all_presets\live_20261111_preset14_Ultra_Tight_Scalp\signals_1min.csv"
REPL = r"exports\replay_20261111\feed_backtest\run_153000_preset14\stage5_1m_2m_3m_5m_15m\signals_1min.csv"

orig = pd.read_csv(ORIG, comment="#")
repl = pd.read_csv(REPL, comment="#")

def norm(df):
    d = df.copy()
    d["datetime"] = pd.to_datetime(d["datetime"])
    d["sig"] = d["signal"].fillna(0).astype(int)
    d["pat"] = d["pattern"].fillna("").astype(str)
    d["ep"] = d["entry_price"].round(6)
    return d.set_index("datetime")

o = norm(orig)
r = norm(repl)
idx = o.index.union(r.index)

print(f"orig rows={len(o)} repl rows={len(r)} common={len(o.index.intersection(r.index))}")
print("\nBars where signal/pattern/entry differ (datetime | orig | repl):")
diffs = []
for ts in sorted(idx):
    a = o.loc[ts] if ts in o.index else None
    b = r.loc[ts] if ts in r.index else None
    sa, pa, ea = (int(a["sig"]), a["pat"], a["ep"]) if a is not None else (None, "MISSING", None)
    sb, pb, eb = (int(b["sig"]), b["pat"], b["ep"]) if b is not None else (None, "MISSING", None)
    if sa != sb or pa != pb or (pd.notna(ea) != pd.notna(eb)) or (pd.notna(ea) and abs(ea - eb) > 1e-4):
        diffs.append(ts)
        print(f"  {ts.strftime('%H:%M')}  ORIG: sig={sa} pat={pa!r} ep={ea}   REPL: sig={sb} pat={pb!r} ep={eb}")

print(f"\nTotal differing bars: {len(diffs)}")
print(f"\nOrig signals: {int(o['sig'].ne(0).sum())}  Repl signals: {int(r['sig'].ne(0).sum())}")
