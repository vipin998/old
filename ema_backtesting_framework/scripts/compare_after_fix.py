"""Compare original vs fixed-replay signals: data columns + signal diffs."""
import pandas as pd

ORIG = r"exports-reply-old\live_feed_20261111\run_153000_all_presets\live_20261111_preset14_Ultra_Tight_Scalp\signals_1min.csv"
REPL = r"exports\replay_20261111\feed_backtest\run_153000_preset14_1\stage5_1m_2m_3m_5m_15m\signals_1min.csv"

cols = ["datetime", "open", "close", "ema_fast", "ema_slow", "atr", "signal", "pattern"]
o = pd.read_csv(ORIG, comment="#")[cols]
r = pd.read_csv(REPL, comment="#")[cols]
for df in (o, r):
    df["datetime"] = pd.to_datetime(df["datetime"])
m = o.merge(r, on="datetime", suffixes=("_o", "_r"))

for c in ["open", "close", "ema_fast", "ema_slow", "atr"]:
    d = (m[f"{c}_o"] - m[f"{c}_r"]).abs()
    print(f"{c}: rows differ={(d > 1e-9).sum()}/{len(m)}  maxdiff={d.max():.3e}")

# signal-level diffs
diffs = 0
details = []
for _, row in m.iterrows():
    so, sr = int(row["signal_o"]), int(row["signal_r"])
    po = str(row["pattern_o"]) if pd.notna(row["pattern_o"]) else ""
    pr = str(row["pattern_r"]) if pd.notna(row["pattern_r"]) else ""
    if so != sr or po != pr:
        diffs += 1
        details.append(f"  {row['datetime'].strftime('%H:%M')} ORIG: {so} {po!r}  REPL: {sr} {pr!r}")

print(f"\nsignal/pattern differing bars: {diffs}")
for line in details:
    print(line)
print(f"\nOrig signals={int((o['signal']!=0).sum())} Repl signals={int((r['signal']!=0).sum())}")

# five-loss cluster check
print("\n=== Five-loss cluster in NEW replay trades ===")
import glob
trades = glob.glob(r"exports\replay_20261111\feed_backtest\run_153000_preset14_1\**\trades_1min.csv", recursive=True)
if trades:
    t = pd.read_csv(trades[0], comment="#")
    for tgt in ["10:56", "11:16", "11:33", "11:40", "11:48"]:
        hit = t[t["entry_time"].str.startswith(f"2026-11-11 {tgt}")]
        if hit.empty:
            print(f"  {tgt}: NOT FOUND")
        else:
            row = hit.iloc[0]
            print(f"  {tgt}: {row['trade_type']} {row['entry_price']:.2f} qty={int(row['quantity'])} "
                  f"pat={row['pattern']} exit={row['exit_time'][11:16]} pnl={row['pnl']:.2f}")
