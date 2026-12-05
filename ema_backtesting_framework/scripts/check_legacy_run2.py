"""Check htf2 in the new replay signals + find the trades file properly."""
import pandas as pd
import glob

REPL = glob.glob(r"exports\replay_20261111\feed_backtest\run_153000_preset14_1\**\signals_1min.csv", recursive=True)
print("signals files:", REPL)
df = pd.read_csv(REPL[0], comment="#")
print("columns:", [c for c in df.columns][:22])
df["datetime"] = pd.to_datetime(df["datetime"])
m = (df["datetime"].dt.strftime("%H:%M") >= "14:45") & (df["datetime"].dt.strftime("%H:%M") <= "15:10")
print(df[m][["datetime", "htf2_trend", "signal", "pattern"]].to_string(index=False))

tr = glob.glob(r"exports\replay_20261111\feed_backtest\run_153000_preset14_1\**\trades_1min.csv", recursive=True)
print("\ntrades files:", tr)
t = pd.read_csv(tr[0], comment="#")
print("total trades:", len(t))
for tgt in ["10:56", "11:16", "11:33", "11:40", "11:48"]:
    hit = t[t["entry_time"].str.startswith(f"2026-11-11 {tgt}")]
    if hit.empty:
        print(f"  {tgt}: NOT FOUND")
    else:
        row = hit.iloc[0]
        print(f"  {tgt}: {row['trade_type']} {row['entry_price']:.2f} pat={row['pattern']} "
              f"exit={row['exit_time'][11:16]} pnl={row['pnl']:.2f}")
