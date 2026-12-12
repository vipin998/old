import json
import glob
import os
from collections import defaultdict

files = glob.glob(
    r"C:\Users\ADMIN\Desktop\old\ema_backtesting_framework\exports\**\execution_state_*.json",
    recursive=True,
)
stats = defaultdict(lambda: {"n": 0, "w": 0, "l": 0, "pnl": 0.0, "losses": []})
all_trades = []

for f in files:
    try:
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)
    except Exception:
        continue
    for t in d.get("closed_positions", []):
        p = t.get("pattern") or "?"
        r = t.get("realized_pnl") or 0.0
        st = stats[p]
        st["n"] += 1
        st["pnl"] += r
        if r >= 0:
            st["w"] += 1
        else:
            st["l"] += 1
            st["losses"].append((os.path.basename(f), t.get("entry_time"), round(r, 2)))
        all_trades.append((p, r, t.get("entry_time"), os.path.basename(f)))

header = f"{'pattern':20s} {'n':>3s} {'W':>3s} {'L':>3s} {'WR%':>6s} {'NetPnL':>10s} {'AvgWin':>8s} {'AvgLoss':>8s}"
print(header)
print("-" * len(header))
for p, s in sorted(stats.items(), key=lambda kv: -kv[1]["pnl"]):
    wr = 100 * s["w"] / s["n"] if s["n"] else 0
    aw = s["pnl"] / s["w"] if s["w"] else 0
    al = sum(x[2] for x in s["losses"]) / s["l"] if s["l"] else 0
    print(
        f"{p:20s} {s['n']:3d} {s['w']:3d} {s['l']:3d} {wr:6.1f} "
        f"{s['pnl']:10.1f} {aw:8.1f} {al:8.1f}"
    )

print()
print("Total trades:", len(all_trades), "across", len(files), "sessions")
print()

# Per-direction stats
d_stats = defaultdict(lambda: {"n": 0, "w": 0, "pnl": 0.0})
for p, r, _, _ in all_trades:
    d = "BUY-ish" if p.startswith("Bullish") else "SELL-ish" if p.startswith("Bearish") else p
    d_stats[d]["n"] += 1
    d_stats[d]["pnl"] += r
    if r >= 0:
        d_stats[d]["w"] += 1
print(f"{'group':20s} {'n':>3s} {'W':>3s} {'WR%':>6s} {'NetPnL':>10s}")
for d, s in sorted(d_stats.items(), key=lambda kv: -kv[1]["pnl"]):
    wr = 100 * s["w"] / s["n"] if s["n"] else 0
    print(f"{d:20s} {s['n']:3d} {s['w']:3d} {wr:6.1f} {s['pnl']:10.1f}")
