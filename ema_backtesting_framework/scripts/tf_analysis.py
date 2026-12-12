import json
import glob
import os
from collections import defaultdict

base = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "exports")
files = sorted(glob.glob(os.path.join(base, "replay_*", "feed_backtest", "execution_state_*.json")))

tf_stats = defaultdict(lambda: [0, 0.0, 0, 0])  # tf -> [n, pnl, wins, sls]
for f in files:
    with open(f, encoding="utf-8") as fh:
        d = json.load(fh)
    for p in d.get("closed_positions", []):
        tf = str(p.get("best_tf", "?"))
        rp = float(p.get("realized_pnl", 0))
        s = tf_stats[tf]
        s[0] += 1
        s[1] += rp
        if rp > 0:
            s[2] += 1
        if p.get("exit_reason") == "Stop loss":
            s[3] += 1

print("=== All trades by best_tf ===")
for k, (n, p, w, sl) in sorted(tf_stats.items(), key=lambda x: -x[1][1]):
    print(f"{k:6s} n={n:4d} pnl={p:9.2f} wins={w:3d} sls={sl:3d}")

# 09:00 hour breakdown
print()
print("=== 09:00-09:59 hour breakdown ===")
hour = defaultdict(lambda: [0, 0.0, 0])
for f in files:
    with open(f, encoding="utf-8") as fh:
        d = json.load(fh)
    for p in d.get("closed_positions", []):
        et = str(p.get("entry_time", ""))
        hh = et[11:13]
        if hh != "09":
            continue
        rp = float(p.get("realized_pnl", 0))
        h = hour[p.get("pattern", "?")]
        h[0] += 1
        h[1] += rp
        if rp > 0:
            h[2] += 1
for k, (n, p, w) in sorted(hour.items(), key=lambda x: x[1][1]):
    print(f"{k:24s} n={n:3d} pnl={p:8.2f} wins={w}")
