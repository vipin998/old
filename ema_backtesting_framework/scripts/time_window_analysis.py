import json
import glob
import os
from collections import defaultdict

base = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "exports")
files = sorted(glob.glob(os.path.join(base, "replay_*", "feed_backtest", "execution_state_*.json")))

win = defaultdict(lambda: [0, 0.0])  # 15-min window -> [n, pnl]
for f in files:
    with open(f, encoding="utf-8") as fh:
        d = json.load(fh)
    for p in d.get("closed_positions", []):
        et = str(p.get("entry_time", ""))
        if len(et) < 16:
            continue
        hh, mm = int(et[11:13]), int(et[14:16])
        slot = f"{hh:02d}:{mm//15*15:02d}"
        rp = float(p.get("realized_pnl", 0))
        w = win[slot]
        w[0] += 1
        w[1] += rp

print("=== PnL by 15-min entry slot ===")
total = 0.0
for slot in sorted(win):
    n, p = win[slot]
    total += p
    print(f"{slot}-{slot[:2]}:{int(slot[3:])+14:02d} n={n:3d} pnl={p:9.2f}")

print(f"\nTotal: {total:.2f}")

print("\n=== Cumulative if we skip from session open ===")
slots = sorted(win)
cum = 0.0
for s in slots:
    cum += win[s][1]
    if s < "11:00":
        print(f"skip <= {s}: removed pnl={cum:9.2f} -> new total would be {total-cum:9.2f}")
