import json
import glob
import os
from collections import defaultdict

base = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "exports")
files = sorted(glob.glob(os.path.join(base, "replay_*", "feed_backtest", "execution_state_*.json")))

preset_day = defaultdict(float)
preset_tf = defaultdict(lambda: [0, 0.0, 0])  # preset -> tf: [n, pnl, wins]
for f in files:
    with open(f, encoding="utf-8") as fh:
        d = json.load(fh)
    day = os.path.basename(f).replace("execution_state_", "").replace(".json", "")
    label = d.get("signal_info", {}).get("label", "?")
    preset_day[(day, label)] = float(d.get("realized_pnl", 0))
    for p in d.get("closed_positions", []):
        rp = float(p.get("realized_pnl", 0))
        tf = str(p.get("best_tf", "?"))
        s = preset_tf[(label, tf)]
        s[0] += 1
        s[1] += rp
        if rp > 0:
            s[2] += 1

print("=== Preset x timeframe (n, pnl, wins) ===")
for (label, tf), (n, p, w) in sorted(preset_tf.items(), key=lambda x: x[0][0]):
    print(f"{label:26s} {tf:6s} n={n:3d} pnl={p:9.2f} wins={w:2d}")

print()
print("=== Trend Runner daily PnL ===")
for (day, label), p in sorted(preset_day.items()):
    if "Trend Runner" in label:
        print(f"{day} pnl={p:9.2f}")

print()
print("=== Trend Ignition daily PnL ===")
for (day, label), p in sorted(preset_day.items()):
    if "Trend Ignition" in label:
        print(f"{day} pnl={p:9.2f}")
