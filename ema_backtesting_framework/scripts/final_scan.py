import json
import glob
import os
from collections import defaultdict

base = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "exports")
files = sorted(glob.glob(os.path.join(base, "replay_*", "feed_backtest", "execution_state_*.json")))

days = []
total_pnl = 0.0
wins = 0
losses = 0
skipped = 0
reason_stats = defaultdict(lambda: [0, 0.0, 0])
preset_stats = defaultdict(lambda: [0, 0.0, 0])
tf_stats = defaultdict(lambda: [0, 0.0, 0])

for f in files:
    try:
        with open(f, encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception as e:
        print(f"ERROR {f}: {e}")
        continue
    day = os.path.basename(f).replace("execution_state_", "").replace(".json", "")
    if data.get("skipped_day"):
        skipped += 1
        days.append((day, 0.0, 0, 0, len(data.get("closed_positions", [])), "SKIP"))
        continue
    pnl = float(data.get("realized_pnl", 0.0))
    wc = int(data.get("win_count", 0))
    lc = int(data.get("loss_count", 0))
    label = data.get("signal_info", {}).get("label", "?")
    days.append((day, pnl, wc, lc, len(data.get("closed_positions", [])), label[:22]))
    total_pnl += pnl
    wins += wc
    losses += lc
    for pos in data.get("closed_positions", []):
        rp = float(pos.get("realized_pnl", 0.0))
        reason = pos.get("exit_reason", "?")
        preset = pos.get("label", "?")
        tf = str(pos.get("best_tf", "?"))
        reason_stats[reason][0] += 1
        reason_stats[reason][1] += rp
        reason_stats[reason][2] += 1 if rp > 0 else 0
        preset_stats[preset][0] += 1
        preset_stats[preset][1] += rp
        preset_stats[preset][2] += 1 if rp > 0 else 0
        tf_stats[tf][0] += 1
        tf_stats[tf][1] += rp
        tf_stats[tf][2] += 1 if rp > 0 else 0

n = wins + losses
print(f"Files scanned: {len(files)}  |  skipped days: {skipped}")
print(f"Total realized_pnl: {total_pnl:.2f}  wins={wins} losses={losses} winrate={wins/n*100 if n else 0:.1f}%")
print()
print("=== Per-day (day, pnl, w, l, closed, preset) ===")
for row in days:
    print(f"{row[0]}: pnl={row[1]:8.2f}  w={row[2]} l={row[3]} closed={row[4]:2d}  {row[5]}")

print()
print("=== By exit reason ===")
for k, (c, p, w) in sorted(reason_stats.items(), key=lambda x: -x[1][1]):
    print(f"{k:22s} n={c:4d} pnl={p:9.2f} wins={w}")

print()
print("=== By preset ===")
for k, (c, p, w) in sorted(preset_stats.items(), key=lambda x: -x[1][1]):
    print(f"{k:28s} n={c:4d} pnl={p:9.2f} wins={w}")

print()
print("=== By timeframe ===")
for k, (c, p, w) in sorted(tf_stats.items(), key=lambda x: -x[1][1]):
    print(f"{k:6s} n={c:4d} pnl={p:9.2f} wins={w}")
