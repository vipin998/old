import json
import glob
import os
from collections import defaultdict

base = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "exports")
files = sorted(glob.glob(os.path.join(base, "replay_*", "feed_backtest", "execution_state_*.json")))

sl_by_pattern = defaultdict(lambda: [0, 0.0])
sl_by_hour = defaultdict(lambda: [0, 0.0])
sl_by_direction = defaultdict(lambda: [0, 0.0])
sl_by_tf = defaultdict(lambda: [0, 0.0])
day_detail = []

for f in files:
    with open(f, encoding="utf-8") as fh:
        data = json.load(fh)
    day = os.path.basename(f).replace("execution_state_", "").replace(".json", "")
    for pos in data.get("closed_positions", []):
        rp = float(pos.get("realized_pnl", 0.0))
        reason = pos.get("exit_reason", "?")
        if reason == "Stop loss":
            sl_by_pattern[pos.get("pattern", "?")][0] += 1
            sl_by_pattern[pos.get("pattern", "?")][1] += rp
            et = str(pos.get("entry_time", ""))
            sl_by_hour[et[11:13]][0] += 1
            sl_by_hour[et[11:13]][1] += rp
            sl_by_direction[str(pos.get("direction", "?"))][0] += 1
            sl_by_direction[str(pos.get("direction", "?"))][1] += rp
            sl_by_tf[str(pos.get("best_tf", "?"))][0] += 1
            sl_by_tf[str(pos.get("best_tf", "?"))][1] += rp
    if day in ("2026-10-22", "2026-10-23"):
        day_detail.append((day, data))

print("=== Stop-losses by pattern ===")
for k, (c, p) in sorted(sl_by_pattern.items(), key=lambda x: x[1][1]):
    print(f"{k:28s} n={c:4d} pnl={p:9.2f} avg={p/c:7.2f}")

print()
print("=== Stop-losses by entry hour ===")
for k, (c, p) in sorted(sl_by_hour.items()):
    print(f"{k}:00 n={c:4d} pnl={p:9.2f}")

print()
print("=== Stop-losses by direction ===")
for k, (c, p) in sorted(sl_by_direction.items(), key=lambda x: x[1][1]):
    print(f"{k:6s} n={c:4d} pnl={p:9.2f}")

print()
print("=== Stop-losses by best_tf ===")
for k, (c, p) in sorted(sl_by_tf.items(), key=lambda x: x[1][1]):
    print(f"{k:6s} n={c:4d} pnl={p:9.2f}")

print()
print("=== 2026-10-22 (worst day) trade detail ===")
for day, data in day_detail:
    print(f"--- {day} realized_pnl={data.get('realized_pnl')} ---")
    for pos in data.get("closed_positions", []):
        print(
            f"  {pos.get('entry_time')[11:16]} {pos.get('direction'):4s} "
            f"in={pos.get('entry_price'):9.2f} out={pos.get('exit_price'):9.2f} "
            f"reason={pos.get('exit_reason'):14s} pnl={float(pos.get('realized_pnl',0)):8.2f} "
            f"pattern={pos.get('pattern')} tf={pos.get('best_tf')}"
        )
