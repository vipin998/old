"""Verify legacy replay cluster trades against the original at full precision."""
import pandas as pd

ORIG = r"exports-reply-old\live_feed_20261111\run_153000_all_presets\live_20261111_preset14_Ultra_Tight_Scalp\trades_1min.csv"
REPL = r"exports\replay_20261111\feed_backtest\run_153000_preset14_1\stage5_1m_2m_3m_5m_15m\trades_1min.csv"

o = pd.read_csv(ORIG, comment="#")
r = pd.read_csv(REPL, comment="#")

targets = ["10:56", "11:16", "11:33", "11:40", "11:48"]
print(f"{'target':<7} {'status':<28} details")
for tgt in targets:
    oh = o[o["entry_time"].str.startswith(f"2026-11-11 {tgt}")]
    rh = r[r["entry_time"].str.startswith(f"2026-11-11 {tgt}")]
    if oh.empty:
        print(f"{tgt:<7} {'ORIG MISSING?!':<28}")
        continue
    a = oh.iloc[0]
    if rh.empty:
        print(f"{tgt:<7} {'NOT REPRODUCED':<28} orig: {a['trade_type']} @{a['entry_price']:.2f} {a['pattern']}")
        continue
    b = rh.iloc[0]
    same_ep = abs(a["entry_price"] - b["entry_price"]) < 1e-9
    same_xp = abs(a["exit_price"] - b["exit_price"]) < 1e-9
    same_pnl = abs(a["pnl"] - b["pnl"]) < 1e-6
    same_exit = str(a["exit_time"]) == str(b["exit_time"])
    same_pat = str(a["pattern"]) == str(b["pattern"])
    ok = same_ep and same_xp and same_pnl and same_exit and same_pat
    print(f"{tgt:<7} {'BIT-EXACT' if ok else 'DIFFERS':<28} "
          f"ep={same_ep} xp={same_xp} exit_t={same_exit} pnl={same_pnl} pat={same_pat} "
          f"[{a['trade_type']} {a['pattern']} pnl {a['pnl']:.4f}]")
