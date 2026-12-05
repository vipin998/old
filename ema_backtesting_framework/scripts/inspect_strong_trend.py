"""Print slope/extension/regime values at diverging Strong Trend bars."""
import pandas as pd

ORIG = r"exports-reply-old\live_feed_20261111\run_153000_all_presets\live_20261111_preset14_Ultra_Tight_Scalp\signals_1min.csv"
REPL = r"exports\replay_20261111\feed_backtest\run_153000_preset14\stage5_1m_2m_3m_5m_15m\signals_1min.csv"

cols = ["datetime", "close", "atr", "ema_fast", "ema_slow",
        "ema_fast_slope_deg", "ema_slow_slope_deg", "signal", "pattern"]

def load(p):
    d = pd.read_csv(p, comment="#")[cols]
    d["datetime"] = pd.to_datetime(d["datetime"])
    d["ext_long"] = (d["close"] - d["ema_fast"]) / d["atr"]
    d["ext_short"] = (d["ema_fast"] - d["close"]) / d["atr"]
    return d.set_index("datetime")

o, r = load(ORIG), load(REPL)
lo = pd.Timestamp("2026-11-11 11:44").tz_localize("Asia/Kolkata")
hi = pd.Timestamp("2026-11-11 12:16").tz_localize("Asia/Kolkata")

print(f"{'time':<7} {'C':>8} {'F':>8} {'fsl':>7} {'ssl':>7} {'extL':>6} {'extS':>6} {'orig':>4} {'repl':>4}")
for ts in sorted(o.index[(o.index >= lo) & (o.index <= hi)]):
    a, b = o.loc[ts], r.loc[ts]
    print(f"{ts.strftime('%H:%M'):<7} {a['close']:>8.2f} {a['ema_fast']:>8.2f} "
          f"{a['ema_fast_slope_deg']:>7.2f} {a['ema_slow_slope_deg']:>7.2f} "
          f"{a['ext_long']:>6.3f} {a['ext_short']:>6.3f} "
          f"{int(a['signal']):>4} {int(b['signal']):>4}  "
          f"orig_pat={a['pattern']} repl_pat={b['pattern']}")
