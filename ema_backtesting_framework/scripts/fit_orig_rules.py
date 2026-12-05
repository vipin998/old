"""Brute-force fit of the original entry rules from the original signals CSV.

Builds ~40 candidate bar features (incl. one-bar lags) and scores each for
precision/recall against the observed 'Strong Trend' and 'EMA Crossover' fires.
"""
import pandas as pd
import numpy as np
from itertools import combinations

ORIG = r"exports-reply-old\live_feed_20261111\run_153000_all_presets\live_20261111_preset14_Ultra_Tight_Scalp\signals_1min.csv"
cols = ["datetime", "open", "high", "low", "close", "ema_fast", "ema_slow",
        "ema_fast_slope_deg", "ema_slow_slope_deg", "atr", "signal", "pattern"]
df = pd.read_csv(ORIG, comment="#")[cols]
df["datetime"] = pd.to_datetime(df["datetime"])
df = df.sort_values("datetime").reset_index(drop=True)

F = {}
C, H, L, O = df["close"], df["high"], df["low"], df["open"]
Fa, Sl = df["ema_fast"], df["ema_slow"]
FSL, SSL = df["ema_fast_slope_deg"], df["ema_slow_slope_deg"]
A = df["atr"]

# state features
F["close>fast"] = C > Fa
F["close>slow"] = C > Sl
F["fsl>0"] = FSL > 0
F["ssl>0"] = SSL > 0
F["fsl>ssl"] = FSL > SSL
F["fsl_accel"] = FSL > FSL.shift(1)
F["ssl_accel"] = SSL > SSL.shift(1)
F["close>prevclose"] = C > C.shift(1)
F["close>prevhigh"] = C > H.shift(1)
F["high>prevhigh"] = H > H.shift(1)
F["low>prevlow"] = L > L.shift(1)
F["bullish_bar"] = C > O
F["bearish_bar"] = C < O
F["ext_long<=1"] = (C - Fa) / A <= 1
F["ext_long<=0.5"] = (C - Fa) / A <= 0.5
F["ext_short<=1"] = (Fa - C) / A <= 1
F["ext_short<=0.5"] = (Fa - C) / A <= 0.5
F["fsl>20"] = FSL > 20
F["fsl>30"] = FSL > 30
F["fsl>39"] = FSL > 39
F["ssl>20"] = SSL > 20
F["ssl>30"] = SSL > 30

# cross-event features (bar t)
prev = lambda s: s.shift(1)
F["c_x_fast"] = ((C > Fa) & (prev(C) <= prev(Fa))) | ((C < Fa) & (prev(C) >= prev(Fa)))
F["c_x_slow"] = ((C > Sl) & (prev(C) <= prev(Sl))) | ((C < Sl) & (prev(C) >= prev(Sl)))
F["fast_x_slow"] = ((Fa > Sl) & (prev(Fa) <= prev(Sl))) | ((Fa < Sl) & (prev(Fa) >= prev(Sl)))
F["high_x_fast"] = ((H > Fa) & (prev(H) <= prev(Fa))) | ((H < Fa) & (prev(H) >= prev(Fa)))
F["low_x_fast"] = ((L > Fa) & (prev(L) <= prev(Fa))) | ((L < Fa) & (prev(L) >= prev(Fa)))
F["high_x_slow"] = ((H > Sl) & (prev(H) <= prev(Sl))) | ((H < Sl) & (prev(H) >= prev(Sl)))
F["low_x_slow"] = ((L > Sl) & (prev(L) <= prev(Sl))) | ((L < Sl) & (prev(L) >= prev(Sl)))

# lag-1 versions of the most promising cross events (fire at t given event at t-1)
for name in ["c_x_fast", "c_x_slow", "fast_x_slow", "high_x_fast", "low_x_fast"]:
    F[f"lag1_{name}"] = F[name].shift(1).fillna(False)

feat = pd.DataFrame(F)
feat["is_strong"] = df["pattern"].astype(str) == "Strong Trend"
feat["is_cross"] = df["pattern"].astype(str) == "EMA Crossover"
feat["long"] = df["signal"] > 0
feat["short"] = df["signal"] < 0

def score(feature, target):
    x = feat[feature].fillna(False)
    tp = int((x & target).sum()); fp = int((x & ~target).sum())
    fn = int((~x & target).sum())
    rec = tp / (tp + fn) if tp + fn else 0
    pre = tp / (tp + fp) if tp + fp else 0
    return tp, fp, fn, rec, pre

for label, tgt, side in [
    ("Strong Trend LONG", feat["is_strong"] & feat["long"], feat["long"]),
    ("Strong Trend SHORT", feat["is_strong"] & feat["short"], feat["short"]),
    ("EMA Crossover LONG", feat["is_cross"] & feat["long"], feat["long"]),
    ("EMA Crossover SHORT", feat["is_cross"] & feat["short"], feat["short"]),
]:
    print(f"\n=== {label} (fires={int(tgt.sum())}) ===")
    rows = []
    for f in feat.columns.difference(["is_strong", "is_cross", "long", "short"]):
        tp, fp, fn, rec, pre = score(f, tgt)
        rows.append((f, tp, fp, fn, round(rec, 2), round(pre, 2)))
    rows.sort(key=lambda r: (-r[4], -r[5]))
    for f, tp, fp, fn, rec, pre in rows[:12]:
        print(f"  {f:<18} tp={tp:>3} fp={fp:>4} fn={fn:>3} rec={rec:.2f} prec={pre:.2f}")
