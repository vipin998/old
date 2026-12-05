"""Pair/triple combination search for the original entry rules."""
import pandas as pd
import numpy as np
from itertools import combinations

ORIG = r"exports-reply-old\live_feed_20261111\run_153000_all_presets\live_20261111_preset14_Ultra_Tight_Scalp\signals_1min.csv"
cols = ["datetime", "open", "high", "low", "close", "ema_fast", "ema_slow",
        "ema_fast_slope_deg", "ema_slow_slope_deg", "atr", "signal", "pattern"]
df = pd.read_csv(ORIG, comment="#")[cols]
df["datetime"] = pd.to_datetime(df["datetime"])
df = df.sort_values("datetime").reset_index(drop=True)

C, H, L, O = df["close"], df["high"], df["low"], df["open"]
Fa, Sl = df["ema_fast"], df["ema_slow"]
FSL, SSL = df["ema_fast_slope_deg"], df["ema_slow_slope_deg"]
A = df["atr"]
prev = lambda s: s.shift(1)

F = {}
F["close>fast"] = C > Fa
F["close<fast"] = C < Fa
F["close>slow"] = C > Sl
F["close<slow"] = C < Sl
F["fsl>0"] = FSL > 0
F["fsl<0"] = FSL < 0
F["ssl>0"] = SSL > 0
F["ssl<0"] = SSL < 0
F["fsl_rising"] = FSL > prev(FSL)
F["fsl_falling"] = FSL < prev(FSL)
F["ssl_rising"] = SSL > prev(SSL)
F["ssl_falling"] = SSL < prev(SSL)
F["bullish_bar"] = C > O
F["bearish_bar"] = C < O
F["close>prevclose"] = C > prev(C)
F["close<prevclose"] = C < prev(C)
F["high>prevhigh"] = H > prev(H)
F["low<prevlow"] = L < prev(L)
F["low>prevlow"] = L > prev(L)
F["close<prevlow"] = C < prev(L)
F["close>prevhigh"] = C > prev(H)
F["open<prevlow"] = O < prev(L)
F["open>prevhigh"] = O > prev(H)
F["fsl>ssl"] = FSL > SSL
F["fsl<ssl"] = FSL < SSL
F["c_x_fast"] = ((C > Fa) & (prev(C) <= prev(Fa))) | ((C < Fa) & (prev(C) >= prev(Fa)))
F["c_x_slow"] = ((C > Sl) & (prev(C) <= prev(Sl))) | ((C < Sl) & (prev(C) >= prev(Sl)))
F["fast_x_slow"] = ((Fa > Sl) & (prev(Fa) <= prev(Sl))) | ((Fa < Sl) & (prev(Fa) >= prev(Sl)))
F["fsl_x_0"] = ((FSL > 0) & (prev(FSL) <= 0)) | ((FSL < 0) & (prev(FSL) >= 0))
F["ssl_x_0"] = ((SSL > 0) & (prev(SSL) <= 0)) | ((SSL < 0) & (prev(SSL) >= 0))
F["low_x_fast"] = ((L > Fa) & (prev(L) <= prev(Fa))) | ((L < Fa) & (prev(L) >= prev(Fa)))
F["high_x_fast"] = ((H > Fa) & (prev(H) <= prev(Fa))) | ((H < Fa) & (prev(H) >= prev(Fa)))
F["low_x_slow"] = ((L > Sl) & (prev(L) <= prev(Sl))) | ((L < Sl) & (prev(L) >= prev(Sl)))
F["high_x_slow"] = ((H > Sl) & (prev(H) <= prev(Sl))) | ((H < Sl) & (prev(H) >= prev(Sl)))
F["extL"] = (C - Fa) / A
F["extS"] = (Fa - C) / A

feat = pd.DataFrame(F)
feat["is_strong"] = df["pattern"].astype(str) == "Strong Trend"
feat["is_cross"] = df["pattern"].astype(str) == "EMA Crossover"
feat["long"] = df["signal"] > 0
feat["short"] = df["signal"] < 0

base_cols = [c for c in feat.columns if c not in ("is_strong", "is_cross", "long", "short", "extL", "extS")]

def combo_score(combo, target, universe_cols):
    x = pd.Series(True, index=feat.index)
    for c in combo:
        x = x & feat[c].fillna(False)
    tp = int((x & target).sum()); fp = int((x & ~target).sum()); fn = int((~x & target).sum())
    rec = tp / (tp + fn) if tp + fn else 0
    pre = tp / (tp + fp) if tp + fp else 0
    return tp, fp, fn, rec, pre

targets = [
    ("Strong Trend LONG", feat["is_strong"] & feat["long"]),
    ("Strong Trend SHORT", feat["is_strong"] & feat["short"]),
    ("EMA X LONG", feat["is_cross"] & feat["long"]),
    ("EMA X SHORT", feat["is_cross"] & feat["short"]),
]

for label, tgt in targets:
    print(f"\n=== {label} (fires={int(tgt.sum())}) ===")
    results = []
    for combo in combinations(base_cols, 2):
        tp, fp, fn, rec, pre = combo_score(combo, tgt, base_cols)
        results.append(("&".join(combo), tp, fp, fn, rec, pre))
    results.sort(key=lambda r: (-r[4], -r[5], r[2]))
    for name, tp, fp, fn, rec, pre in results[:10]:
        print(f"  {name:<38} tp={tp:>3} fp={fp:>4} fn={fn:>3} rec={rec:.2f} prec={pre:.2f}")

    # triples built from the top 8 pair features
    best_pairs = [r[0] for r in results[:8]]
    atoms = sorted({a for p in best_pairs for a in p.split("&")})
    triples = []
    for combo in combinations(atoms, 3):
        tp, fp, fn, rec, pre = combo_score(combo, tgt, base_cols)
        triples.append(("&".join(combo), tp, fp, fn, rec, pre))
    triples.sort(key=lambda r: (-r[4], -r[5], r[2]))
    print("  top triples:")
    for name, tp, fp, fn, rec, pre in triples[:6]:
        print(f"  {name:<38} tp={tp:>3} fp={fp:>4} fn={fn:>3} rec={rec:.2f} prec={pre:.2f}")
