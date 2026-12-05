"""Check is_warmup column around the no-trade window."""
import pandas as pd

ORIG = r"exports-reply-old\live_feed_20261111\run_153000_all_presets\live_20261111_preset14_Ultra_Tight_Scalp\signals_1min.csv"
cols = ["datetime", "close", "is_warmup", "is_partial_session", "is_forming",
        "signal", "pattern"]
df = pd.read_csv(ORIG, comment="#")[cols]
df["datetime"] = pd.to_datetime(df["datetime"])

for lo, hi in [("10:50", "10:58"), ("11:46", "11:53"), ("12:09", "12:16"),
               ("14:55", "15:06")]:
    print(f"\n=== {lo}-{hi} ===")
    m = (df["datetime"].dt.strftime("%H:%M") >= lo) & (df["datetime"].dt.strftime("%H:%M") <= hi)
    for _, r in df[m].iterrows():
        t = r["datetime"].strftime("%H:%M")
        print(f"  {t} warmup={r['is_warmup']} partial={r['is_partial_session']} "
              f"forming={r['is_forming']} sig={int(r['signal'])} pat={r['pattern']}")

# count signals by is_warmup value
print("\nsignals by is_warmup:")
print(df[df["signal"] != 0].groupby("is_warmup").size())
