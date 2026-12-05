"""Where does htf2_trend flip in the ORIGINAL and the REPLAY data?"""
import pandas as pd

ORIG = r"exports-reply-old\live_feed_20261111\run_153000_all_presets\live_20261111_preset14_Ultra_Tight_Scalp\signals_1min.csv"
REPL = r"exports\replay_20261111\feed_backtest\run_153000_preset14_1\stage5_1m_2m_3m_5m_15m\signals_1min.csv"

for path, name in [(ORIG, "ORIG"), (REPL, "REPL")]:
    df = pd.read_csv(path, comment="#")
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.sort_values("datetime").reset_index(drop=True)
    h2 = df["htf2_trend"].fillna(0).astype(int)
    flips = df[h2 != h2.shift(1)]
    print(f"{name} htf2 flips:")
    for _, r in flips.iterrows():
        prev = h2.iloc[r.name - 1] if r.name > 0 else 0
        print(f"  {r['datetime'].strftime('%H:%M')}: {prev}->{int(r['htf2_trend'])}")
    # counts
    print(f"  htf2=-1 bars: {int((h2 == -1).sum())} / {len(df)}")
