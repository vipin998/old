from src.application import Application

if __name__ == "__main__":
    print()
    print("=== EMA 9/15 Backtesting Framework ===")
    print("[1] Backtesting (historical data)")
    print("[2] Replay live pipeline on a past date (market closed)")
    choice = input("Choose [1/2] default 1: ").strip() or "1"

    app = Application()
    if choice == "2":
        app.run_replay_menu()
    else:
        app.run_timeframe_optimization()
