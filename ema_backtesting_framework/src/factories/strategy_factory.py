from src.strategies import EMAStrategy

class StrategyFactory:
    def create(self, strategy_type: str):
        if (strategy_type or "EMA").upper() == "EMA":
            return EMAStrategy()
        raise ValueError(f"Unsupported strategy: {strategy_type}")
