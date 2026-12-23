from abc import ABC, abstractmethod

class MarketDataRepository(ABC):
    @abstractmethod
    def fetch_data(self, config):
        raise NotImplementedError
