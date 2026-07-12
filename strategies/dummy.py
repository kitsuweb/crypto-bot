from __future__ import annotations

import pandas as pd

from strategies.base import (
    BaseStrategy,
    MarketData,
    StrategySignal,
    StrategySignalModel,
    primary_timeframe,
)


class DummyStrategy(BaseStrategy):
    def __init__(self, name: str = "dummy", weight: float = 1.0) -> None:
        super().__init__(name=name, weight=weight)

    async def analyze(self, data: MarketData) -> StrategySignal:
        df = primary_timeframe(data, "15m")
        if df is None or df.empty:
            return StrategySignalModel(signal=0, confidence=0.0).to_dict()

        last_candle = df.iloc[-1]
        open_price = float(last_candle["open"])
        close_price = float(last_candle["close"])

        if close_price > open_price:
            signal = 1
        elif close_price < open_price:
            signal = -1
        else:
            signal = 0

        return StrategySignalModel(signal=signal, confidence=0.8).to_dict()
