from __future__ import annotations

import logging

import pandas as pd

from strategies.base import (
    BaseStrategy,
    MarketData,
    StrategySignal,
    StrategySignalModel,
    primary_timeframe,
)


logger = logging.getLogger(__name__)


class BreakoutStrategy(BaseStrategy):
    def __init__(
        self,
        name: str = "Breakout",
        weight: float = 1.0,
        period: int = 20,
    ) -> None:
        super().__init__(name=name, weight=weight)
        self.period = period

    async def analyze(self, data: MarketData) -> StrategySignal:
        df = primary_timeframe(data, "15m")
        if df is None:
            return StrategySignalModel(signal=0, confidence=0.0).to_dict()
        df = df.dropna().copy()
        if len(df) < self.period:
            logger.warning(
                "%s: not enough candles for breakout analysis (got=%s, need>=%s).",
                self.name,
                len(df),
                self.period,
            )
            return StrategySignalModel(signal=0, confidence=0.0).to_dict()

        try:
            max_series = df["high"].rolling(window=self.period).max()
            min_series = df["low"].rolling(window=self.period).min()

            current_close = float(df["close"].iloc[-1])
            last_max = float(max_series.iloc[-1])
            last_min = float(min_series.iloc[-1])
            current_volume = float(df["volume"].iloc[-1])
            mean_volume = float(df["volume"].tail(20).mean())
            volume_confirmed = mean_volume > 0 and current_volume > mean_volume * 1.05

            if pd.isna(last_max) or pd.isna(last_min):
                logger.warning("%s: breakout indicator values contain NaN.", self.name)
                return StrategySignalModel(signal=0, confidence=0.0).to_dict()

            if not volume_confirmed:
                logger.info(
                    "%s HOLD: breakout rejected by low volume (current=%.4f mean20=%.4f).",
                    self.name,
                    current_volume,
                    mean_volume,
                )
                return StrategySignalModel(signal=0, confidence=0.0).to_dict()

            if current_close >= last_max:
                return StrategySignalModel(signal=1, confidence=0.85).to_dict()

            if current_close <= last_min:
                return StrategySignalModel(signal=-1, confidence=0.85).to_dict()

            return StrategySignalModel(signal=0, confidence=0.0).to_dict()
        except Exception:
            logger.exception("%s: analyze failed.", self.name)
            return StrategySignalModel(signal=0, confidence=0.0).to_dict()
