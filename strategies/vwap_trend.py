from __future__ import annotations

import logging

import numpy as np

from strategies.base import (
    BaseStrategy,
    MarketData,
    StrategySignal,
    StrategySignalModel,
    primary_timeframe,
)

logger = logging.getLogger(__name__)


class VWAPTrendStrategy(BaseStrategy):
    """
    Подтверждающий фильтр тренда:
    - close > VWAP и volume > mean(volume, 20) -> LONG (+0.2)
    - close < VWAP и volume > mean(volume, 20) -> SHORT (+0.2)
    """

    def __init__(
        self,
        name: str = "VWAPTrend",
        weight: float = 1.0,
        volume_window: int = 20,
        confirmation_confidence: float = 0.2,
    ) -> None:
        super().__init__(name=name, weight=weight)
        self.volume_window = int(volume_window)
        self.confirmation_confidence = float(confirmation_confidence)

    async def analyze(self, data: MarketData) -> StrategySignal:
        df = primary_timeframe(data, "15m")
        if df is None:
            return StrategySignalModel(signal=0, confidence=0.0).to_dict()

        work = df.dropna().copy()
        if len(work) < max(self.volume_window, 5):
            return StrategySignalModel(signal=0, confidence=0.0).to_dict()

        try:
            high = work["high"].to_numpy(dtype=np.float64)
            low = work["low"].to_numpy(dtype=np.float64)
            close = work["close"].to_numpy(dtype=np.float64)
            volume = work["volume"].to_numpy(dtype=np.float64)

            typical = (high + low + close) / 3.0
            pv = typical * volume
            cvol = np.cumsum(volume)
            cpv = np.cumsum(pv)
            if cvol[-1] <= 0:
                return StrategySignalModel(signal=0, confidence=0.0).to_dict()
            vwap = cpv[-1] / cvol[-1]

            vol_avg = float(work["volume"].tail(self.volume_window).mean())
            vol_ok = vol_avg > 0 and float(volume[-1]) > vol_avg
            if not vol_ok:
                return StrategySignalModel(signal=0, confidence=0.0).to_dict()

            px = float(close[-1])
            if px > vwap:
                return StrategySignalModel(
                    signal=1, confidence=self.confirmation_confidence
                ).to_dict()
            if px < vwap:
                return StrategySignalModel(
                    signal=-1, confidence=self.confirmation_confidence
                ).to_dict()
            return StrategySignalModel(signal=0, confidence=0.0).to_dict()
        except Exception:
            logger.exception("%s: analyze failed.", self.name)
            return StrategySignalModel(signal=0, confidence=0.0).to_dict()
