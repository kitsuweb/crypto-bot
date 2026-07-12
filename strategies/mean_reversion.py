from __future__ import annotations

import logging

import pandas as pd
import pandas_ta  # noqa: F401  # activates DataFrame.ta accessor

from strategies.base import (
    BaseStrategy,
    MarketData,
    StrategySignal,
    StrategySignalModel,
    primary_timeframe,
)


logger = logging.getLogger(__name__)


class MeanReversionStrategy(BaseStrategy):
    def __init__(
        self,
        name: str = "MeanReversion",
        weight: float = 1.0,
        rsi_period: int = 14,
        bb_period: int = 20,
        bb_std: float = 2.0,
    ) -> None:
        super().__init__(name=name, weight=weight)
        self.rsi_period = rsi_period
        self.bb_period = bb_period
        self.bb_std = bb_std

    async def analyze(self, data: MarketData) -> StrategySignal:
        df = primary_timeframe(data, "15m")
        if df is None:
            return StrategySignalModel(signal=0, confidence=0.0).to_dict()
        df = df.dropna().copy()
        min_len = max(30, self.rsi_period + 2)
        if len(df) < min_len:
            logger.warning(
                "%s: not enough candles for analysis (got=%s, need>=%s).",
                self.name,
                len(df),
                min_len,
            )
            return StrategySignalModel(signal=0, confidence=0.0).to_dict()

        try:
            rsi_series = df.ta.rsi(length=self.rsi_period)

            if rsi_series is None:
                logger.warning("%s: failed to calculate RSI.", self.name)
                return StrategySignalModel(signal=0, confidence=0.0).to_dict()

            last_rsi = float(rsi_series.iloc[-1])
            last_price = float(df["close"].iloc[-1])
            current_volume = float(df["volume"].iloc[-1])
            mean_volume = float(df["volume"].tail(20).mean())
            volume_confirmed = mean_volume > 0 and current_volume > mean_volume * 1.2

            if pd.isna(last_rsi):
                logger.warning("%s: RSI is NaN.", self.name)
                return StrategySignalModel(signal=0, confidence=0.0).to_dict()

            if last_rsi < 30:
                if not volume_confirmed:
                    logger.info(
                        "%s HOLD: long rejected by low volume (current=%.4f mean20=%.4f).",
                        self.name,
                        current_volume,
                        mean_volume,
                    )
                    return StrategySignalModel(signal=0, confidence=0.0).to_dict()
                confidence = 0.85
                logger.info(
                    "%s LONG | rsi=%.2f price=%.4f confidence=%.2f",
                    self.name,
                    last_rsi,
                    last_price,
                    confidence,
                )
                return StrategySignalModel(signal=1, confidence=confidence).to_dict()

            if last_rsi > 70:
                if not volume_confirmed:
                    logger.info(
                        "%s HOLD: short rejected by low volume (current=%.4f mean20=%.4f).",
                        self.name,
                        current_volume,
                        mean_volume,
                    )
                    return StrategySignalModel(signal=0, confidence=0.0).to_dict()
                confidence = 0.85
                logger.info(
                    "%s SHORT | rsi=%.2f price=%.4f confidence=%.2f",
                    self.name,
                    last_rsi,
                    last_price,
                    confidence,
                )
                return StrategySignalModel(signal=-1, confidence=confidence).to_dict()

            logger.info("%s HOLD | rsi=%.2f", self.name, last_rsi)
            return StrategySignalModel(signal=0, confidence=0.0).to_dict()
        except Exception:
            logger.exception("%s: analyze failed.", self.name)
            return StrategySignalModel(signal=0, confidence=0.0).to_dict()
