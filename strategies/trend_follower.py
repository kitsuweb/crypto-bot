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


class TrendFollowerStrategy(BaseStrategy):
    def __init__(
        self,
        name: str = "TrendFollower",
        weight: float = 1.0,
        fast_ema: int = 9,
        slow_ema: int = 21,
    ) -> None:
        super().__init__(name=name, weight=weight)
        self.fast_ema = fast_ema
        self.slow_ema = slow_ema

    async def analyze(self, data: MarketData) -> StrategySignal:
        df = primary_timeframe(data, "15m")
        if df is None:
            return StrategySignalModel(signal=0, confidence=0.0).to_dict()
        df = df.dropna().copy()
        min_candles = max(self.slow_ema + 1, 20)
        if len(df) < min_candles:
            logger.warning(
                "%s: not enough candles for EMA crossover (got=%s, need>=%s).",
                self.name,
                len(df),
                min_candles,
            )
            return StrategySignalModel(signal=0, confidence=0.0).to_dict()

        try:
            fast_series = df.ta.ema(length=self.fast_ema)
            slow_series = df.ta.ema(length=self.slow_ema)

            if fast_series is None or slow_series is None:
                logger.warning("%s: failed to calculate EMA series.", self.name)
                return StrategySignalModel(signal=0, confidence=0.0).to_dict()

            previous_fast = float(fast_series.iloc[-2])
            previous_slow = float(slow_series.iloc[-2])
            current_fast = float(fast_series.iloc[-1])
            current_slow = float(slow_series.iloc[-1])
            current_volume = float(df["volume"].iloc[-1])
            mean_volume = float(df["volume"].tail(20).mean())
            volume_confirmed = mean_volume > 0 and current_volume > mean_volume * 1.2

            if pd.isna(previous_fast) or pd.isna(previous_slow):
                logger.warning("%s: previous EMA values contain NaN.", self.name)
                return StrategySignalModel(signal=0, confidence=0.0).to_dict()

            if pd.isna(current_fast) or pd.isna(current_slow):
                logger.warning("%s: current EMA values contain NaN.", self.name)
                return StrategySignalModel(signal=0, confidence=0.0).to_dict()

            if previous_fast <= previous_slow and current_fast > current_slow:
                if not volume_confirmed:
                    logger.info(
                        "%s HOLD: long crossover rejected by low volume (current=%.4f mean20=%.4f).",
                        self.name,
                        current_volume,
                        mean_volume,
                    )
                    return StrategySignalModel(signal=0, confidence=0.0).to_dict()
                logger.info(
                    "%s LONG crossover | prev_fast=%.4f prev_slow=%.4f current_fast=%.4f current_slow=%.4f",
                    self.name,
                    previous_fast,
                    previous_slow,
                    current_fast,
                    current_slow,
                )
                return StrategySignalModel(signal=1, confidence=0.96).to_dict()

            if previous_fast >= previous_slow and current_fast < current_slow:
                if not volume_confirmed:
                    logger.info(
                        "%s HOLD: short crossover rejected by low volume (current=%.4f mean20=%.4f).",
                        self.name,
                        current_volume,
                        mean_volume,
                    )
                    return StrategySignalModel(signal=0, confidence=0.0).to_dict()
                logger.info(
                    "%s SHORT crossover | prev_fast=%.4f prev_slow=%.4f current_fast=%.4f current_slow=%.4f",
                    self.name,
                    previous_fast,
                    previous_slow,
                    current_fast,
                    current_slow,
                )
                return StrategySignalModel(signal=-1, confidence=0.96).to_dict()

            logger.info(
                "%s HOLD | prev_fast=%.4f prev_slow=%.4f current_fast=%.4f current_slow=%.4f",
                self.name,
                previous_fast,
                previous_slow,
                current_fast,
                current_slow,
            )
            return StrategySignalModel(signal=0, confidence=0.0).to_dict()
        except Exception:
            logger.exception("%s: analyze failed.", self.name)
            return StrategySignalModel(signal=0, confidence=0.0).to_dict()
