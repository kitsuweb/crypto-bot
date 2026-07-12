from __future__ import annotations

import logging

import pandas as pd
import pandas_ta  # noqa: F401

from strategies.base import (
    BaseStrategy,
    MarketData,
    StrategySignal,
    StrategySignalModel,
    primary_timeframe,
)

logger = logging.getLogger(__name__)

ADX_COL = "ADX_14"
KC_UPPER = "KCUe_20_2.0"
KC_LOWER = "KCLe_20_2.0"


class VolatilityBreakoutStrategy(BaseStrategy):
    """Keltner breakout with ADX trend confirmation on primary timeframe."""

    def __init__(
        self,
        name: str = "VolatilityBreakout",
        weight: float = 1.3,
        kc_length: int = 20,
        kc_scalar: float = 2.0,
        adx_period: int = 14,
        adx_floor: float = 25.0,
    ) -> None:
        super().__init__(name=name, weight=weight)
        self.kc_length = kc_length
        self.kc_scalar = kc_scalar
        self.adx_period = adx_period
        self.adx_floor = adx_floor

    async def analyze(self, data: MarketData) -> StrategySignal:
        df = primary_timeframe(data, "15m")
        if df is None:
            return StrategySignalModel(signal=0, confidence=0.0).to_dict()

        work = df.dropna().copy()
        min_len = max(50, self.kc_length + 5, self.adx_period + 5)
        if len(work) < min_len:
            logger.warning(
                "%s: need more candles (got=%s, need>=%s).",
                self.name,
                len(work),
                min_len,
            )
            return StrategySignalModel(signal=0, confidence=0.0).to_dict()

        try:
            work.ta.kc(
                length=self.kc_length,
                scalar=self.kc_scalar,
                append=True,
            )
            ucol = (
                KC_UPPER
                if KC_UPPER in work.columns
                else f"KCUe_{self.kc_length}_{self.kc_scalar}"
            )
            lcol = (
                KC_LOWER
                if KC_LOWER in work.columns
                else f"KCLe_{self.kc_length}_{self.kc_scalar}"
            )
            if ucol not in work.columns or lcol not in work.columns:
                logger.warning("%s: KC columns missing (%s / %s).", self.name, ucol, lcol)
                return StrategySignalModel(signal=0, confidence=0.0).to_dict()

            adx_df = work.ta.adx(
                high=work["high"],
                low=work["low"],
                close=work["close"],
                length=self.adx_period,
            )
            if adx_df is None or ADX_COL not in adx_df.columns:
                logger.warning("%s: ADX failed.", self.name)
                return StrategySignalModel(signal=0, confidence=0.0).to_dict()

            close = float(work["close"].iloc[-1])
            upper = float(work[ucol].iloc[-1])
            lower = float(work[lcol].iloc[-1])
            adx_val = float(adx_df[ADX_COL].iloc[-1])

            if pd.isna(close) or pd.isna(upper) or pd.isna(lower) or pd.isna(adx_val):
                return StrategySignalModel(signal=0, confidence=0.0).to_dict()

            if adx_val <= self.adx_floor:
                logger.info(
                    "%s HOLD: ADX=%.2f <= %.1f.",
                    self.name,
                    adx_val,
                    self.adx_floor,
                )
                return StrategySignalModel(signal=0, confidence=0.0).to_dict()

            if close > upper:
                logger.info(
                    "%s LONG | close>KC upper ADX=%.2f",
                    self.name,
                    adx_val,
                )
                return StrategySignalModel(signal=1, confidence=0.82).to_dict()

            if close < lower:
                logger.info(
                    "%s SHORT | close<KC lower ADX=%.2f",
                    self.name,
                    adx_val,
                )
                return StrategySignalModel(signal=-1, confidence=0.82).to_dict()

            logger.info("%s HOLD | inside KC band ADX=%.2f", self.name, adx_val)
            return StrategySignalModel(signal=0, confidence=0.0).to_dict()
        except Exception:
            logger.exception("%s: analyze failed.", self.name)
            return StrategySignalModel(signal=0, confidence=0.0).to_dict()
