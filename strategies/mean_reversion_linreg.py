from __future__ import annotations

import logging

import numpy as np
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


def _linreg_channel(close: np.ndarray, length: int) -> tuple[np.ndarray, np.ndarray]:
    n = int(length)
    m = len(close)
    mid = np.full(m, np.nan, dtype=np.float64)
    std = np.full(m, np.nan, dtype=np.float64)
    if n <= 1 or m < n:
        return mid, std

    x = np.arange(n, dtype=np.float64)
    x_mean = float(x.mean())
    var_x = float(((x - x_mean) ** 2).sum())
    if var_x <= 0:
        return mid, std

    for i in range(n - 1, m):
        y = close[i - n + 1 : i + 1]
        if np.isnan(y).any():
            continue
        y_mean = float(y.mean())
        cov_xy = float(((x - x_mean) * (y - y_mean)).sum())
        slope = cov_xy / var_x
        intercept = y_mean - slope * x_mean
        line = intercept + slope * x
        resid = y - line
        mid[i] = float(line[-1])
        std[i] = float(np.std(resid, ddof=0))
    return mid, std


class MeanReversionLinRegStrategy(BaseStrategy):
    def __init__(
        self,
        name: str = "MeanReversionLinReg",
        weight: float = 1.1,
        rsi_period: int = 14,
        channel_length: int = 100,
        deviation_mult: float = 2.0,
    ) -> None:
        super().__init__(name=name, weight=weight)
        self.rsi_period = int(rsi_period)
        self.channel_length = int(channel_length)
        self.deviation_mult = float(deviation_mult)

    async def analyze(self, data: MarketData) -> StrategySignal:
        df = primary_timeframe(data, "15m")
        if df is None:
            return StrategySignalModel(signal=0, confidence=0.0).to_dict()

        work = df.dropna().copy()
        min_len = max(self.channel_length + 1, self.rsi_period + 5)
        if len(work) < min_len:
            return StrategySignalModel(signal=0, confidence=0.0).to_dict()

        try:
            close = work["close"].to_numpy(dtype=np.float64)
            rsi_s = work.ta.rsi(length=self.rsi_period)
            if rsi_s is None:
                return StrategySignalModel(signal=0, confidence=0.0).to_dict()
            last_rsi = float(rsi_s.iloc[-1])
            if pd.isna(last_rsi):
                return StrategySignalModel(signal=0, confidence=0.0).to_dict()

            mid, std = _linreg_channel(close, self.channel_length)
            i = len(close) - 1
            if np.isnan(mid[i]) or np.isnan(std[i]) or std[i] <= 0:
                return StrategySignalModel(signal=0, confidence=0.0).to_dict()

            upper = mid[i] + self.deviation_mult * std[i]
            lower = mid[i] - self.deviation_mult * std[i]
            px = float(close[i])

            if px <= lower and last_rsi < 30:
                return StrategySignalModel(signal=1, confidence=0.9).to_dict()
            if px >= upper and last_rsi > 70:
                return StrategySignalModel(signal=-1, confidence=0.9).to_dict()
            return StrategySignalModel(signal=0, confidence=0.0).to_dict()
        except Exception:
            logger.exception("%s: analyze failed.", self.name)
            return StrategySignalModel(signal=0, confidence=0.0).to_dict()
