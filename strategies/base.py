from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TypedDict

import pandas as pd

MarketData = pd.DataFrame | dict[str, pd.DataFrame]


def primary_timeframe(data: MarketData, key: str = "15m") -> pd.DataFrame | None:
    if isinstance(data, pd.DataFrame):
        return data
    df = data.get(key)
    if df is not None and not df.empty:
        return df
    for alt in ("15m", "5m", "1h", "4h", "1m", "1d"):
        alt_df = data.get(alt)
        if alt_df is not None and not alt_df.empty:
            return alt_df
    return None


class StrategySignal(TypedDict):
    signal: int
    confidence: float


@dataclass(slots=True, frozen=True)
class StrategySignalModel:
    signal: int
    confidence: float

    def to_dict(self) -> StrategySignal:
        return {"signal": self.signal, "confidence": self.confidence}


class BaseStrategy(ABC):
    def __init__(self, name: str, weight: float = 1.0) -> None:
        self.name = name
        self.weight = weight

    @abstractmethod
    async def analyze(self, data: MarketData) -> StrategySignal:
        raise NotImplementedError
