from __future__ import annotations

import asyncio
import logging
from typing import TypedDict

import pandas as pd

from strategies.base import BaseStrategy, MarketData, StrategySignal


logger = logging.getLogger(__name__)


class CombinedSignalReport(TypedDict):
    final_signal: int
    total_score: float
    details: dict[str, StrategySignal]


class StrategyOrchestrator:
    def __init__(
        self, strategies: list[BaseStrategy], entry_threshold: float = 1.5
    ) -> None:
        self.strategies = strategies
        self.entry_threshold = entry_threshold

    async def get_combined_signal(self, data: MarketData) -> CombinedSignalReport:
        if not self.strategies:
            logger.warning("No strategies configured; returning HOLD signal.")
            return {"final_signal": 0, "total_score": 0.0, "details": {}}

        logger.info(
            "Starting ensemble analysis with %s strategies (threshold=%.3f).",
            len(self.strategies),
            self.entry_threshold,
        )

        strategy_names = [strategy.name for strategy in self.strategies]
        logger.debug("Active strategies: %s", ", ".join(strategy_names))

        results = await asyncio.gather(
            *(strategy.analyze(data) for strategy in self.strategies),
            return_exceptions=True,
        )

        details: dict[str, StrategySignal] = {}
        total_score = 0.0

        for strategy, result in zip(self.strategies, results):
            if isinstance(result, Exception):
                logger.exception(
                    "Strategy %s failed during analyze(). Treated as HOLD.",
                    strategy.name,
                    exc_info=result,
                )
                strategy_signal: StrategySignal = {"signal": 0, "confidence": 0.0}
            else:
                strategy_signal = result

            signal = int(strategy_signal["signal"])
            confidence = float(strategy_signal["confidence"])
            weighted_score = signal * confidence * strategy.weight
            total_score += weighted_score

            details[strategy.name] = strategy_signal
            logger.info(
                "Strategy=%s | signal=%s | confidence=%.3f | weight=%.3f | score=%.3f",
                strategy.name,
                signal,
                confidence,
                strategy.weight,
                weighted_score,
            )

        if total_score >= self.entry_threshold:
            final_signal = 1
        elif total_score <= -self.entry_threshold:
            final_signal = -1
        else:
            final_signal = 0

        logger.info(
            "Ensemble decision completed | total_score=%.3f | final_signal=%s",
            total_score,
            final_signal,
        )

        return {
            "final_signal": final_signal,
            "total_score": total_score,
            "details": details,
        }
