import asyncio
import logging

from core.backtester import BacktestEngine
from core.exchange_manager import ExchangeManager
from strategies.breakout import BreakoutStrategy
from strategies.mean_reversion import MeanReversionStrategy
from strategies.super_signal import SuperSignalStrategy
from strategies.trend_follower import TrendFollowerStrategy
from strategies.volatility_breakout import VolatilityBreakoutStrategy


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


async def main() -> None:
    exchange = ExchangeManager()
    try:
        symbol = "ETH/USDT:USDT"
        logger.info("Downloading historical candles for %s...", symbol)
        market_data = {
            "5m": await exchange.fetch_historical_candles(symbol, "5m", days=30),
            "15m": await exchange.fetch_historical_candles(symbol, "15m", days=30),
            "1h": await exchange.fetch_historical_candles(symbol, "1h", days=30),
            "4h": await exchange.fetch_historical_candles(symbol, "4h", days=30),
        }

        strategies = [
            MeanReversionStrategy(weight=1.2),
            TrendFollowerStrategy(weight=1.0),
            BreakoutStrategy(weight=1.5),
            VolatilityBreakoutStrategy(weight=1.3),
            SuperSignalStrategy(weight=1.8),
        ]

        engine = BacktestEngine()
        report = await engine.run(
            market_data,
            strategies=strategies,
            initial_balance=1000.0,
        )

        logger.info("=== Backtest Report ===")
        logger.info("Final balance: %.2f USDT", report["final_balance"])
        logger.info("Total trades: %s", report["total_trades"])
        logger.info("Win rate: %.2f%%", report["win_rate_pct"])
        logger.info("Max drawdown: %.2f%%", report["max_drawdown_pct"])
    finally:
        await exchange.close()


if __name__ == "__main__":
    asyncio.run(main())
