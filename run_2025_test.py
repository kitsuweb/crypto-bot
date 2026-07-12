import asyncio
import logging
import math
from pathlib import Path

import pandas as pd

from core.backtest_engine import Backtester
from core.exchange_manager import ExchangeManager
from core.history_loader import HistoryLoader
from main import WATCHLIST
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

BACKTEST_QUARTER_2025 = 3
WARMUP_BARS = 100
SIMULATION_START = pd.Timestamp("2025-07-01", tz="UTC")


def _format_result_line(result: dict) -> str:
    pf = result["profit_factor"]
    pf_s = "inf" if pf == float("inf") else f"{pf:.3f}"
    return (
        f"{result['symbol']}: P/L={result['total_profit_usdt']:.2f} USDT "
        f"({result['total_profit_pct']:.2f}%), "
        f"WinRate={result['win_rate_pct']:.2f}%, "
        f"MaxDD={result['max_drawdown_pct']:.2f}%, "
        f"PF={pf_s}, "
        f"Trades={result['total_trades']}"
    )


def _write_final_report(results: list[dict], path: Path) -> None:
    header = (
        "Монета | P/L USDT | ROI % | WinRate % | ProfitFactor | "
        "MaxDrawdown % | Всего сделок"
    )
    lines = [header, "-" * len(header)]
    for r in results:
        pf = r["profit_factor"]
        pf_s = "inf" if pf == float("inf") else f"{pf:.3f}"
        lines.append(
            f"{r['symbol']} | {r['total_profit_usdt']:.2f} | "
            f"{r['total_profit_pct']:.2f} | {r['win_rate_pct']:.2f} | "
            f"{pf_s} | {r['max_drawdown_pct']:.2f} | {r['total_trades']}"
        )

    n = len(results)
    if n > 0:
        sum_pl = sum(r["total_profit_usdt"] for r in results)
        avg_roi = sum(r["total_profit_pct"] for r in results) / n
        avg_wr = sum(r["win_rate_pct"] for r in results) / n
        finite_pf = [
            r["profit_factor"]
            for r in results
            if math.isfinite(r["profit_factor"]) and r["profit_factor"] > 0
        ]
        avg_pf = sum(finite_pf) / len(finite_pf) if finite_pf else float("nan")
        avg_dd = sum(r["max_drawdown_pct"] for r in results) / n
        sum_trades = sum(r["total_trades"] for r in results)
        pf_port = f"{avg_pf:.3f}" if math.isfinite(avg_pf) else "n/a"
        lines.append("-" * len(header))
        lines.append(
            f"ИТОГО ПО ПОРТФЕЛЮ | {sum_pl:.2f} | {avg_roi:.2f} | {avg_wr:.2f} | "
            f"{pf_port} | {avg_dd:.2f} | {sum_trades}"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


async def main() -> None:
    exchange = ExchangeManager()
    loader = HistoryLoader(exchange)
    backtester = Backtester(
        initial_balance=100.0,
        fee_rate=0.001,
        slip_market=0.0005,
        slip_stop_extra=0.001,
        max_quote_per_trade=100.0,
        max_quote_fraction_of_balance=0.05,
    )
    results_path = Path("backtest_results.txt")
    final_path = Path("final_backtest_report.txt")
    results_path.write_text("", encoding="utf-8")

    all_results: list[dict] = []

    try:
        markets = await exchange.load_markets()
        active_symbols = [s for s in WATCHLIST if s in markets]
        skipped = [s for s in WATCHLIST if s not in markets]
        if skipped:
            logger.warning("Skipped unknown symbols: %s", skipped)

        logger.info(
            "Backtest: 2025 Q%s + %s баров прогрева, старт симуляции %s, монет=%s",
            BACKTEST_QUARTER_2025,
            WARMUP_BARS,
            SIMULATION_START,
            len(active_symbols),
        )

        for symbol in active_symbols:
            logger.info(
                "Running backtest for %s (2025 Q%s) ...",
                symbol,
                BACKTEST_QUARTER_2025,
            )
            data_15m = await loader.load_quarter_2025_with_warmup(
                symbol, "15m", BACKTEST_QUARTER_2025, warmup_bars=WARMUP_BARS
            )
            data_5m = await loader.load_quarter_2025_with_warmup(
                symbol, "5m", BACKTEST_QUARTER_2025, warmup_bars=WARMUP_BARS
            )
            data_1h = await loader.load_quarter_2025_with_warmup(
                symbol, "1h", BACKTEST_QUARTER_2025, warmup_bars=WARMUP_BARS
            )
            data_4h = await loader.load_quarter_2025_with_warmup(
                symbol, "4h", BACKTEST_QUARTER_2025, warmup_bars=WARMUP_BARS
            )

            strategies = [
                MeanReversionStrategy(weight=1.2),
                TrendFollowerStrategy(weight=1.0),
                BreakoutStrategy(weight=1.5),
                VolatilityBreakoutStrategy(weight=1.3),
                SuperSignalStrategy(weight=1.8),
            ]

            result = await backtester.run_symbol(
                symbol=symbol,
                data_15m=data_15m,
                data_5m=data_5m,
                data_1h=data_1h,
                data_4h=data_4h,
                strategies=strategies,
                simulation_start_ts=SIMULATION_START,
                warmup_min_bars=WARMUP_BARS,
            )

            all_results.append(result)
            line = _format_result_line(result)
            logger.info(line)
            with results_path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

        _write_final_report(all_results, final_path)
        logger.info("Final report written to %s", final_path.resolve())
    finally:
        await exchange.close()


if __name__ == "__main__":
    asyncio.run(main())
