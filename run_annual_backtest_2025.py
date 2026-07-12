"""
Годовой бэктест 2025 (UTC) по "золотому списку" монет из main.py.
"""
from __future__ import annotations

import asyncio
import gc
import logging
import math
from pathlib import Path

import pandas as pd

from core.backtest_engine import Backtester
from core.exchange_manager import ExchangeManager
from core.history_loader import HistoryLoader
from main import MAX_DIRECTIONAL_POSITIONS, WATCHLIST
from strategies.breakout import BreakoutStrategy
from strategies.mean_reversion_linreg import MeanReversionLinRegStrategy
from strategies.mean_reversion import MeanReversionStrategy
from strategies.super_signal import SuperSignalStrategy
from strategies.trend_follower import TrendFollowerStrategy
from strategies.volatility_breakout import VolatilityBreakoutStrategy
from strategies.vwap_trend import VWAPTrendStrategy


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

SIM_START = pd.Timestamp("2025-01-01", tz="UTC")
WARMUP_BARS = 200
# Стартовый капитал всего портфеля (один счёт на все монеты)
PORTFOLIO_INITIAL = 100.0
REPORT_PATH = Path("final_optimized_2025_report.txt")


def _write_annual_report(
    result: dict,
    path: Path,
    initial: float,
) -> None:
    per = result["per_symbol"]
    port = result["portfolio"]

    lines = [
        f"Годовой бэктест 2025 (UTC), GOLD WATCHLIST ({len(WATCHLIST)}), портфель, "
        f"MAX_DIRECTIONAL={MAX_DIRECTIONAL_POSITIONS}, "
        "комиссия 0.1%, slip 0.05%, slip стопа 0.1%",
        "",
        "Монета | P/L USDT | ROI % | WinRate % | ProfitFactor | MaxDrawdown % | "
        "Всего сделок | Monthly Avg P/L USDT",
        "-" * 120,
    ]
    for row in per:
        pf = row["profit_factor"]
        pf_s = "inf" if pf == float("inf") else f"{pf:.3f}"
        lines.append(
            f"{row['symbol']} | {row['total_profit_usdt']:.2f} | "
            f"{row['total_profit_pct']:.2f} | {row['win_rate_pct']:.2f} | "
            f"{pf_s} | {row['max_drawdown_pct']:.2f} | {row['total_trades']} | "
            f"{row['monthly_avg_pl']:.4f}"
        )

    rf = port["recovery_factor"]
    rf_s = "inf" if not math.isfinite(rf) or rf > 1e6 else f"{rf:.3f}"
    pfp = port["profit_factor"]
    pfp_s = "inf" if pfp == float("inf") else f"{pfp:.3f}"

    ready = (
        "ДА (RF > 3.0)"
        if math.isfinite(port["recovery_factor"]) and port["recovery_factor"] > 3.0
        else "НЕТ"
    )

    lines.extend(
        [
            "-" * 120,
            "ИТОГО ПО ПОРТФЕЛЮ",
            f"  Суммарный P/L (USDT): {port['total_profit_usdt']:.2f}",
            f"  Итоговый WinRate (%): {port['win_rate_pct']:.2f}",
            f"  Общий Profit Factor: {pfp_s}",
            f"  Max просадка портфеля (USDT): {port['max_drawdown_usd']:.4f}",
            f"  Recovery Factor (профит / max DD $): {rf_s}",
            f"  Всего сделок: {port['total_trades']}",
            f"  Система готова к реалу (RF > 3): {ready}",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


async def main() -> None:
    exchange = ExchangeManager()
    loader = HistoryLoader(exchange)
    backtester = Backtester(
        initial_balance=PORTFOLIO_INITIAL,
        fee_rate=0.001,
        slip_market=0.0005,
        slip_stop_extra=0.001,
        max_directional_positions=MAX_DIRECTIONAL_POSITIONS,
        max_quote_per_trade=100.0,
        max_quote_fraction_of_balance=0.05,
    )

    try:
        markets = await exchange.load_markets()
        symbols = [s for s in WATCHLIST if s in markets]
        skipped = [s for s in WATCHLIST if s not in markets]
        if skipped:
            logger.warning("Пропуск (нет на бирже): %s", skipped)

        logger.info(
            "Загрузка OHLCV 2025 + %s баров прогрева для %s монет...",
            WARMUP_BARS,
            len(symbols),
        )

        bundles: dict[str, dict[str, pd.DataFrame]] = {}
        for sym in symbols:
            try:
                d15 = await loader.load_year_2025_with_warmup(
                    sym, "15m", warmup_bars=WARMUP_BARS
                )
                d5 = await loader.load_year_2025_with_warmup(
                    sym, "5m", warmup_bars=WARMUP_BARS
                )
                d1h = await loader.load_year_2025_with_warmup(
                    sym, "1h", warmup_bars=WARMUP_BARS
                )
                d4h = await loader.load_year_2025_with_warmup(
                    sym, "4h", warmup_bars=WARMUP_BARS
                )
            except Exception:
                logger.warning(
                    "%s: ошибка загрузки истории — символ пропущен.",
                    sym,
                    exc_info=True,
                )
                continue

            cand = {"15m": d15, "5m": d5, "1h": d1h, "4h": d4h}
            if HistoryLoader.log_skip_symbol_if_no_2025(sym, cand):
                del d15, d5, d1h, d4h
                continue

            bundles[sym] = cand
            del d15, d5, d1h, d4h
            if len(bundles) % 5 == 0:
                gc.collect()

        if not bundles:
            raise ValueError(
                "Нет ни одного символа с данными за 2025 — прогон невозможен."
            )

        strategies = [
            MeanReversionStrategy(weight=1.2),
            MeanReversionLinRegStrategy(weight=1.1),
            TrendFollowerStrategy(weight=1.0),
            BreakoutStrategy(weight=1.5),
            VolatilityBreakoutStrategy(weight=1.3),
            SuperSignalStrategy(weight=1.8),
            VWAPTrendStrategy(weight=1.0, confirmation_confidence=0.2),
        ]

        logger.info(
            "Запуск портфельного прогона (%s символов, use_fast_precompute=True)...",
            len(bundles),
        )
        result = await backtester.run_portfolio_year(
            bundles=bundles,
            strategies=strategies,
            simulation_start_ts=SIM_START,
            warmup_min_bars=WARMUP_BARS,
            progress_every=5000,
            use_fast_precompute=True,
        )

        del bundles
        gc.collect()

        _write_annual_report(result, REPORT_PATH, PORTFOLIO_INITIAL)
        logger.info("Отчёт: %s", REPORT_PATH.resolve())
        p = result["portfolio"]
        logger.info(
            "Портфель: P/L=%.2f USDT WinRate=%.2f%% PF=%s RF=%s",
            p["total_profit_usdt"],
            p["win_rate_pct"],
            p["profit_factor"],
            p["recovery_factor"],
        )
    finally:
        await exchange.close()


if __name__ == "__main__":
    asyncio.run(main())
