from __future__ import annotations

import asyncio
import gc
import logging
import math
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from core.backtest_engine import Backtester
from core.exchange_manager import ExchangeManager
from core.history_loader import HistoryLoader
from strategies.breakout import BreakoutStrategy
from strategies.mean_reversion import MeanReversionStrategy
from strategies.mean_reversion_linreg import MeanReversionLinRegStrategy
from strategies.super_signal import SuperSignalStrategy
from strategies.trend_follower import TrendFollowerStrategy
from strategies.volatility_breakout import VolatilityBreakoutStrategy
from strategies.vwap_trend import VWAPTrendStrategy

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

WATCHLIST_5Y = [
    "BTC/USDT:USDT",
    "ETH/USDT:USDT",
    "AAVE/USDT:USDT",
    "DOGE/USDT:USDT",
    "ENA/USDT:USDT",
    "GALA/USDT:USDT",
    "ICP/USDT:USDT",
    "JASMY/USDT:USDT",
    "JUP/USDT:USDT",
    "OP/USDT:USDT",
    "SOL/USDT:USDT",
    "STRK/USDT:USDT",
    "TAO/USDT:USDT",
    "XRP/USDT:USDT",
]

SIM_START = pd.Timestamp("2021-01-01", tz="UTC")
REPORT_PATH = Path("5year_stress_test_report.txt")
INITIAL_BALANCE = 5000.0
FIXED_QUOTE_PER_TRADE = 100.0
WARMUP_BARS = 200
MAX_DIRECTIONAL_POSITIONS = 5


def _days_in_test(df: pd.DataFrame, sim_start: pd.Timestamp) -> int:
    if df is None or df.empty:
        return 0
    idx = df.index
    if not isinstance(idx, pd.DatetimeIndex):
        idx = pd.to_datetime(idx, utc=True)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    else:
        idx = idx.tz_convert("UTC")
    mask = idx >= sim_start
    if not bool(mask.any()):
        return 0
    days = idx[mask].normalize().unique()
    return int(len(days))


def _portfolio_max_dd_pct(equity_curve: list[float]) -> float:
    if not equity_curve:
        return 0.0
    peak = float(equity_curve[0])
    max_dd_pct = 0.0
    for eq in equity_curve:
        e = float(eq)
        if e > peak:
            peak = e
        if peak > 0:
            max_dd_pct = max(max_dd_pct, ((peak - e) / peak) * 100.0)
    return max_dd_pct


def _write_report(
    result: dict,
    path: Path,
    days_map: dict[str, int],
) -> None:
    per = result["per_symbol"]
    port = result["portfolio"]
    dd_pct = _portfolio_max_dd_pct(port.get("equity_curve", []))

    lines = [
        "5Y STRESS TEST (2021-01-01 .. now, UTC), GOLD14, fast_precompute=True",
        "Комиссия 0.1%, slip 0.05%, slip стопа 0.1%, фикс. вход 100 USDT, MAX_DIRECTIONAL=5",
        "",
        "Монета | P/L USDT | ROI % | WinRate % | ProfitFactor | MaxDrawdown % | Дней в тесте | Всего сделок | Monthly Avg P/L USDT",
        "-" * 150,
    ]
    for row in per:
        sym = row["symbol"]
        pf = row["profit_factor"]
        pf_s = "inf" if pf == float("inf") else f"{pf:.3f}"
        lines.append(
            f"{sym} | {row['total_profit_usdt']:.2f} | {row['total_profit_pct']:.2f} | "
            f"{row['win_rate_pct']:.2f} | {pf_s} | {row['max_drawdown_pct']:.2f} | "
            f"{days_map.get(sym, 0)} | {row['total_trades']} | {row['monthly_avg_pl']:.4f}"
        )

    pfp = port["profit_factor"]
    pfp_s = "inf" if pfp == float("inf") else f"{pfp:.3f}"
    rf = port["recovery_factor"]
    rf_s = "inf" if not math.isfinite(rf) or rf > 1e6 else f"{rf:.3f}"

    lines.extend(
        [
            "-" * 150,
            "ИТОГО ПО ПОРТФЕЛЮ",
            f"  Суммарный P/L (USDT): {port['total_profit_usdt']:.2f}",
            f"  Итоговый WinRate (%): {port['win_rate_pct']:.2f}",
            f"  Общий Profit Factor: {pfp_s}",
            f"  Recovery Factor: {rf_s}",
            f"  Всего сделок: {port['total_trades']}",
            f"  Максимальная просадка портфеля в $ и % от пика: {port['max_drawdown_usd']:.4f} USDT | {dd_pct:.2f}%",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


async def main() -> None:
    exchange = ExchangeManager()
    loader = HistoryLoader(exchange)
    backtester = Backtester(
        initial_balance=INITIAL_BALANCE,
        fee_rate=0.001,
        slip_market=0.0005,
        slip_stop_extra=0.001,
        max_directional_positions=MAX_DIRECTIONAL_POSITIONS,
        max_quote_per_trade=FIXED_QUOTE_PER_TRADE,
        max_quote_fraction_of_balance=1.0,
    )

    try:
        markets = await exchange.load_markets()
        symbols = [s for s in WATCHLIST_5Y if s in markets]
        skipped = [s for s in WATCHLIST_5Y if s not in markets]
        if skipped:
            logger.warning("Пропуск (нет на бирже): %s", skipped)
        if not symbols:
            raise ValueError("Нет доступных символов из watchlist на бирже.")

        bundles: dict[str, dict[str, pd.DataFrame]] = {}
        days_map: dict[str, int] = {}
        for sym in symbols:
            try:
                d15 = await loader.load_since_2021_adaptive(sym, "15m")
                d5 = await loader.load_since_2021_adaptive(sym, "5m")
                d1h = await loader.load_since_2021_adaptive(sym, "1h")
                d4h = await loader.load_since_2021_adaptive(sym, "4h")
            except Exception:
                logger.warning(
                    "%s: ошибка адаптивной загрузки истории, символ пропущен.",
                    sym,
                    exc_info=True,
                )
                continue

            if any(df is None or df.empty for df in (d15, d5, d1h, d4h)):
                logger.warning(
                    "%s: нет данных по одному из ТФ (15m/5m/1h/4h), пропуск.",
                    sym,
                )
                continue

            d15 = d15.dropna()
            d5 = d5.dropna()
            d1h = d1h.dropna()
            d4h = d4h.dropna()
            if any(df.empty for df in (d15, d5, d1h, d4h)):
                logger.warning("%s: после dropna один из ТФ пуст, пропуск.", sym)
                continue

            days_map[sym] = _days_in_test(d15, SIM_START)
            bundles[sym] = {"15m": d15, "5m": d5, "1h": d1h, "4h": d4h}
            logger.info("%s: loaded, days_in_test=%s", sym, days_map[sym])
            if len(bundles) % 3 == 0:
                gc.collect()

        if not bundles:
            raise ValueError("Все символы были пропущены: нечего тестировать.")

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
            "Запуск 5-летнего стресс-теста: symbols=%s, sim_start=%s",
            len(bundles),
            SIM_START,
        )
        result = await backtester.run_portfolio_year(
            bundles=bundles,
            strategies=strategies,
            simulation_start_ts=SIM_START,
            warmup_min_bars=WARMUP_BARS,
            progress_every=20000,
            use_fast_precompute=True,
        )

        _write_report(result, REPORT_PATH, days_map)
        logger.info("5Y отчёт: %s", REPORT_PATH.resolve())
    finally:
        await exchange.close()


if __name__ == "__main__":
    logger.info("5Y stress-test started at %s", datetime.now(timezone.utc).isoformat())
    asyncio.run(main())
