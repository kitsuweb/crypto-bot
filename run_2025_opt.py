from __future__ import annotations

import asyncio
import gc
import logging
from typing import Any

import pandas as pd

from core.backtest_engine import Backtester
from core.exchange_manager import ExchangeManager
from core.history_loader import HistoryLoader
from main import MAX_DIRECTIONAL_POSITIONS, WATCHLIST
from strategies.breakout import BreakoutStrategy
from strategies.mean_reversion import MeanReversionStrategy
from strategies.mean_reversion_linreg import MeanReversionLinRegStrategy
from strategies.super_signal import SuperSignalStrategy
from strategies.trend_follower import TrendFollowerStrategy
from strategies.volatility_breakout import VolatilityBreakoutStrategy
from strategies.vwap_trend import VWAPTrendStrategy


logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

SIM_START = pd.Timestamp("2025-01-01", tz="UTC")
WARMUP_BARS = 200
PORTFOLIO_INITIAL = 100.0
USE_FAST_PRECOMPUTE = True
MAX_OPEN_TRADES = 8


def _build_strategies() -> list:
    return [
        MeanReversionStrategy(weight=1.2),
        MeanReversionLinRegStrategy(weight=1.1),
        TrendFollowerStrategy(weight=1.0),
        BreakoutStrategy(weight=1.5),
        VolatilityBreakoutStrategy(weight=1.3),
        SuperSignalStrategy(weight=1.8),
        VWAPTrendStrategy(weight=1.0, confirmation_confidence=0.2),
    ]


def _print_table(title: str, result: dict[str, Any]) -> None:
    per = result["per_symbol"]
    port = result["portfolio"]
    print()
    print("=" * 110)
    print(title)
    print("=" * 110)
    print("Symbol | P/L USDT | ROI % | WinRate % | PF | MaxDD % | Trades")
    print("-" * 110)
    for row in per:
        pf = row["profit_factor"]
        pf_s = "inf" if pf == float("inf") else f"{pf:.3f}"
        print(
            f"{row['symbol']} | {row['total_profit_usdt']:.2f} | {row['total_profit_pct']:.2f} | "
            f"{row['win_rate_pct']:.2f} | {pf_s} | {row['max_drawdown_pct']:.2f} | {row['total_trades']}"
        )
    port_pf = port["profit_factor"]
    port_pf_s = "inf" if port_pf == float("inf") else f"{port_pf:.3f}"
    print("-" * 110)
    print(
        f"PORTFOLIO | {port['total_profit_usdt']:.2f} | - | {port['win_rate_pct']:.2f} | "
        f"{port_pf_s} | - | {port['total_trades']}"
    )
    print(
        f"Portfolio MaxDD: {port['max_drawdown_usd']:.2f} USDT ({port['max_drawdown_pct']:.2f}%)"
    )


async def _load_bundles(loader: HistoryLoader, exchange: ExchangeManager) -> dict[str, dict[str, pd.DataFrame]]:
    markets = await exchange.load_markets()
    symbols = [s for s in WATCHLIST if s in markets]
    bundles: dict[str, dict[str, pd.DataFrame]] = {}
    logger.info("Loading 2025 OHLCV for %s symbols...", len(symbols))
    for sym in symbols:
        try:
            d15 = await loader.load_year_2025_with_warmup(sym, "15m", warmup_bars=WARMUP_BARS)
            d5 = await loader.load_year_2025_with_warmup(sym, "5m", warmup_bars=WARMUP_BARS)
            d1h = await loader.load_year_2025_with_warmup(sym, "1h", warmup_bars=WARMUP_BARS)
            d4h = await loader.load_year_2025_with_warmup(sym, "4h", warmup_bars=WARMUP_BARS)
        except Exception:
            logger.warning("%s: history load failed, skipped.", sym, exc_info=True)
            continue
        cand = {"15m": d15, "5m": d5, "1h": d1h, "4h": d4h}
        if HistoryLoader.log_skip_symbol_if_no_2025(sym, cand):
            continue
        bundles[sym] = cand
        if len(bundles) % 5 == 0:
            gc.collect()
    if not bundles:
        raise ValueError("No symbols with valid 2025 data.")
    return bundles


async def _run_final(bundles: dict[str, dict[str, pd.DataFrame]]) -> dict[str, Any]:
    backtester = Backtester(
        initial_balance=PORTFOLIO_INITIAL,
        fee_rate=0.0006,
        slip_market=0.001,
        slip_stop_extra=0.0,
        max_directional_positions=MAX_DIRECTIONAL_POSITIONS,
        max_open_trades=MAX_OPEN_TRADES,
        max_quote_per_trade=10000.0,
        max_quote_fraction_of_balance=1.0,
        use_step_trailing=False,
        use_scale_out=False,
        use_dynamic_position_sizing=True,
        fixed_risk_fraction=0.02,
        entry_threshold=0.8,
        use_btc_regime_filter=True,
        dynamic_risk_base=0.03,
        dynamic_risk_mid=0.05,
        dynamic_risk_high=0.08,
    )
    return await backtester.run_portfolio_year(
        bundles=bundles,
        strategies=_build_strategies(),
        simulation_start_ts=SIM_START,
        warmup_min_bars=WARMUP_BARS,
        progress_every=5000,
        use_fast_precompute=USE_FAST_PRECOMPUTE,
    )


async def main() -> None:
    exchange = ExchangeManager()
    loader = HistoryLoader(exchange)
    try:
        bundles = await _load_bundles(loader, exchange)
        logger.info("Running final 2025 backtest: Dynamic Risk + Classic ATR + safety filters...")
        result = await _run_final(bundles)
        _print_table(
            "FINAL 2025 - Dynamic Risk (3%-8%) + Classic ATR + BTC regime + MaxOpen=8",
            result,
        )
    finally:
        await exchange.close()


if __name__ == "__main__":
    asyncio.run(main())
