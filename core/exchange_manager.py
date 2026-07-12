import asyncio
import logging
import os
import random
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Sequence, overload

import ccxt.async_support as ccxt
import pandas as pd
from dotenv import load_dotenv

from core.fees import net_pnl_after_taker_fees


load_dotenv()


logger = logging.getLogger(__name__)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


class ExchangeManager:
    def __init__(self) -> None:
        api_key = os.getenv("BYBIT_API_KEY")
        api_secret = os.getenv("BYBIT_API_SECRET")
        self.dry_run = _env_bool("DRY_RUN", False)
        self.virtual_balance = float(os.getenv("DRY_RUN_START_BALANCE", "100.0"))
        self.testnet = _env_bool("BYBIT_TESTNET", False)
        self.position_mode = "oneway"
        self.is_hedge_mode = False
        if self.dry_run:
            self.testnet = False
        self._markets_loaded = False

        self.exchange = ccxt.bybit(
            {
                "hostname": "bytick.com",
                "enableRateLimit": True,
                "apiKey": api_key,
                "secret": api_secret,
                "options": {
                    "adjustForTimeDifference": True,
                    "recvWindow": 10000,
                    "defaultType": "swap",
                    "createMarketBuyOrderRequiresPrice": False,
                },
            }
        )
        self.exchange.options["recvWindow"] = 20000
        self.exchange.set_sandbox_mode(self.testnet)
        logger.info(
            "ExchangeManager initialized (BYBIT_TESTNET=%s, DRY_RUN=%s, POSITION_MODE=%s).",
            self.testnet,
            self.dry_run,
            self.position_mode,
        )
        if self.dry_run:
            logger.warning(
                "ВНИМАНИЕ! Бот запущен в режиме DRY RUN. Реальные ордера "
                "отправляться не будут. Стартовый виртуальный баланс: %.2f USDT.",
                self.virtual_balance,
            )

    async def sync_time(self) -> None:
        try:
            await self.exchange.load_time_difference()
        except Exception as e:
            logger.warning(f"Не удалось синхронизировать время: {e}")

    async def load_markets(self) -> dict[str, Any]:
        await self.sync_time()
        markets = await self.exchange.load_markets()
        self._markets_loaded = True
        return markets

    async def detect_position_mode(self) -> bool:
        """
        Force one-way mode routing for live trading.
        """
        self.is_hedge_mode = False
        self.position_mode = "oneway"
        logger.info("[SYSTEM] Bybit Position Mode: One-Way.")
        return self.is_hedge_mode

    @overload
    async def get_kline_data(
        self, symbol: str, timeframe: str, limit: int = 200
    ) -> pd.DataFrame | None: ...

    @overload
    async def get_kline_data(
        self, symbol: str, timeframe: list[str], limit: int = 200
    ) -> dict[str, pd.DataFrame] | None: ...

    async def get_kline_data(
        self, symbol: str, timeframe: str | list[str], limit: int = 200
    ) -> pd.DataFrame | dict[str, pd.DataFrame] | None:
        if isinstance(timeframe, str):
            return await self._fetch_ohlcv_frame(symbol, timeframe, limit)

        out: dict[str, pd.DataFrame] = {}
        for tf in timeframe:
            df = await self._fetch_ohlcv_frame(symbol, tf, limit, skip_sync=True)
            if df is None:
                logger.warning(
                    "Batch OHLCV failed for symbol=%s timeframe=%s — aborting batch.",
                    symbol,
                    tf,
                )
                return None
            out[tf] = df
            await asyncio.sleep(0.3)
        logger.info(
            "Fetched %s timeframes sequentially for %s (linear): %s",
            len(out),
            symbol,
            list(out.keys()),
        )
        return out

    async def fetch_historical_candles(
        self, symbol: str, timeframe: str, days: int = 30
    ) -> pd.DataFrame:
        """
        Fetch as many candles as possible for `days` window using since-pagination.
        Returns OHLCV frame with UTC datetime index.
        """
        await self.load_markets()
        tf_ms = int(self.exchange.parse_timeframe(timeframe) * 1000)
        now = datetime.now(timezone.utc)
        since_ms = int((now - timedelta(days=days)).timestamp() * 1000)
        all_rows: list[list[float]] = []
        batch_limit = 1000

        while since_ms < int(now.timestamp() * 1000):
            await self.sync_time()
            batch = await self.exchange.fetch_ohlcv(
                symbol,
                timeframe,
                since=since_ms,
                limit=batch_limit,
                params={"category": "linear"},
            )
            if not batch:
                break

            all_rows.extend(batch)
            last_ts = int(batch[-1][0])
            next_since = last_ts + tf_ms
            if next_since <= since_ms:
                break
            since_ms = next_since

            if len(batch) < batch_limit:
                break

        if not all_rows:
            return pd.DataFrame(
                columns=["open", "high", "low", "close", "volume"]
            )

        df = pd.DataFrame(
            all_rows, columns=["timestamp", "open", "high", "low", "close", "volume"]
        )
        df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        df.set_index("timestamp", inplace=True)
        return df[["open", "high", "low", "close", "volume"]]

    async def _fetch_ohlcv_frame(
        self,
        symbol: str,
        timeframe: str,
        limit: int,
        *,
        skip_sync: bool = False,
    ) -> pd.DataFrame | None:
        try:
            await asyncio.sleep(0.1 + random.random() * 0.2)
            if not skip_sync:
                await self.sync_time()
            log_fn = logger.debug if skip_sync else logger.info
            log_fn(
                "Fetching candles for %s timeframe=%s category=linear",
                symbol,
                timeframe,
            )
            max_retries = 3
            ohlcv: list[list[float]] | None = None
            for attempt in range(max_retries):
                try:
                    ohlcv = await self.exchange.fetch_ohlcv(
                        symbol, timeframe, limit=limit, params={"category": "linear"}
                    )
                    break
                except ccxt.RateLimitExceeded:
                    if attempt < max_retries - 1:
                        logger.warning(
                            "Rate limit hit for %s %s. Sleeping 5s and retrying...",
                            symbol,
                            timeframe,
                        )
                        await asyncio.sleep(5.0)
                    else:
                        logger.error(
                            "Failed to fetch %s %s after %s attempts (rate limit).",
                            symbol,
                            timeframe,
                            max_retries,
                        )
                        return None
            if not ohlcv:
                logger.warning(
                    "No OHLCV data returned for symbol=%s timeframe=%s limit=%s",
                    symbol,
                    timeframe,
                    limit,
                )
                return None

            df = pd.DataFrame(
                ohlcv,
                columns=["timestamp", "open", "high", "low", "close", "volume"],
            )
            df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
            df.set_index("timestamp", inplace=True)
            df = df.ffill().bfill()
            return df
        except ccxt.NetworkError:
            logger.exception(
                "Network error while fetching OHLCV for symbol=%s timeframe=%s limit=%s",
                symbol,
                timeframe,
                limit,
            )
            return None
        except Exception:
            logger.exception(
                "Failed to fetch OHLCV for symbol=%s timeframe=%s limit=%s",
                symbol,
                timeframe,
                limit,
            )
            return None

    async def get_usdt_balance(self) -> dict[str, float]:
        if self.dry_run:
            return {
                "total_equity": float(self.virtual_balance),
                "available_balance": float(self.virtual_balance),
                "used_margin": 0.0,
                "unrealized_pnl": 0.0,
            }
        try:
            def _to_float(value: Any, default: float = 0.0) -> float:
                try:
                    if value in (None, ""):
                        return default
                    return float(value)
                except (TypeError, ValueError):
                    return default

            await self.sync_time()
            balance = await self.exchange.fetch_balance({"accountType": "UNIFIED"})
            logger.info("Full balance response (UNIFIED): %s", balance)
            info = balance.get("info") if isinstance(balance, dict) else {}
            result = info.get("result") if isinstance(info, dict) else {}
            usdt = balance.get("USDT", {}) if isinstance(balance, dict) else {}
            details = {
                "total_equity": _to_float(
                    result.get("totalEquity")
                    if isinstance(result, dict)
                    else None,
                    _to_float(balance.get("total", {}).get("USDT")),
                ),
                "available_balance": _to_float(
                    result.get("totalAvailableBalance")
                    if isinstance(result, dict)
                    else None,
                    _to_float(usdt.get("free")),
                ),
                "used_margin": _to_float(
                    result.get("totalInitialMargin")
                    if isinstance(result, dict)
                    else None,
                    _to_float(usdt.get("used")),
                ),
                "unrealized_pnl": _to_float(
                    result.get("totalPerpUPL") if isinstance(result, dict) else None, 0.0
                ),
            }
            return details
        except ccxt.NetworkError:
            logger.exception("Network error while fetching USDT balance.")
            return {
                "total_equity": 0.0,
                "available_balance": 0.0,
                "used_margin": 0.0,
                "unrealized_pnl": 0.0,
            }
        except Exception:
            logger.exception("Failed to fetch USDT balance.")
            return {
                "total_equity": 0.0,
                "available_balance": 0.0,
                "used_margin": 0.0,
                "unrealized_pnl": 0.0,
            }

    async def get_last_price(self, symbol: str) -> float | None:
        try:
            await self.sync_time()
            ticker = await self.exchange.fetch_ticker(symbol)
            last = ticker.get("last") if ticker else None
            if last is None:
                return None
            return float(last)
        except Exception:
            logger.exception("Failed to fetch last price for %s.", symbol)
            return None

    async def create_market_order(
        self,
        symbol: str,
        side: str,
        amount: float,
        stop_loss: float = None,
        take_profit: float = None,
    ) -> dict[str, Any] | None:
        try:
            if not self._markets_loaded:
                await self.load_markets()
            await self.sync_time()
            market = self.exchange.market(symbol)
            min_amount = float((market.get("limits") or {}).get("amount", {}).get("min") or 0.0)
            try:
                amount_adj = float(self.exchange.amount_to_precision(symbol, amount))
            except ccxt.InvalidOrder:
                logger.warning(
                    "WARNING: Сделка отменена. Расчетный объем %s не проходит precision "
                    "для %s.",
                    amount,
                    symbol,
                )
                return None
            if min_amount > 0 and amount_adj < min_amount:
                try:
                    amount_adj = float(
                        self.exchange.amount_to_precision(symbol, min_amount)
                    )
                except ccxt.InvalidOrder:
                    logger.warning(
                        "WARNING: Не удалось округлить объем до min_amount для %s.",
                        symbol,
                    )
                    return None
                logger.info(
                    "Объем поднят до биржевого min_amount=%s (symbol=%s).",
                    amount_adj,
                    symbol,
                )

            last_px = await self.get_last_price(symbol)
            if last_px is not None and last_px > 0:
                notional_value = amount_adj * float(last_px)
                cost_limits = (market.get("limits") or {}).get("cost") or {}
                raw_cost_min = cost_limits.get("min")
                try:
                    exchange_min_cost = (
                        float(raw_cost_min)
                        if raw_cost_min not in (None, "", 0)
                        else 0.0
                    )
                except (TypeError, ValueError):
                    exchange_min_cost = 0.0
                if exchange_min_cost > 0 and notional_value < exchange_min_cost:
                    bump_amount = (exchange_min_cost * 1.001) / float(last_px)
                    try:
                        amount_adj = float(
                            self.exchange.amount_to_precision(symbol, bump_amount)
                        )
                    except ccxt.InvalidOrder:
                        logger.warning(
                            "WARNING: Не удалось подогнать объем под limits.cost.min для %s.",
                            symbol,
                        )
                        return None
                    logger.info(
                        "Подгонка notional: было %.6f USDT, цель ≥%.6f USDT (symbol=%s).",
                        notional_value,
                        exchange_min_cost,
                        symbol,
                    )
                    if min_amount > 0 and amount_adj < min_amount:
                        try:
                            amount_adj = float(
                                self.exchange.amount_to_precision(symbol, min_amount)
                            )
                        except ccxt.InvalidOrder:
                            logger.warning(
                                "WARNING: После подгонки cost объем не дотягивает до min_amount %s.",
                                symbol,
                            )
                            return None

            if self.dry_run:
                fake_id = str(uuid.uuid4())
                fake_order = {
                    "id": fake_id,
                    "symbol": symbol,
                    "type": "market",
                    "side": side,
                    "amount": amount_adj,
                    "status": "closed",
                    "info": {"orderId": fake_id, "dry_run": True},
                }
                logger.info(
                    "DRY RUN: simulated market order (symbol=%s side=%s amount=%s sl=%s tp=%s): %s",
                    symbol,
                    side,
                    amount_adj,
                    stop_loss,
                    take_profit,
                    fake_order,
                )
                return fake_order

            if stop_loss is not None and take_profit is not None:
                params: dict[str, Any] = {
                    "category": "linear",
                    "positionIdx": self._position_idx_for_entry_side(side),
                    "stopLoss": str(stop_loss),
                    "takeProfit": str(take_profit),
                    "tpslMode": "Full",
                }
            else:
                params = {
                    "category": "linear",
                    "positionIdx": self._position_idx_for_entry_side(side),
                }

            order = await self.exchange.create_order(
                symbol,
                "market",
                side,
                amount_adj,
                params=params,
            )
            logger.info(
                "Market order created (symbol=%s side=%s amount=%s sl=%s tp=%s): %s",
                symbol,
                side,
                amount_adj,
                stop_loss,
                take_profit,
                order,
            )
            return order
        except ccxt.NetworkError:
            logger.exception(
                "Network error while creating market order (symbol=%s side=%s amount=%s sl=%s tp=%s).",
                symbol,
                side,
                amount,
                stop_loss,
                take_profit,
            )
            return None
        except Exception as e:
            logger.error(
                "[API ERROR] Не удалось открыть %s ордер по %s: %s",
                side,
                symbol,
                e,
            )
            logger.exception(
                "Failed to create market order (symbol=%s side=%s amount=%s sl=%s tp=%s). Exchange error: %s",
                symbol,
                side,
                amount,
                stop_loss,
                take_profit,
                e,
            )
            return None

    @staticmethod
    def _linear_symbol_id(symbol: str) -> str:
        """Bybit linear id without slashes/colon suffix, e.g. ETH/USDT:USDT -> ETHUSDT."""
        return symbol.replace("/", "").split(":")[0].upper()

    def _position_idx_for_entry_side(self, side: str) -> int:
        return 0

    @staticmethod
    def _pnl_from_exit_price(
        *, side: str, entry_price: float, exit_price: float, amount: float
    ) -> float:
        if side == "long":
            return (exit_price - entry_price) * amount
        return (entry_price - exit_price) * amount

    @staticmethod
    def _classify_close_reason_from_payload(payload: dict[str, Any]) -> str:
        """
        Эвристика классификации причины закрытия:
        - stop loss
        - take profit
        - manual/unknown
        """
        if not isinstance(payload, dict):
            return "Manual/Other"
        txt = " ".join(
            str(payload.get(k, "")).lower()
            for k in (
                "stopOrderType",
                "orderType",
                "execType",
                "triggerBy",
                "createType",
                "orderLinkId",
                "closeType",
            )
        )
        if "stop" in txt or "loss" in txt or "sl" in txt:
            return "Stop-Loss"
        if "take" in txt or "profit" in txt or "tp" in txt:
            return "Take-Profit"
        return "Manual/Other"

    async def set_trailing_stop(
        self, symbol: str, side: str, callback_rate: float
    ) -> dict[str, Any] | None:
        if self.dry_run:
            logger.info(
                "DRY RUN: Установлен виртуальный trailing stop для %s (side=%s, callback_rate=%s).",
                symbol,
                side,
                callback_rate,
            )
            return {"ok": True, "dry_run": True}
        await self.exchange.load_markets()
        await self.sync_time()

        market = self.exchange.market(symbol)
        market_id = market.get("id") if market else None
        if not market_id:
            logger.warning("set_trailing_stop: market id not found for %s.", symbol)
            return None

        current_price = await self.get_last_price(symbol)
        if current_price is None or current_price <= 0:
            logger.warning(
                "set_trailing_stop: cannot fetch current price for %s.", symbol
            )
            return None
        trailing_distance = float(current_price) * float(callback_rate)
        if trailing_distance <= 0:
            logger.warning(
                "set_trailing_stop: invalid trailing distance for %s (price=%s rate=%s).",
                symbol,
                current_price,
                callback_rate,
            )
            return None
        trailing_distance_str = str(
            self.exchange.price_to_precision(symbol, trailing_distance)
        )
        if float(trailing_distance_str) <= 0:
            logger.warning(
                "set_trailing_stop: trailing distance rounded to zero for %s (%s).",
                symbol,
                trailing_distance_str,
            )
            return None

        side_norm = str(side).lower()
        if side_norm not in ("buy", "long", "sell", "short"):
            logger.warning("set_trailing_stop: unknown side '%s' for %s.", side, symbol)
            return None

        params: dict[str, Any] = {
            "category": "linear",
            "symbol": market_id,
            "trailingStop": trailing_distance_str,
            "positionIdx": self._position_idx_for_entry_side(side),
        }

        try:
            result = await self.exchange.private_post_v5_position_trading_stop(
                params
            )
            logger.info(
                "Trailing stop set (symbol=%s id=%s trailingStop=%s side=%s positionIdx=%s mode=%s): %s",
                symbol,
                market_id,
                trailing_distance_str,
                side,
                params["positionIdx"],
                self.position_mode,
                result,
            )
            return result
        except ccxt.BadRequest as e:
            err_text = str(e).lower()
            if "zero position" in err_text:
                # Пробрасываем наверх для retry-логики в вызывающем коде.
                raise
            logger.exception(
                "BadRequest while setting trailing stop (symbol=%s side=%s callback_rate=%s).",
                symbol,
                side,
                callback_rate,
            )
            return None
        except ccxt.NetworkError:
            logger.exception(
                "Network error while setting trailing stop (symbol=%s side=%s callback_rate=%s).",
                symbol,
                side,
                callback_rate,
            )
            return None
        except Exception as e:
            err_text = str(e)
            if "10001" in err_text:
                logger.error(
                    f"Bybit rejected trailing stop for {symbol}. Params sent: {params}"
                )
            logger.exception(
                "Failed to set trailing stop (symbol=%s side=%s callback_rate=%s).",
                symbol,
                side,
                callback_rate,
            )
            return None

    async def move_to_break_even(
        self, symbol: str, side: str, entry_price: float
    ) -> dict[str, Any] | None:
        """
        Move stop loss near entry (LONG: entry * 1.001, SHORT: entry * 0.999).
        `side` is entry side: buy/long or sell/short.
        """
        if self.dry_run:
            logger.info(
                "DRY RUN: Установлен виртуальный стоп в безубыток для %s (side=%s entry=%s).",
                symbol,
                side,
                entry_price,
            )
            return {"ok": True, "dry_run": True}
        params: dict[str, Any] = {}
        try:
            await self.exchange.load_markets()
            await self.sync_time()
            clean_symbol = self._linear_symbol_id(symbol)
            if not clean_symbol or entry_price <= 0:
                logger.warning(
                    "move_to_break_even: invalid symbol or entry_price (%s, %s).",
                    symbol,
                    entry_price,
                )
                return None

            is_long = side in ("buy", "long")
            raw_be = entry_price * 1.001 if is_long else entry_price * 0.999
            be_str = str(self.exchange.price_to_precision(symbol, raw_be))

            params = {
                "category": "linear",
                "symbol": clean_symbol,
                "positionIdx": self._position_idx_for_entry_side(side),
                "tpslMode": "Full",
                "stopLoss": be_str,
            }
            result = await self.exchange.private_post_v5_position_trading_stop(
                params
            )
            logger.info(
                "Break-even stop set (symbol=%s id=%s stopLoss=%s side=%s): %s",
                symbol,
                clean_symbol,
                be_str,
                side,
                result,
            )
            return result
        except ccxt.NetworkError:
            logger.exception(
                "Network error in move_to_break_even (symbol=%s side=%s).",
                symbol,
                side,
            )
            return None
        except Exception as e:
            err_text = str(e)
            if "10001" in err_text:
                logger.error(
                    f"Bybit rejected break-even stop for {symbol}. Params sent: {params}"
                )
            logger.exception(
                "move_to_break_even failed (symbol=%s side=%s entry=%s).",
                symbol,
                side,
                entry_price,
            )
            return None

    async def fetch_open_linear_symbols(self) -> set[str]:
        """Символы linear-свопов с ненулевым размером (как в CCXT)."""
        if self.dry_run:
            return set()
        try:
            await self.sync_time()
            positions = await self.exchange.fetch_positions(
                params={"category": "linear"}
            )
            out: set[str] = set()
            for position in positions:
                size_raw = position.get("contracts", position.get("size", 0))
                if size_raw is None:
                    info = position.get("info") or {}
                    size_raw = info.get("size")
                size = float(size_raw or 0.0)
                if size <= 0:
                    continue
                sym = position.get("symbol")
                if sym:
                    out.add(str(sym))
            return out
        except ccxt.NetworkError:
            logger.exception("Network error while fetching open linear symbols.")
            return set()
        except Exception:
            logger.exception("Failed to fetch open linear symbols.")
            return set()

    async def fetch_open_linear_positions_detail(self) -> list[dict[str, Any]]:
        """Открытые linear-позиции для экстренного закрытия (symbol, entry_side, amount, upnl)."""
        if self.dry_run:
            return []
        try:
            await self.sync_time()
            positions = await self.exchange.fetch_positions(
                params={"category": "linear"}
            )
            out: list[dict[str, Any]] = []
            for position in positions:
                contracts_raw = position.get("contracts")
                if contracts_raw is None:
                    info = position.get("info") or {}
                    contracts_raw = info.get("size")
                if contracts_raw is None:
                    contracts_raw = position.get("size", 0)
                size = float(contracts_raw or 0.0)
                if size <= 0:
                    continue
                sym = position.get("symbol")
                if not sym:
                    continue
                sym = str(sym)
                side = position.get("side")
                if not side:
                    raw_side = (position.get("info") or {}).get("side")
                    if raw_side == "Buy":
                        side = "long"
                    elif raw_side == "Sell":
                        side = "short"
                if side not in ("long", "short"):
                    continue
                entry_side = "buy" if side == "long" else "sell"
                info = position.get("info") or {}
                upnl_raw = position.get("unrealizedPnl")
                if upnl_raw is None:
                    upnl_raw = info.get("unrealisedPnl") or info.get("unrealizedPnl")
                unrealized_pnl = float(upnl_raw or 0.0)
                entry_px = position.get("entryPrice") or position.get("avgPrice")
                if entry_px in (None, "", 0):
                    entry_px = info.get("avgPrice") or info.get("entryPrice")
                entry_price = float(entry_px or 0.0)
                out.append(
                    {
                        "symbol": sym,
                        "entry_side": entry_side,
                        "amount": size,
                        "unrealized_pnl": unrealized_pnl,
                        "entry_price": entry_price,
                    }
                )
            return out
        except ccxt.NetworkError:
            logger.exception("Network error while fetching open positions detail.")
            return []
        except Exception:
            logger.exception("Failed to fetch open positions detail.")
            return []

    async def infer_closed_trade_result(
        self,
        *,
        symbol: str,
        side: str,
        entry_price: float,
        amount: float,
        lookback_limit: int = 10,
    ) -> tuple[float | None, str]:
        """
        Пытается получить реализованный PnL по только что закрытой позиции.
        Источники по приоритету:
        1) V5 closed pnl endpoint;
        2) fetch_closed_orders (по цене закрытия).
        """
        if self.dry_run:
            return None, "Manual/Other"
        try:
            await self.sync_time()
            await self.exchange.load_markets()
            symbol_id = self._linear_symbol_id(symbol)
            fn = getattr(self.exchange, "private_get_v5_position_closed_pnl", None)
            if callable(fn):
                try:
                    rsp = await fn(
                        {
                            "category": "linear",
                            "symbol": symbol_id,
                            "limit": str(max(1, lookback_limit)),
                        }
                    )
                    rows = (
                        (rsp or {}).get("result", {}).get("list", [])
                        if isinstance(rsp, dict)
                        else []
                    )
                    for row in rows:
                        raw = row.get("closedPnl")
                        if raw not in (None, ""):
                            return float(raw), self._classify_close_reason_from_payload(row)
                        raw2 = row.get("cumRealisedPnl")
                        if raw2 not in (None, ""):
                            return float(raw2), self._classify_close_reason_from_payload(row)
                except Exception:
                    logger.debug(
                        "closed_pnl endpoint unavailable/fallback for %s",
                        symbol,
                        exc_info=True,
                    )

            orders = await self.exchange.fetch_closed_orders(
                symbol=symbol,
                limit=max(1, lookback_limit),
                params={"category": "linear", "positionIdx": 0},
            )
            target_close_side = "sell" if side == "long" else "buy"
            for o in orders or []:
                o_side = str(o.get("side") or "").lower()
                status = str(o.get("status") or "").lower()
                info = o.get("info") or {}
                reduce_only = info.get("reduceOnly")
                if status and status not in ("closed", "filled"):
                    continue
                if o_side and o_side != target_close_side:
                    continue
                if str(reduce_only).lower() not in ("true", "1", "none"):
                    continue
                px = o.get("average") or o.get("price") or info.get("avgPrice")
                if px in (None, "", 0):
                    continue
                exit_price = float(px)
                if exit_price <= 0:
                    continue
                pnl_calc = self._pnl_from_exit_price(
                    side=side,
                    entry_price=float(entry_price),
                    exit_price=exit_price,
                    amount=float(amount),
                )
                reason = self._classify_close_reason_from_payload(info)
                net, _fee = net_pnl_after_taker_fees(
                    pnl_calc,
                    float(amount),
                    float(entry_price),
                    exit_price,
                )
                return net, reason
            return None, "Manual/Other"
        except Exception:
            logger.exception("Failed to infer closed pnl for %s.", symbol)
            return None, "Manual/Other"

    async def infer_closed_trade_pnl(
        self,
        *,
        symbol: str,
        side: str,
        entry_price: float,
        amount: float,
        lookback_limit: int = 10,
    ) -> float | None:
        pnl, _ = await self.infer_closed_trade_result(
            symbol=symbol,
            side=side,
            entry_price=entry_price,
            amount=amount,
            lookback_limit=lookback_limit,
        )
        return pnl

    async def set_global_leverage(
        self, leverage: int, symbols: Sequence[str]
    ) -> tuple[int, int, list[str]]:
        """
        Устанавливает плечо для списка символов.
        Возвращает (успешно_обработано, всего, список_ошибок).
        """
        lev = int(leverage)
        syms = [str(s) for s in symbols]
        if self.dry_run:
            return len(syms), len(syms), []
        done = 0
        errors: list[str] = []
        await self.exchange.load_markets()
        for sym in syms:
            try:
                await self.sync_time()
                await self.exchange.set_leverage(
                    lev,
                    sym,
                    params={"category": "linear", "positionIdx": 0},
                )
                done += 1
            except Exception as e:
                txt = str(e).lower()
                ignorable = (
                    "not modified" in txt
                    or "marginnotmodified" in txt
                    or "already set" in txt
                    or "leverage not modified" in txt
                )
                if ignorable:
                    done += 1
                    continue
                errors.append(f"{sym}: {e}")
        return done, len(syms), errors

    async def get_open_positions_count(self) -> int:
        if self.dry_run:
            return 0
        try:
            await self.sync_time()
            positions = await self.exchange.fetch_positions(
                params={"category": "linear"}
            )
            open_count = 0
            for position in positions:
                size_raw = position.get("contracts", position.get("size", 0))
                size = float(size_raw or 0.0)
                if size > 0:
                    open_count += 1
            return open_count
        except ccxt.NetworkError:
            logger.exception("Network error while fetching open positions count.")
            return 0
        except Exception:
            logger.exception("Failed to fetch open positions count.")
            return 0

    async def count_open_positions_by_side(self) -> tuple[int, int]:
        """Сколько открытых linear-позиций LONG и SHORT (по всему счёту)."""
        if self.dry_run:
            return 0, 0
        n_long = 0
        n_short = 0
        try:
            await self.sync_time()
            positions = await self.exchange.fetch_positions(
                params={"category": "linear"}
            )
            for position in positions:
                size_raw = position.get("contracts", position.get("size", 0))
                if size_raw is None:
                    info = position.get("info") or {}
                    size_raw = info.get("size")
                size = float(size_raw or 0.0)
                if size <= 0:
                    continue
                side = position.get("side")
                if not side:
                    raw_side = (position.get("info") or {}).get("side")
                    if raw_side == "Buy":
                        side = "long"
                    elif raw_side == "Sell":
                        side = "short"
                if side == "long":
                    n_long += 1
                elif side == "short":
                    n_short += 1
            return n_long, n_short
        except ccxt.NetworkError:
            logger.exception("Network error while counting positions by side.")
            return 0, 0
        except Exception:
            logger.exception("Failed to count positions by side.")
            return 0, 0

    async def has_open_position(self, symbol: str) -> bool:
        if self.dry_run:
            return False
        try:
            await self.sync_time()
            positions = await self.exchange.fetch_positions(
                symbols=[symbol], params={"category": "linear"}
            )
            logger.info(
                f"Checking positions for {symbol}: found {len(positions)} records"
            )
            for position in positions:
                raw = position.get("size")
                if raw is None:
                    info = position.get("info") or {}
                    raw = info.get("size")
                if raw is None:
                    raw = position.get("contracts", 0)
                size = float(raw or 0.0)
                if size > 0:
                    return True
            return False
        except ccxt.NetworkError:
            logger.exception("Network error while checking position for %s.", symbol)
            return False
        except Exception:
            logger.exception("Failed to check position for %s.", symbol)
            return False

    def _open_position_row(
        self, symbol: str, positions: list[dict[str, Any]]
    ) -> dict[str, Any] | None:
        for position in positions:
            pos_sym = position.get("symbol")
            if pos_sym is not None and pos_sym != symbol:
                continue
            raw = position.get("size")
            if raw is None:
                info = position.get("info") or {}
                raw = info.get("size")
            if raw is None:
                raw = position.get("contracts", 0)
            size = float(raw or 0.0)
            if size > 0:
                return position
        return None

    async def get_position_pnl(self, symbol: str) -> dict[str, Any]:
        empty: dict[str, Any] = {
            "unrealized_pnl": 0.0,
            "pnl_percent": 0.0,
            "side": None,
            "contracts": 0.0,
            "entry_price": None,
        }
        if self.dry_run:
            return empty
        try:
            await self.sync_time()
            positions = await self.exchange.fetch_positions(
                symbols=[symbol], params={"category": "linear"}
            )
            position = self._open_position_row(symbol, positions)
            if position is None:
                return empty

            info = position.get("info") or {}
            upnl_raw = position.get("unrealizedPnl")
            if upnl_raw is None:
                upnl_raw = info.get("unrealisedPnl") or info.get("unrealizedPnl")
            unrealized_pnl = float(upnl_raw or 0.0)

            margin_raw = position.get("initialMargin")
            if margin_raw is None:
                margin_raw = info.get("positionIM")
            initial_margin = float(margin_raw or 0.0)

            if initial_margin > 0:
                pnl_percent = (unrealized_pnl / initial_margin) * 100.0
            else:
                notional_raw = position.get("notional")
                if notional_raw is None:
                    notional_raw = info.get("positionValue")
                notional = abs(float(notional_raw or 0.0))
                if notional > 0:
                    pnl_percent = (unrealized_pnl / notional) * 100.0
                else:
                    pnl_percent = 0.0

            contracts_raw = position.get("contracts")
            if contracts_raw is None:
                contracts_raw = info.get("size")
            contracts = float(contracts_raw or 0.0)

            side = position.get("side")
            if not side:
                raw_side = info.get("side")
                if raw_side == "Buy":
                    side = "long"
                elif raw_side == "Sell":
                    side = "short"

            entry_raw = position.get("entryPrice")
            if entry_raw is None:
                entry_raw = info.get("entryPrice") or info.get("avgPrice")
            entry_price_val = (
                float(entry_raw) if entry_raw is not None else None
            )

            return {
                "unrealized_pnl": unrealized_pnl,
                "pnl_percent": pnl_percent,
                "side": side,
                "contracts": contracts,
                "entry_price": entry_price_val,
            }
        except ccxt.NetworkError:
            logger.exception("Network error while fetching PnL for %s.", symbol)
            return empty
        except Exception:
            logger.exception("Failed to fetch PnL for %s.", symbol)
            return empty

    async def get_linear_symbol_leverage(self, symbol: str) -> int | None:
        """Текущее плечо контракта на бирже (linear), если доступно."""
        if self.dry_run:
            return None
        try:
            await self.sync_time()
            if not self._markets_loaded:
                await self.load_markets()
            lev_obj = await self.exchange.fetch_leverage(
                symbol, params={"category": "linear"}
            )
            if not isinstance(lev_obj, dict):
                return None
            v = lev_obj.get("longLeverage")
            if v is None:
                v = lev_obj.get("shortLeverage")
            return int(v) if v is not None else None
        except Exception:
            logger.debug(
                "get_linear_symbol_leverage: unavailable for %s", symbol, exc_info=True
            )
            return None

    async def close_position_market(
        self, symbol: str, side: str, amount: float
    ) -> dict[str, Any] | None:
        """Close an open position. `side` is the entry side: buy=long, sell=short."""
        if self.dry_run:
            fake_id = str(uuid.uuid4())
            logger.info(
                "DRY RUN: simulated close position (symbol=%s side=%s amount=%s).",
                symbol,
                side,
                amount,
            )
            return {"id": fake_id, "symbol": symbol, "status": "closed", "info": {"dry_run": True}}
        try:
            await self.sync_time()
            await self.exchange.load_markets()
            close_side = "sell" if side == "buy" else "buy"
            amount_adj = float(self.exchange.amount_to_precision(symbol, amount))
            if amount_adj <= 0:
                logger.warning(
                    "close_position_market: non-positive amount after precision (%s).",
                    amount_adj,
                )
                return None
            params: dict[str, Any] = {
                "category": "linear",
                "reduceOnly": True,
                "positionIdx": self._position_idx_for_entry_side(side),
            }
            order = await self.exchange.create_order(
                symbol,
                "market",
                close_side,
                amount_adj,
                params=params,
            )
            logger.info(
                "Position closed via market (symbol=%s entry_side=%s close_side=%s amount=%s): %s",
                symbol,
                side,
                close_side,
                amount_adj,
                order,
            )
            return order
        except ccxt.NetworkError:
            logger.exception(
                "Network error while closing position (symbol=%s side=%s amount=%s).",
                symbol,
                side,
                amount,
            )
            return None
        except Exception as e:
            logger.error(
                "[API ERROR] Не удалось закрыть позицию %s (entry_side=%s): %s",
                symbol,
                side,
                e,
            )
            logger.exception(
                "Failed to close position (symbol=%s side=%s amount=%s). Exchange error: %s",
                symbol,
                side,
                amount,
                e,
            )
            return None

    async def close(self) -> None:
        await self.exchange.close()


async def _run_example(manager: ExchangeManager) -> None:
    balance = await manager.get_usdt_balance()
    logger.info("Current testnet USDT balance: %.6f", balance)
    print(balance)


async def _main() -> None:
    manager = ExchangeManager()
    try:
        await _run_example(manager)
    finally:
        await manager.close()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    asyncio.run(_main())
