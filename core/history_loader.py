from __future__ import annotations

import calendar
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from core.exchange_manager import ExchangeManager

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HistoryRange:
    start_ms: int
    end_ms: int


class HistoryLoader:
    """Загрузка OHLCV; см. `ohlcv_missing_year_2025` для пропуска новых листингов."""

    _Y2025_START = pd.Timestamp("2025-01-01", tz="UTC")
    _Y2026_START = pd.Timestamp("2026-01-01", tz="UTC")

    def __init__(
        self,
        exchange: ExchangeManager,
        history_dir: str | Path = "history",
        batch_limit: int = 1000,
    ) -> None:
        self.exchange = exchange
        self.batch_limit = batch_limit
        self.history_dir = Path(history_dir)
        self.history_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def ohlcv_missing_year_2025(cls, df: pd.DataFrame | None) -> bool:
        """
        True, если в датафрейме нет ни одной свечи в календарном 2025 (UTC)
        (пустой датасет, только прогрев до 2025, новый листинг без истории и т.п.).
        """
        if df is None or df.empty:
            return True
        idx = df.index
        if not isinstance(idx, pd.DatetimeIndex):
            idx = pd.to_datetime(idx, utc=True)
        mask = (idx >= cls._Y2025_START) & (idx < cls._Y2026_START)
        return not bool(mask.any())

    @classmethod
    def log_skip_symbol_if_no_2025(
        cls,
        symbol: str,
        frames: dict[str, pd.DataFrame],
    ) -> bool:
        """
        Логирует предупреждение и возвращает True, если символ нужно пропустить
        (нет данных за 2025 по любому из переданных ТФ).
        """
        for tf, df in frames.items():
            if cls.ohlcv_missing_year_2025(df):
                logger.warning(
                    "%s: пропуск бэктеста — нет OHLCV за 2025 (%s), "
                    "вероятно новый листинг или нет истории на бирже.",
                    symbol,
                    tf,
                )
                return True
        return False

    @staticmethod
    def year_2025_range() -> HistoryRange:
        start_dt = datetime(2025, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        end_dt = datetime(2025, 12, 31, 23, 59, 59, tzinfo=timezone.utc)
        return HistoryRange(
            start_ms=int(start_dt.timestamp() * 1000),
            end_ms=int(end_dt.timestamp() * 1000),
        )

    @staticmethod
    def month_2025_range(month: int) -> HistoryRange:
        if month < 1 or month > 12:
            raise ValueError("month must be 1..12")
        start_dt = datetime(2025, month, 1, 0, 0, 0, tzinfo=timezone.utc)
        last_day = calendar.monthrange(2025, month)[1]
        end_dt = datetime(2025, month, last_day, 23, 59, 59, tzinfo=timezone.utc)
        return HistoryRange(
            start_ms=int(start_dt.timestamp() * 1000),
            end_ms=int(end_dt.timestamp() * 1000),
        )

    async def load_2025(self, symbol: str, timeframe: str) -> pd.DataFrame:
        period = self.year_2025_range()
        return await self.load_range(symbol, timeframe, period.start_ms, period.end_ms)

    async def load_month_2025(
        self, symbol: str, timeframe: str, month: int
    ) -> pd.DataFrame:
        period = self.month_2025_range(month)
        return await self.load_range(symbol, timeframe, period.start_ms, period.end_ms)

    async def load_year_2025(self, symbol: str, timeframe: str) -> pd.DataFrame:
        period = self.year_2025_range()
        return await self.load_range(symbol, timeframe, period.start_ms, period.end_ms)

    async def load_year_2025_with_warmup(
        self,
        symbol: str,
        timeframe: str,
        warmup_bars: int = 200,
    ) -> pd.DataFrame:
        """Весь 2025 UTC + `warmup_bars` свечей до 01.01.2025 для индикаторов."""
        await self.exchange.load_markets()
        period = self.year_2025_range()
        tf_ms = int(self.exchange.exchange.parse_timeframe(timeframe) * 1000)
        start_ms = period.start_ms - warmup_bars * tf_ms
        return await self.load_range(symbol, timeframe, start_ms, period.end_ms)

    @staticmethod
    def quarter_2025_range(quarter: int) -> HistoryRange:
        if quarter not in (1, 2, 3, 4):
            raise ValueError("quarter must be 1..4")
        start_month = {1: 1, 2: 4, 3: 7, 4: 10}[quarter]
        end_month = start_month + 2
        start_dt = datetime(2025, start_month, 1, 0, 0, 0, tzinfo=timezone.utc)
        last_day = calendar.monthrange(2025, end_month)[1]
        end_dt = datetime(2025, end_month, last_day, 23, 59, 59, tzinfo=timezone.utc)
        return HistoryRange(
            start_ms=int(start_dt.timestamp() * 1000),
            end_ms=int(end_dt.timestamp() * 1000),
        )

    async def load_quarter_2025(
        self, symbol: str, timeframe: str, quarter: int
    ) -> pd.DataFrame:
        period = self.quarter_2025_range(quarter)
        return await self.load_range(symbol, timeframe, period.start_ms, period.end_ms)

    async def load_quarter_2025_with_warmup(
        self,
        symbol: str,
        timeframe: str,
        quarter: int,
        warmup_bars: int = 100,
    ) -> pd.DataFrame:
        """
        Q3 (или др. квартал) + N полных свечей до начала квартала для прогрева индикаторов.
        """
        await self.exchange.load_markets()
        period = self.quarter_2025_range(quarter)
        tf_ms = int(self.exchange.exchange.parse_timeframe(timeframe) * 1000)
        start_ms = period.start_ms - warmup_bars * tf_ms
        return await self.load_range(symbol, timeframe, start_ms, period.end_ms)

    async def load_range(
        self,
        symbol: str,
        timeframe: str,
        start_ms: int,
        end_ms: int,
    ) -> pd.DataFrame:
        cache_path = self._cache_path(symbol, timeframe, start_ms, end_ms)
        if cache_path.exists():
            return self._read_cache(cache_path)

        await self.exchange.load_markets()
        tf_ms = int(self.exchange.exchange.parse_timeframe(timeframe) * 1000)
        since = start_ms
        rows: list[list[float]] = []

        while since <= end_ms:
            await self.exchange.sync_time()
            batch = await self.exchange.exchange.fetch_ohlcv(
                symbol=symbol,
                timeframe=timeframe,
                since=since,
                limit=self.batch_limit,
                params={"category": "linear"},
            )
            if not batch:
                break

            for row in batch:
                ts = int(row[0])
                if ts < start_ms:
                    continue
                if ts > end_ms:
                    continue
                rows.append(row)

            last_ts = int(batch[-1][0])
            next_since = last_ts + tf_ms
            if next_since <= since:
                break
            since = next_since

            if len(batch) < self.batch_limit:
                break

        df = self._rows_to_df(rows)
        self._write_cache(cache_path, df)
        return df

    async def load_range_adaptive(
        self,
        symbol: str,
        timeframe: str,
        start_ms: int,
        end_ms: int,
        scan_step_days: int = 30,
    ) -> pd.DataFrame:
        """
        Адаптивная загрузка: если у монеты нет истории с `start_ms`, ищет первую
        доступную свечу шагами `scan_step_days` и далее догружает до `end_ms`.
        Не падает на «молодых» листингах.
        """
        cache_path = self._cache_path(
            symbol, timeframe, start_ms, end_ms
        ).with_name(
            self._cache_path(symbol, timeframe, start_ms, end_ms).name.replace(
                ".csv", "_adaptive.csv"
            )
        )
        if cache_path.exists():
            return self._read_cache(cache_path)

        await self.exchange.load_markets()
        tf_ms = int(self.exchange.exchange.parse_timeframe(timeframe) * 1000)
        step_ms = max(int(scan_step_days * 24 * 60 * 60 * 1000), tf_ms)

        first_since = start_ms
        probe_rows: list[list[float]] = []
        while first_since <= end_ms:
            try:
                await self.exchange.sync_time()
                probe_rows = await self.exchange.exchange.fetch_ohlcv(
                    symbol=symbol,
                    timeframe=timeframe,
                    since=first_since,
                    limit=5,
                    params={"category": "linear"},
                )
            except Exception:
                logger.warning(
                    "%s %s: ошибка probe на since=%s, сдвигаем окно.",
                    symbol,
                    timeframe,
                    first_since,
                    exc_info=True,
                )
                first_since += step_ms
                continue

            if probe_rows:
                break
            first_since += step_ms

        if not probe_rows:
            logger.warning(
                "%s %s: данных в запрошенном диапазоне нет, возвращаем пустой df.",
                symbol,
                timeframe,
            )
            empty = self._rows_to_df([])
            self._write_cache(cache_path, empty)
            return empty

        since = max(start_ms, int(probe_rows[0][0]))
        rows: list[list[float]] = []
        while since <= end_ms:
            try:
                await self.exchange.sync_time()
                batch = await self.exchange.exchange.fetch_ohlcv(
                    symbol=symbol,
                    timeframe=timeframe,
                    since=since,
                    limit=self.batch_limit,
                    params={"category": "linear"},
                )
            except Exception:
                logger.warning(
                    "%s %s: fetch ошибка на since=%s, продолжаем со следующего окна.",
                    symbol,
                    timeframe,
                    since,
                    exc_info=True,
                )
                since += step_ms
                continue

            if not batch:
                since += step_ms
                continue

            for row in batch:
                ts = int(row[0])
                if start_ms <= ts <= end_ms:
                    rows.append(row)

            last_ts = int(batch[-1][0])
            next_since = last_ts + tf_ms
            if next_since <= since:
                since += step_ms
            else:
                since = next_since

            if len(batch) < self.batch_limit:
                since += step_ms

        df = self._rows_to_df(rows)
        self._write_cache(cache_path, df)
        return df

    async def load_since_2021_adaptive(
        self,
        symbol: str,
        timeframe: str,
    ) -> pd.DataFrame:
        start_dt = datetime(2021, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        end_dt = datetime.now(timezone.utc)
        return await self.load_range_adaptive(
            symbol=symbol,
            timeframe=timeframe,
            start_ms=int(start_dt.timestamp() * 1000),
            end_ms=int(end_dt.timestamp() * 1000),
        )

    def _cache_path(
        self, symbol: str, timeframe: str, start_ms: int, end_ms: int
    ) -> Path:
        safe_symbol = symbol.replace("/", "_").replace(":", "_")
        return self.history_dir / f"{safe_symbol}_{timeframe}_{start_ms}_{end_ms}.csv"

    @staticmethod
    def _rows_to_df(rows: list[list[float]]) -> pd.DataFrame:
        if not rows:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        df = pd.DataFrame(
            rows, columns=["timestamp", "open", "high", "low", "close", "volume"]
        )
        df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        df.set_index("timestamp", inplace=True)
        return df[["open", "high", "low", "close", "volume"]]

    @staticmethod
    def _write_cache(path: Path, df: pd.DataFrame) -> None:
        payload = df.reset_index().copy()
        payload["timestamp"] = payload["timestamp"].astype(str)
        payload.to_csv(path, index=False)

    @staticmethod
    def _read_cache(path: Path) -> pd.DataFrame:
        df = pd.read_csv(path)
        if df.empty:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df.set_index("timestamp", inplace=True)
        cols = ["open", "high", "low", "close", "volume"]
        for col in cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df[cols].dropna()
        return df
