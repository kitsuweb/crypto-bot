"""Async SQLite persistence (aiosqlite): trades + daily_stats (UTC)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import aiosqlite

_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = _ROOT / "data" / "bot_persistence.db"

STATUS_OPEN = "open"
STATUS_CLOSED = "closed"


class DbManager:
    """
    Таблица `trades`: поля по ТЗ + id и служебные колонки для движка
    (initial_sl, take_profit, trail_anchor, max_r_reached, open/close_time).
    """

    def __init__(self, db_path: Path | None = None) -> None:
        self._path = str(db_path or DEFAULT_DB_PATH)
        Path(self._path).parent.mkdir(parents=True, exist_ok=True)

    async def setup(self) -> None:
        async with aiosqlite.connect(self._path) as conn:
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    entry_price REAL NOT NULL,
                    amount REAL NOT NULL,
                    current_sl REAL,
                    status TEXT NOT NULL DEFAULT 'open',
                    pnl REAL,
                    open_time TEXT NOT NULL,
                    close_time TEXT,
                    initial_sl REAL,
                    take_profit REAL,
                    trail_anchor REAL,
                    max_r_reached REAL NOT NULL DEFAULT 0,
                    breakeven_notified INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            cur_cols = await conn.execute("PRAGMA table_info(trades)")
            col_names = {str(r[1]) for r in await cur_cols.fetchall()}
            if "breakeven_notified" not in col_names:
                await conn.execute(
                    "ALTER TABLE trades ADD COLUMN breakeven_notified INTEGER NOT NULL DEFAULT 0"
                )
            if "pnl_gross" not in col_names:
                await conn.execute("ALTER TABLE trades ADD COLUMN pnl_gross REAL")
            if "fee_paid" not in col_names:
                await conn.execute("ALTER TABLE trades ADD COLUMN fee_paid REAL")
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS daily_stats (
                    day TEXT PRIMARY KEY,
                    total_pnl REAL NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                )
                """
            )
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            await conn.commit()

    @staticmethod
    def _utc_now_iso() -> str:
        return datetime.now(timezone.utc).replace(microsecond=0).isoformat()

    @staticmethod
    def _day_utc_from_iso(ts_iso: str) -> str:
        return ts_iso[:10]

    async def insert_open_trade(
        self,
        *,
        symbol: str,
        side: str,
        entry_price: float,
        amount: float,
        initial_sl: float | None,
        current_sl: float | None,
        take_profit: float | None = None,
        trail_anchor: float | None = None,
    ) -> int:
        ts = self._utc_now_iso()
        async with aiosqlite.connect(self._path) as conn:
            cur = await conn.execute(
                """
                INSERT INTO trades (
                    symbol, side, entry_price, amount,
                    current_sl, status, pnl, open_time, close_time,
                    initial_sl, take_profit, trail_anchor, max_r_reached,
                    breakeven_notified
                )
                VALUES (?, ?, ?, ?, ?, ?, NULL, ?, NULL, ?, ?, ?, 0, 0)
                """,
                (
                    symbol,
                    side,
                    float(entry_price),
                    float(amount),
                    current_sl,
                    STATUS_OPEN,
                    ts,
                    initial_sl,
                    take_profit,
                    trail_anchor,
                ),
            )
            new_id = int(cur.lastrowid)
            await conn.commit()
            return new_id

    async def update_sl_trail(
        self,
        trade_id: int,
        *,
        current_sl: float | None = None,
        trail_anchor: float | None = None,
        take_profit: float | None = None,
        max_r_reached: float | None = None,
    ) -> None:
        sets: list[str] = []
        args: list[Any] = []
        if current_sl is not None:
            sets.append("current_sl = ?")
            args.append(float(current_sl))
        if trail_anchor is not None:
            sets.append("trail_anchor = ?")
            args.append(float(trail_anchor))
        if take_profit is not None:
            sets.append("take_profit = ?")
            args.append(float(take_profit))
        if max_r_reached is not None:
            sets.append("max_r_reached = ?")
            args.append(float(max_r_reached))
        if not sets:
            return
        args.append(int(trade_id))
        async with aiosqlite.connect(self._path) as conn:
            await conn.execute(
                f"UPDATE trades SET {', '.join(sets)} WHERE id = ?",
                tuple(args),
            )
            await conn.commit()

    async def set_breakeven_notified(self, trade_id: int, value: bool = True) -> None:
        v = 1 if value else 0
        async with aiosqlite.connect(self._path) as conn:
            await conn.execute(
                "UPDATE trades SET breakeven_notified = ? WHERE id = ?",
                (v, int(trade_id)),
            )
            await conn.commit()

    async def _upsert_daily_pnl(
        self, conn: aiosqlite.Connection, day: str, delta: float
    ) -> None:
        now = self._utc_now_iso()
        cur = await conn.execute(
            "SELECT total_pnl FROM daily_stats WHERE day = ?", (day,)
        )
        row = await cur.fetchone()
        if row is None:
            await conn.execute(
                "INSERT INTO daily_stats (day, total_pnl, updated_at) VALUES (?, ?, ?)",
                (day, float(delta), now),
            )
        else:
            new_total = float(row[0]) + float(delta)
            await conn.execute(
                "UPDATE daily_stats SET total_pnl = ?, updated_at = ? WHERE day = ?",
                (new_total, now, day),
            )

    async def close_trade(
        self,
        trade_id: int,
        *,
        pnl: float,
        close_time_iso: str | None = None,
        pnl_gross: float | None = None,
        fee_paid: float | None = None,
    ) -> None:
        ct = close_time_iso or self._utc_now_iso()
        day = self._day_utc_from_iso(ct)
        async with aiosqlite.connect(self._path) as conn:
            if pnl_gross is not None or fee_paid is not None:
                cur = await conn.execute(
                    """
                    UPDATE trades
                    SET status = ?, pnl = ?, close_time = ?,
                        pnl_gross = ?, fee_paid = ?
                    WHERE id = ? AND status = ?
                    """,
                    (
                        STATUS_CLOSED,
                        float(pnl),
                        ct,
                        float(pnl_gross) if pnl_gross is not None else None,
                        float(fee_paid) if fee_paid is not None else None,
                        int(trade_id),
                        STATUS_OPEN,
                    ),
                )
            else:
                cur = await conn.execute(
                    """
                    UPDATE trades
                    SET status = ?, pnl = ?, close_time = ?
                    WHERE id = ? AND status = ?
                    """,
                    (STATUS_CLOSED, float(pnl), ct, int(trade_id), STATUS_OPEN),
                )
            n = cur.rowcount
            if n is not None and n > 0:
                await self._upsert_daily_pnl(conn, day, float(pnl))
            await conn.commit()

    async def close_trade_external(
        self,
        trade_id: int,
        *,
        pnl: float = 0.0,
        close_time_iso: str | None = None,
        pnl_gross: float | None = None,
        fee_paid: float | None = None,
    ) -> None:
        await self.close_trade(
            trade_id,
            pnl=pnl,
            close_time_iso=close_time_iso,
            pnl_gross=pnl_gross,
            fee_paid=fee_paid,
        )

    async def close_trade_latest_open_by_symbol(
        self,
        symbol: str,
        *,
        pnl: float,
        pnl_gross: float | None = None,
        fee_paid: float | None = None,
    ) -> bool:
        async with aiosqlite.connect(self._path) as conn:
            cur = await conn.execute(
                """
                SELECT id FROM trades
                WHERE symbol = ? AND status = ?
                ORDER BY id DESC LIMIT 1
                """,
                (symbol, STATUS_OPEN),
            )
            row = await cur.fetchone()
            if row is None:
                return False
            tid = int(row[0])
        await self.close_trade(
            tid,
            pnl=float(pnl),
            pnl_gross=pnl_gross,
            fee_paid=fee_paid,
        )
        return True

    async def get_open_trades(self) -> list[dict[str, Any]]:
        async with aiosqlite.connect(self._path) as conn:
            conn.row_factory = aiosqlite.Row
            cur = await conn.execute(
                """
                SELECT id, symbol, side, entry_price, amount,
                       initial_sl, current_sl, max_r_reached,
                       take_profit, trail_anchor, open_time, status,
                       breakeven_notified
                FROM trades
                WHERE status = ?
                ORDER BY id ASC
                """,
                (STATUS_OPEN,),
            )
            rows = await cur.fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["qty"] = float(d.get("amount") or 0.0)
            d["stop_loss"] = (
                float(d["current_sl"]) if d.get("current_sl") is not None else 0.0
            )
            d["initial_sl"] = (
                float(d["initial_sl"]) if d.get("initial_sl") is not None else None
            )
            d["breakeven_notified"] = bool(int(d.get("breakeven_notified") or 0))
            out.append(d)
        return out

    async def get_today_realized_pnl_utc(self) -> float:
        day = datetime.now(timezone.utc).date().isoformat()
        async with aiosqlite.connect(self._path) as conn:
            cur = await conn.execute(
                "SELECT total_pnl FROM daily_stats WHERE day = ?", (day,)
            )
            row = await cur.fetchone()
            if row is not None:
                return float(row[0])
            cur2 = await conn.execute(
                """
                SELECT COALESCE(SUM(pnl), 0)
                FROM trades
                WHERE status = ? AND substr(close_time, 1, 10) = ?
                """,
                (STATUS_CLOSED, day),
            )
            row2 = await cur2.fetchone()
            return float(row2[0] if row2 else 0.0)

    async def get_today_closed_trade_stats(self) -> tuple[int, float]:
        day = datetime.now(timezone.utc).date().isoformat()
        async with aiosqlite.connect(self._path) as conn:
            cur = await conn.execute(
                """
                SELECT COUNT(*), COALESCE(SUM(pnl), 0)
                FROM trades
                WHERE status = ? AND substr(close_time, 1, 10) = ?
                """,
                (STATUS_CLOSED, day),
            )
            row = await cur.fetchone()
            return int(row[0]), float(row[1])

    async def get_recent_daily_stats(self, days: int = 14) -> list[tuple[str, float]]:
        async with aiosqlite.connect(self._path) as conn:
            cur = await conn.execute(
                """
                SELECT day, total_pnl FROM daily_stats
                ORDER BY day DESC
                LIMIT ?
                """,
                (int(days),),
            )
            rows = await cur.fetchall()
        return [(str(r[0]), float(r[1])) for r in rows]

    async def get_daily_stats_chronological_all(self) -> list[tuple[str, float]]:
        """Все дни по возрастанию для графика эквити."""
        async with aiosqlite.connect(self._path) as conn:
            cur = await conn.execute(
                """
                SELECT day, total_pnl FROM daily_stats
                ORDER BY day ASC
                """
            )
            rows = await cur.fetchall()
        return [(str(r[0]), float(r[1])) for r in rows]

    async def get_daily_stats_pnl_for_day(self, day_iso: str) -> float | None:
        async with aiosqlite.connect(self._path) as conn:
            cur = await conn.execute(
                "SELECT total_pnl FROM daily_stats WHERE day = ?", (day_iso,)
            )
            row = await cur.fetchone()
        if row is None:
            return None
        return float(row[0])

    async def count_closed_trades_on_day(self, day_iso: str) -> int:
        async with aiosqlite.connect(self._path) as conn:
            cur = await conn.execute(
                """
                SELECT COUNT(*) FROM trades
                WHERE status = ? AND substr(close_time, 1, 10) = ?
                """,
                (STATUS_CLOSED, day_iso),
            )
            row = await cur.fetchone()
        return int(row[0]) if row else 0

    async def sum_closed_pnl_on_day(self, day_iso: str) -> float:
        """Сумма pnl закрытых сделок за календарный день UTC (если нет строки daily_stats)."""
        async with aiosqlite.connect(self._path) as conn:
            cur = await conn.execute(
                """
                SELECT COALESCE(SUM(pnl), 0) FROM trades
                WHERE status = ? AND substr(close_time, 1, 10) = ?
                """,
                (STATUS_CLOSED, day_iso),
            )
            row = await cur.fetchone()
        return float(row[0] if row else 0.0)

    async def get_recent_closed_trades(self, limit: int = 10) -> list[dict[str, Any]]:
        lim = max(1, min(int(limit), 50))
        async with aiosqlite.connect(self._path) as conn:
            conn.row_factory = aiosqlite.Row
            cur = await conn.execute(
                """
                SELECT symbol, side, entry_price, amount, pnl, close_time
                FROM trades
                WHERE status = ? AND close_time IS NOT NULL
                ORDER BY close_time DESC
                LIMIT ?
                """,
                (STATUS_CLOSED, lim),
            )
            rows = await cur.fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            entry = float(d.get("entry_price") or 0.0)
            amt = float(d.get("amount") or 0.0)
            pnl = float(d.get("pnl") or 0.0)
            notional = abs(entry * amt)
            roi_pct = (pnl / notional) * 100.0 if notional > 1e-12 else 0.0
            d["roi_pct"] = roi_pct
            out.append(d)
        return out

    async def get_all_trades(
        self, *, limit: int = 50, offset: int = 0
    ) -> list[dict[str, Any]]:
        lim = max(1, min(int(limit), 500))
        off = max(0, int(offset))
        async with aiosqlite.connect(self._path) as conn:
            conn.row_factory = aiosqlite.Row
            cur = await conn.execute(
                """
                SELECT symbol, side, entry_price, amount, pnl, close_time
                FROM trades
                WHERE status = ? AND close_time IS NOT NULL
                ORDER BY close_time DESC
                LIMIT ? OFFSET ?
                """,
                (STATUS_CLOSED, lim, off),
            )
            rows = await cur.fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            entry = float(d.get("entry_price") or 0.0)
            amt = float(d.get("amount") or 0.0)
            pnl = float(d.get("pnl") or 0.0)
            notional = abs(entry * amt)
            d["roi_pct"] = (pnl / notional) * 100.0 if notional > 1e-12 else 0.0
            out.append(d)
        return out

    async def get_setting(self, key: str, default: str | None = None) -> str | None:
        async with aiosqlite.connect(self._path) as conn:
            cur = await conn.execute("SELECT value FROM settings WHERE key = ?", (key,))
            row = await cur.fetchone()
        if row is None:
            return default
        return str(row[0])

    async def set_setting(self, key: str, value: str) -> None:
        async with aiosqlite.connect(self._path) as conn:
            await conn.execute(
                """
                INSERT INTO settings(key, value)
                VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value
                """,
                (str(key), str(value)),
            )
            await conn.commit()

    async def delete_setting(self, key: str) -> None:
        async with aiosqlite.connect(self._path) as conn:
            await conn.execute("DELETE FROM settings WHERE key = ?", (str(key),))
            await conn.commit()

    async def format_daily_stats_block(self, days: int = 14) -> str:
        rows = await self.get_recent_daily_stats(days)
        if not rows:
            return "История daily_stats: пока нет записей."
        lines = ["История PnL (UTC, daily_stats):"]
        for day, pnl in rows:
            lines.append(f"  {day}: {pnl:+.4f} USDT")
        return "\n".join(lines)

    async def clear_all_trades_dry_run(self) -> None:
        async with aiosqlite.connect(self._path) as conn:
            await conn.execute("DELETE FROM trades")
            await conn.execute("DELETE FROM daily_stats")
            await conn.commit()
