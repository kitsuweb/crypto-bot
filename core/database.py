"""SQLite persistence for trades (trading_bot.db in project root)."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = _ROOT / "trading_bot.db"

STATUS_OPEN = "OPEN"
STATUS_CLOSED = "CLOSED"


class TradeDatabase:
    def __init__(self, db_path: Path | None = None) -> None:
        self._path = db_path or DEFAULT_DB_PATH
        self._ensure_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._path)
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    entry_price REAL NOT NULL,
                    qty REAL,
                    stop_loss REAL,
                    take_profit REAL,
                    trail_anchor REAL,
                    exit_price REAL,
                    pnl_usdt REAL,
                    pnl_pct REAL,
                    status TEXT NOT NULL DEFAULT 'OPEN',
                    timestamp TEXT NOT NULL
                )
                """
            )
            cols = {r[1] for r in conn.execute("PRAGMA table_info(trades)").fetchall()}
            if cols and "qty" not in cols:
                try:
                    conn.execute("ALTER TABLE trades ADD COLUMN qty REAL")
                except sqlite3.OperationalError:
                    pass
            if cols and "stop_loss" not in cols:
                try:
                    conn.execute("ALTER TABLE trades ADD COLUMN stop_loss REAL")
                except sqlite3.OperationalError:
                    pass
            if cols and "take_profit" not in cols:
                try:
                    conn.execute("ALTER TABLE trades ADD COLUMN take_profit REAL")
                except sqlite3.OperationalError:
                    pass
            if cols and "trail_anchor" not in cols:
                try:
                    conn.execute("ALTER TABLE trades ADD COLUMN trail_anchor REAL")
                except sqlite3.OperationalError:
                    pass
            if cols and "status" not in cols:
                try:
                    conn.execute(
                        "ALTER TABLE trades ADD COLUMN status TEXT NOT NULL DEFAULT 'OPEN'"
                    )
                except sqlite3.OperationalError:
                    pass
                if "closed_at" in cols:
                    conn.execute(
                        """
                        UPDATE trades
                        SET status = 'CLOSED'
                        WHERE exit_price IS NOT NULL OR closed_at IS NOT NULL
                        """
                    )
                else:
                    conn.execute(
                        """
                        UPDATE trades
                        SET status = 'CLOSED'
                        WHERE exit_price IS NOT NULL
                        """
                    )
                conn.commit()
            conn.commit()

    def add_trade(
        self,
        symbol: str,
        side: str,
        entry_price: float,
        qty: float | None = None,
        stop_loss: float | None = None,
        take_profit: float | None = None,
        trail_anchor: float | None = None,
    ) -> int:
        """Record position open. Returns trade id."""
        ts = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO trades (
                    symbol, side, entry_price, qty, stop_loss, take_profit, trail_anchor,
                    exit_price, pnl_usdt, pnl_pct,
                    status, timestamp
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, ?, ?)
                """,
                (
                    symbol,
                    side,
                    entry_price,
                    qty,
                    stop_loss,
                    take_profit,
                    trail_anchor,
                    STATUS_OPEN,
                    ts,
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def close_trade(
        self,
        trade_id: int,
        exit_price: float,
        pnl_usdt: float,
        pnl_pct: float,
    ) -> None:
        closed_ts = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE trades
                SET exit_price = ?, pnl_usdt = ?, pnl_pct = ?,
                    status = ?, timestamp = ?
                WHERE id = ?
                """,
                (exit_price, pnl_usdt, pnl_pct, STATUS_CLOSED, closed_ts, trade_id),
            )
            conn.commit()

    def close_trade_latest_open(
        self,
        symbol: str,
        exit_price: float,
        pnl_usdt: float,
        pnl_pct: float,
    ) -> bool:
        closed_ts = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE trades
                SET exit_price = ?, pnl_usdt = ?, pnl_pct = ?,
                    status = ?, timestamp = ?
                WHERE id = (
                    SELECT id FROM trades
                    WHERE symbol = ? AND status = ?
                    ORDER BY id DESC
                    LIMIT 1
                )
                """,
                (
                    exit_price,
                    pnl_usdt,
                    pnl_pct,
                    STATUS_CLOSED,
                    closed_ts,
                    symbol,
                    STATUS_OPEN,
                ),
            )
            conn.commit()
            return cur.rowcount > 0

    def get_daily_pnl(self) -> float:
        """Net PnL (USDT) for trades closed today (UTC), by close timestamp."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT COALESCE(SUM(pnl_usdt), 0)
                FROM trades
                WHERE status = ?
                  AND date(timestamp) = date('now')
                """,
                (STATUS_CLOSED,),
            ).fetchone()
            return float(row[0] if row else 0.0)

    def get_today_trade_stats(self) -> tuple[int, float]:
        """Closed trades today (UTC): count and sum(pnl_usdt)."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*), COALESCE(SUM(pnl_usdt), 0)
                FROM trades
                WHERE status = ?
                  AND date(timestamp) = date('now')
                """,
                (STATUS_CLOSED,),
            ).fetchone()
            return int(row[0]), float(row[1])

    def clear_all_trades(self) -> None:
        """Полная очистка таблицы trades (для clean-start в DRY_RUN)."""
        with self._connect() as conn:
            conn.execute("DELETE FROM trades")
            conn.commit()

    def get_open_trades(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, symbol, side, entry_price, qty, stop_loss, take_profit, trail_anchor
                FROM trades
                WHERE status = ?
                ORDER BY id ASC
                """,
                (STATUS_OPEN,),
            ).fetchall()
            return [dict(r) for r in rows]

    def update_trade_protection(
        self,
        trade_id: int,
        *,
        stop_loss: float | None = None,
        take_profit: float | None = None,
        trail_anchor: float | None = None,
    ) -> None:
        sets: list[str] = []
        args: list[float | int] = []
        if stop_loss is not None:
            sets.append("stop_loss = ?")
            args.append(float(stop_loss))
        if take_profit is not None:
            sets.append("take_profit = ?")
            args.append(float(take_profit))
        if trail_anchor is not None:
            sets.append("trail_anchor = ?")
            args.append(float(trail_anchor))
        if not sets:
            return
        args.append(int(trade_id))
        with self._connect() as conn:
            conn.execute(
                f"UPDATE trades SET {', '.join(sets)} WHERE id = ?",
                tuple(args),
            )
            conn.commit()
