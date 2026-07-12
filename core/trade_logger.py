"""Append-only CSV log of closed trades at project root (trades.csv)."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
TRADES_CSV_PATH = _ROOT / "trades.csv"

_NEW_HEADER = [
    "Дата",
    "Символ",
    "Сторона",
    "PnL_net_USDT",
    "PnL_gross_USDT",
    "Fee_USDT",
]


def _csv_is_legacy_format(path: Path) -> bool:
    with path.open("r", encoding="utf-8") as rf:
        first = rf.readline()
    parts = [p.strip() for p in first.split(",")]
    return len(parts) == 4 and parts[-1] == "Профит"


def append_trade_close(
    symbol: str,
    side: str,
    profit_usdt: float,
    *,
    pnl_gross_usdt: float | None = None,
    fee_usdt: float | None = None,
) -> None:
    """profit_usdt = net after fees when breakdown is passed; DB remains source of truth for gross/fee."""
    path = TRADES_CSV_PATH
    exists = path.exists()
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    gross_s = (
        f"{pnl_gross_usdt:.8f}" if pnl_gross_usdt is not None else ""
    )
    fee_s = f"{fee_usdt:.8f}" if fee_usdt is not None else ""

    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not exists:
            writer.writerow(_NEW_HEADER)
            writer.writerow(
                [
                    ts,
                    symbol,
                    side,
                    f"{profit_usdt:.8f}",
                    gross_s,
                    fee_s,
                ]
            )
            return

        if _csv_is_legacy_format(path):
            writer.writerow([ts, symbol, side, f"{profit_usdt:.8f}"])
            return

        writer.writerow(
            [
                ts,
                symbol,
                side,
                f"{profit_usdt:.8f}",
                gross_s,
                fee_s,
            ]
        )
