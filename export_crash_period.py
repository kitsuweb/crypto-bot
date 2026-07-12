#!/usr/bin/env python3
from __future__ import annotations

import csv
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parent
CSV_SOURCE = ROOT / "live_trades_full.csv"
DB_SOURCE = ROOT / "data" / "bot_persistence.db"
OUT_FILE = ROOT / "vps_crash_23_04.csv"

WINDOW_START = datetime(2026, 4, 23, 2, 30, 0, tzinfo=timezone.utc)
WINDOW_END = datetime(2026, 4, 23, 10, 20, 0, tzinfo=timezone.utc)


def parse_ts(raw: str | None) -> datetime | None:
    if not raw:
        return None
    s = str(raw).strip().replace("Z", "+00:00").replace(" UTC", "+00:00")
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        try:
            dt = datetime.strptime(s, "%Y-%m-%d %H:%M:%S")
            dt = dt.replace(tzinfo=timezone.utc)
        except ValueError:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def in_window(entry_time: datetime | None) -> bool:
    return entry_time is not None and WINDOW_START <= entry_time <= WINDOW_END


def to_float(raw: str | float | int | None) -> float:
    try:
        return float(raw) if raw not in (None, "") else 0.0
    except (TypeError, ValueError):
        return 0.0


def pick_first(row: dict[str, str], names: Iterable[str]) -> str:
    for name in names:
        if name in row and row[name] not in (None, ""):
            return row[name]
    return ""


def hold_seconds(entry_raw: str | None, exit_raw: str | None) -> float:
    entry = parse_ts(entry_raw)
    exit_ = parse_ts(exit_raw)
    if entry is None or exit_ is None:
        return 0.0
    return max(0.0, (exit_ - entry).total_seconds())


def export_from_csv() -> tuple[int, float, float]:
    with CSV_SOURCE.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        rows = [r for r in reader if in_window(parse_ts(r.get("Entry_Time")))]
        fieldnames = reader.fieldnames or []

    with OUT_FILE.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    total_pnl = sum(
        to_float(
            pick_first(
                row,
                (
                    "Net_PnL",
                    "Net PnL",
                    "Realized_PnL",
                    "pnl",
                ),
            )
        )
        for row in rows
    )
    avg_hold = (
        sum(hold_seconds(r.get("Entry_Time"), r.get("Exit_Time")) for r in rows) / len(rows)
        if rows
        else 0.0
    )
    return len(rows), total_pnl, avg_hold


def export_from_db() -> tuple[int, float, float]:
    conn = sqlite3.connect(str(DB_SOURCE))
    conn.row_factory = sqlite3.Row
    cur = conn.execute(
        """
        SELECT
            symbol AS Symbol,
            side AS Side,
            open_time AS Entry_Time,
            close_time AS Exit_Time,
            entry_price AS Entry_Price,
            amount AS Exec_Qty,
            pnl AS Net_PnL
        FROM trades
        WHERE status = 'closed'
        ORDER BY open_time ASC, id ASC
        """
    )
    raw_rows = [dict(r) for r in cur.fetchall()]
    conn.close()

    rows = [r for r in raw_rows if in_window(parse_ts(r.get("Entry_Time")))]
    fieldnames = ["Symbol", "Side", "Entry_Time", "Exit_Time", "Entry_Price", "Exec_Qty", "Net_PnL"]
    with OUT_FILE.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    total_pnl = sum(to_float(r.get("Net_PnL")) for r in rows)
    avg_hold = (
        sum(hold_seconds(r.get("Entry_Time"), r.get("Exit_Time")) for r in rows) / len(rows)
        if rows
        else 0.0
    )
    return len(rows), total_pnl, avg_hold


def main() -> None:
    if CSV_SOURCE.is_file():
        source = f"CSV {CSV_SOURCE.name}"
        count, pnl, avg_hold = export_from_csv()
    elif DB_SOURCE.is_file():
        source = f"SQLite {DB_SOURCE}"
        count, pnl, avg_hold = export_from_db()
    else:
        raise SystemExit(
            "Source not found: expected live_trades_full.csv or data/bot_persistence.db"
        )

    avg_hold_min = avg_hold / 60.0
    print(f"Source: {source}")
    print(f"Window UTC: {WINDOW_START.isoformat()} .. {WINDOW_END.isoformat()}")
    print(f"Saved: {OUT_FILE}")
    print(f"Total trades: {count}")
    print(f"Net PnL sum: {pnl:.8f}")
    print(f"Average hold time: {avg_hold_min:.2f} min ({avg_hold:.2f} sec)")


if __name__ == "__main__":
    main()
