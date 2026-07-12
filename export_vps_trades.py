#!/usr/bin/env python3
"""
Export closed bot trades for reconciliation (UTC window on *entry* / open_time).

Primary source: SQLite `data/bot_persistence.db` — table `trades` (same as `main.py` via `DbManager`).
Optional: `--from-csv` reads an existing export like `live_trades_full.csv` instead.

Exit price is not stored in SQLite; it is reconstructed from entry, side, amount, and realized PnL
(linear USDT PnL ≈ price delta × |amount| in coin units).
"""

from __future__ import annotations

import argparse
import csv
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_DB = ROOT / "data" / "bot_persistence.db"

OUTPUT_COLS = [
    "Symbol",
    "Side (Long/Short)",
    "Entry_Time",
    "Exit_Time",
    "Entry_Price",
    "Exit_Price",
    "Realized_PnL",
]


def _parse_ts(raw: str | None) -> datetime | None:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    s = s.replace(" UTC", "+00:00").replace("Z", "+00:00")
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


def _side_label(side: str) -> str:
    s = str(side or "").strip().lower()
    if s in ("long", "buy"):
        return "Long"
    if s in ("short", "sell"):
        return "Short"
    return side or "—"


def _infer_exit_price(
    entry: float, side: str, amount: float | None, pnl: float | None
) -> str:
    """Best-effort exit from linear PnL; empty if amount unusable."""
    try:
        e = float(entry)
        p = float(pnl or 0.0)
        a = float(amount or 0.0)
    except (TypeError, ValueError):
        return ""
    if abs(a) < 1e-12:
        return ""
    s = str(side or "").lower()
    if s in ("long", "buy"):
        x = e + p / a
    elif s in ("short", "sell"):
        x = e - p / a
    else:
        return ""
    if not (x == x):  # NaN
        return ""
    return f"{x:.10g}"


def export_from_sqlite(
    db_path: Path,
    start: datetime,
    end: datetime,
    out_path: Path,
) -> int:
    start_u = start.astimezone(timezone.utc)
    end_u = end.astimezone(timezone.utc)
    lo_day = start_u.date().isoformat()
    hi_excl = (end_u.date() + timedelta(days=1)).isoformat()

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    cur = conn.execute(
        """
        SELECT symbol, side, entry_price, amount, pnl, open_time, close_time, status
        FROM trades
        WHERE lower(status) = 'closed'
          AND open_time >= ?
          AND open_time < ?
        ORDER BY open_time ASC, id ASC
        """,
        (lo_day, hi_excl),
    )
    rows = [
        r
        for r in cur.fetchall()
        if (ot := _parse_ts(r["open_time"])) is not None and start_u <= ot <= end_u
    ]
    conn.close()

    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(OUTPUT_COLS)
        for r in rows:
            sym = r["symbol"]
            side = _side_label(r["side"])
            entry_p = float(r["entry_price"] or 0)
            amt = r["amount"]
            pnl = float(r["pnl"] or 0) if r["pnl"] is not None else 0.0
            ot = r["open_time"] or ""
            ct = r["close_time"] or ""
            exit_p = _infer_exit_price(entry_p, str(r["side"] or ""), amt, pnl)
            w.writerow(
                [
                    sym,
                    side,
                    ot,
                    ct,
                    f"{entry_p:.10g}",
                    exit_p,
                    f"{pnl:.10g}",
                ]
            )
    return len(rows)


def export_from_csv(
    csv_path: Path,
    start: datetime,
    end: datetime,
    out_path: Path,
) -> int:
    start_u = start.astimezone(timezone.utc)
    end_u = end.astimezone(timezone.utc)
    kept: list[dict[str, str]] = []

    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            et = _parse_ts(
                row.get("Entry_Time")
                or row.get("entry_time")
                or row.get("Entry time")
            )
            if et is None:
                continue
            if not (start_u <= et <= end_u):
                continue
            kept.append(row)

    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(OUTPUT_COLS)
        for row in kept:
            sym = row.get("Symbol") or row.get("symbol") or ""
            side = row.get("Side (Long/Short)") or row.get("side") or ""
            if side and "(" not in side:
                side = _side_label(side)
            w.writerow(
                [
                    sym,
                    side,
                    row.get("Entry_Time") or row.get("entry_time") or "",
                    row.get("Exit_Time") or row.get("exit_time") or "",
                    row.get("Entry_Price") or row.get("entry_price") or "",
                    row.get("Exit_Price") or row.get("exit_price") or "",
                    row.get("Realized_PnL")
                    or row.get("realized_pnl")
                    or row.get("Профит")
                    or "",
                ]
            )
    return len(kept)


def main() -> None:
    p = argparse.ArgumentParser(description="Export VPS trades for a UTC entry-time window.")
    p.add_argument(
        "--start",
        default="2026-04-22T09:00:00+00:00",
        help="UTC window start (ISO-8601, inclusive)",
    )
    p.add_argument(
        "--end",
        default="2026-04-22T18:00:00+00:00",
        help="UTC window end (ISO-8601, inclusive)",
    )
    p.add_argument(
        "-o",
        "--output",
        default="vps_trades_22_04.csv",
        help="Output CSV path (default: vps_trades_22_04.csv in CWD)",
    )
    p.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB,
        help=f"SQLite DB path (default: {DEFAULT_DB})",
    )
    p.add_argument(
        "--from-csv",
        type=Path,
        default=None,
        help="If set, read trades from this CSV instead of SQLite",
    )
    args = p.parse_args()

    start = _parse_ts(args.start)
    end = _parse_ts(args.end)
    if start is None or end is None:
        raise SystemExit("Invalid --start or --end; use ISO-8601 with timezone (e.g. ...+00:00)")
    if end < start:
        raise SystemExit("--end must be >= --start")

    out_path = Path(args.output).resolve()
    if args.from_csv is not None:
        csv_path = Path(args.from_csv).resolve()
        if not csv_path.is_file():
            raise SystemExit(f"CSV not found: {csv_path}")
        n = export_from_csv(csv_path, start, end, out_path)
        src = f"CSV {csv_path.name}"
    else:
        db_path = Path(args.db).resolve()
        if not db_path.is_file():
            raise SystemExit(
                f"SQLite DB not found: {db_path}\n"
                "Use --db or --from-csv live_trades_full.csv"
            )
        n = export_from_sqlite(db_path, start, end, out_path)
        src = f"SQLite {db_path.relative_to(ROOT) if db_path.is_relative_to(ROOT) else db_path}"

    print(f"Exported {n} closed trade(s) from {src} → {out_path}")
    print(f"Filter: open_time/Entry_Time in UTC [{start.isoformat()} .. {end.isoformat()}] inclusive")


if __name__ == "__main__":
    main()
