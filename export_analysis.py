import csv
import sqlite3
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
DB_CANDIDATES = [
    PROJECT_ROOT / "data" / "bot_persistence.db",
    PROJECT_ROOT / "trading_bot.db",
]
OUTPUT_CSV = PROJECT_ROOT / "trade_analysis.csv"


def pick_db() -> Path:
    for candidate in DB_CANDIDATES:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("No database file found")


def main() -> None:
    db_path = pick_db()
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    cur.execute("PRAGMA table_info(trades)")
    cols = [row[1] for row in cur.fetchall()]
    if not cols:
        raise RuntimeError("Table 'trades' not found or has no columns")

    order_col = "time"
    if order_col not in cols:
        for candidate in ("close_time", "timestamp", "closed_at", "open_time", "id"):
            if candidate in cols:
                order_col = candidate
                break

    query = f"SELECT * FROM trades ORDER BY {order_col} DESC LIMIT 100"
    cur.execute(query)
    rows = cur.fetchall()

    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(cols)
        for row in rows:
            writer.writerow([row[col] for col in cols])

    conn.close()
    print(f"Exported {len(rows)} rows from {db_path} to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
