import asyncio
import logging
import os
from datetime import datetime, timezone
from typing import Any

import ccxt.async_support as ccxt
import pandas as pd
from dotenv import load_dotenv


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

load_dotenv()

OUTPUT_FILE = "live_trades_21_04_full.csv"


def to_ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def safe_float(value: Any) -> float | None:
    try:
        if value in (None, ""):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def normalize_symbol(raw_symbol: str | None) -> str:
    if not raw_symbol:
        return ""
    return str(raw_symbol).upper().replace("/", "").replace(":", "")


def millis_to_iso(ts: Any) -> str | None:
    ts_int = None
    try:
        if ts in (None, ""):
            return None
        ts_int = int(float(ts))
    except (TypeError, ValueError):
        return None
    return datetime.fromtimestamp(ts_int / 1000, tz=timezone.utc).isoformat()


def side_to_label(side_raw: Any) -> str:
    side = str(side_raw or "").strip().lower()
    if side == "buy":
        return "Long"
    if side == "sell":
        return "Short"
    return ""


def avg_price_from_values(row: dict[str, Any], avg_key: str, value_key: str) -> float | None:
    avg = safe_float(row.get(avg_key))
    if avg is not None and avg > 0:
        return avg
    size = safe_float(row.get("closedSize")) or safe_float(row.get("qty"))
    value = safe_float(row.get(value_key))
    if size and size > 0 and value is not None:
        return value / size
    return None


def get_exec_qty(row: dict[str, Any]) -> float | None:
    qty = safe_float(row.get("execQty"))
    if qty is not None:
        return qty
    return safe_float(row.get("qty"))


async def fetch_closed_pnl_rows(
    exchange: ccxt.bybit,
    start_ms: int,
    end_ms: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    cursor: str | None = None
    endpoint = getattr(exchange, "private_get_v5_position_closed_pnl", None)
    if not callable(endpoint):
        raise RuntimeError("Bybit closed-pnl endpoint is unavailable in current ccxt version.")

    while True:
        params: dict[str, Any] = {
            "category": "linear",
            "startTime": str(start_ms),
            "endTime": str(end_ms),
            "limit": "100",
        }
        if cursor:
            params["cursor"] = cursor

        response = await endpoint(params)
        result = (response or {}).get("result", {}) if isinstance(response, dict) else {}
        page_rows = result.get("list", []) if isinstance(result, dict) else []
        if not isinstance(page_rows, list):
            page_rows = []
        rows.extend(page_rows)

        cursor = result.get("nextPageCursor") if isinstance(result, dict) else None
        if not cursor:
            break
        await asyncio.sleep(0.2)

    return rows


def build_dataframe(rows: list[dict[str, Any]], start_ms: int, end_ms: int) -> pd.DataFrame:
    records: list[dict[str, Any]] = []

    for row in rows:
        exit_ms = (
            safe_float(row.get("updatedTime"))
            or safe_float(row.get("execTime"))
            or safe_float(row.get("createdTime"))
        )
        if exit_ms is None:
            continue
        if not (start_ms <= int(exit_ms) <= end_ms):
            continue

        entry_ms = safe_float(row.get("createdTime")) or exit_ms
        entry_price = avg_price_from_values(row, "avgEntryPrice", "cumEntryValue")
        exit_price = avg_price_from_values(row, "avgExitPrice", "cumExitValue")
        exec_qty = get_exec_qty(row)
        closed_size = safe_float(row.get("closedSize"))
        realized_pnl = safe_float(row.get("closedPnl"))
        if realized_pnl is None:
            realized_pnl = safe_float(row.get("cumRealisedPnl")) or 0.0

        records.append(
            {
                "Symbol": normalize_symbol(row.get("symbol")),
                "Side (Long/Short)": side_to_label(row.get("side")),
                "Entry_Time": millis_to_iso(entry_ms),
                "Exit_Time": millis_to_iso(exit_ms),
                "Entry_Price": entry_price,
                "Exit_Price": exit_price,
                "Exec_Qty": exec_qty,
                "Realized_PnL": realized_pnl,
                "Closed_Size": closed_size,
                "_exit_ms": int(exit_ms),
            }
        )

    df = pd.DataFrame(
        records,
        columns=[
            "Symbol",
            "Side (Long/Short)",
            "Entry_Time",
            "Exit_Time",
            "Entry_Price",
            "Exit_Price",
            "Exec_Qty",
            "Realized_PnL",
            "Closed_Size",
            "_exit_ms",
        ],
    )
    if not df.empty:
        df = df.sort_values(by=["_exit_ms", "Symbol"], ascending=[True, True]).reset_index(drop=True)
        df = df.drop(columns=["_exit_ms"])
    return df


async def main() -> None:
    api_key = os.getenv("BYBIT_API_KEY")
    api_secret = os.getenv("BYBIT_API_SECRET")
    testnet = str(os.getenv("BYBIT_TESTNET", "false")).strip().lower() in {"1", "true", "yes", "on"}
    if not api_key or not api_secret:
        raise RuntimeError("Missing BYBIT_API_KEY or BYBIT_API_SECRET in environment.")

    start_dt = datetime(2026, 4, 21, 0, 0, 0, tzinfo=timezone.utc)
    end_dt = datetime(2026, 4, 21, 23, 59, 59, tzinfo=timezone.utc)
    start_ms = to_ms(start_dt)
    end_ms = to_ms(end_dt)

    exchange = ccxt.bybit(
        {
            "hostname": "bytick.com",
            "enableRateLimit": True,
            "apiKey": api_key,
            "secret": api_secret,
            "options": {
                "adjustForTimeDifference": True,
                "recvWindow": 10000,
                "defaultType": "swap",
            },
        }
    )
    exchange.set_sandbox_mode(testnet)

    try:
        await exchange.load_markets()
        rows = await fetch_closed_pnl_rows(exchange, start_ms=start_ms, end_ms=end_ms)
        df = build_dataframe(rows, start_ms=start_ms, end_ms=end_ms)
        df.to_csv(OUTPUT_FILE, index=False)
        unique_tickers = int(df["Symbol"].nunique()) if not df.empty else 0
        print(f"Всего выгружено сделок: {len(df)}. Уникальных тикеров: {unique_tickers}")
    finally:
        await exchange.close()


if __name__ == "__main__":
    asyncio.run(main())
