from __future__ import annotations

import asyncio
import csv
import logging
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
import time
from typing import Any

import pandas as pd
import pandas_ta  # noqa: F401  # registers `.ta` on DataFrames for strategies

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi import Request
from pydantic import BaseModel

import main as bot_main
from core.orchestrator import StrategyOrchestrator
from core.settings_manager import get_settings, update_settings
from strategies.breakout import BreakoutStrategy
from strategies.mean_reversion import MeanReversionStrategy
from strategies.mean_reversion_linreg import MeanReversionLinRegStrategy
from strategies.super_signal import SuperSignalStrategy
from strategies.trend_follower import TrendFollowerStrategy
from strategies.volatility_breakout import VolatilityBreakoutStrategy
from strategies.vwap_trend import VWAPTrendStrategy

BASE_DIR = Path(__file__).resolve().parent
TRADES_CSV_ROOT = BASE_DIR / "trades.csv"
TRADES_CSV_DATA = BASE_DIR / "data" / "live_trades_full.csv"
LIVE_TRADES_CSV_ROOT = BASE_DIR / "live_trades_full.csv"
SQLITE_DB_PATH = BASE_DIR / "data" / "bot_persistence.db"
WEB_DIR = BASE_DIR / "web"
TEMPLATES_DIR = WEB_DIR / "templates"
STATIC_DIR = WEB_DIR / "static"
TICKERS_CACHE: dict[str, Any] = {"data": {}, "last_updated": 0.0}
TICKERS_LOCK = asyncio.Lock()

logger = logging.getLogger(__name__)

SCAN_TIMEFRAMES = ["1d", "4h", "1h", "15m", "5m", "1m"]
SIGNAL_SNAPSHOT_TTL_SEC = 25.0
_SIGNAL_SNAPSHOT_LOCK = asyncio.Lock()
_SIGNAL_SNAPSHOT: dict[str, Any] = {
    "at": 0.0,
    "by_symbol": {},
    "sentiment": {
        "long_pct": 0.0,
        "short_pct": 0.0,
        "neutral_pct": 100.0,
        "symbols_scanned": 0,
    },
}

_ORCHESTRATOR: StrategyOrchestrator | None = None


def _drop_incomplete_last_candle(
    frames: dict[str, pd.DataFrame] | None,
) -> dict[str, pd.DataFrame] | None:
    if frames is None:
        return None
    out: dict[str, pd.DataFrame] = {}
    for tf, df in frames.items():
        if df is None or df.empty:
            continue
        if len(df) <= 1:
            continue
        out[tf] = df.iloc[:-1].copy()
    return out or None


def _normalize_signal_value(raw_signal: object) -> int:
    if isinstance(raw_signal, str):
        s = raw_signal.strip().lower()
        if s in {"1", "long", "buy"}:
            return 1
        if s in {"-1", "short", "sell"}:
            return -1
        if s in {"0", "flat", "none", ""}:
            return 0
        return 0
    try:
        val = int(raw_signal)
        return val if val in (-1, 0, 1) else 0
    except Exception:
        return 0


def _mini_orchestrator() -> StrategyOrchestrator:
    global _ORCHESTRATOR
    if _ORCHESTRATOR is not None:
        return _ORCHESTRATOR
    mean_rev = MeanReversionStrategy(weight=1.2)
    mean_rev_lr = MeanReversionLinRegStrategy(weight=1.1)
    trend_fol = TrendFollowerStrategy(weight=1.0)
    breakout = BreakoutStrategy(weight=1.5)
    vol_break = VolatilityBreakoutStrategy(weight=1.3)
    super_sig = SuperSignalStrategy(weight=1.8)
    vwap_trend = VWAPTrendStrategy(weight=1.0, confirmation_confidence=0.2)
    _ORCHESTRATOR = StrategyOrchestrator(
        strategies=[
            mean_rev,
            mean_rev_lr,
            trend_fol,
            breakout,
            vol_break,
            super_sig,
            vwap_trend,
        ],
        entry_threshold=0.8,
    )
    return _ORCHESTRATOR


def _sentiment_from_signals(by_symbol: dict[str, int]) -> dict[str, Any]:
    vals = list(by_symbol.values())
    n = len(vals)
    if n == 0:
        return {
            "long_pct": 0.0,
            "short_pct": 0.0,
            "neutral_pct": 100.0,
            "symbols_scanned": 0,
        }
    long_n = sum(1 for v in vals if v == 1)
    short_n = sum(1 for v in vals if v == -1)
    neu_n = sum(1 for v in vals if v == 0)
    return {
        "long_pct": round(100.0 * long_n / n, 1),
        "short_pct": round(100.0 * short_n / n, 1),
        "neutral_pct": round(100.0 * neu_n / n, 1),
        "symbols_scanned": n,
    }


async def _scan_symbol_signal(exchange: Any, symbol: str) -> tuple[str, int]:
    try:
        raw = await exchange.get_kline_data(symbol, SCAN_TIMEFRAMES, limit=200)
        frames = _drop_incomplete_last_candle(raw)
        if not frames:
            return symbol, 0
        orch = _mini_orchestrator()
        res = await orch.get_combined_signal(frames)
        return symbol, _normalize_signal_value(res.get("final_signal"))
    except Exception:
        logger.exception("Signal scan failed for %s", symbol)
        return symbol, 0


async def _refresh_signal_snapshot() -> tuple[dict[str, int], dict[str, Any]]:
    """Scan ensemble signal for all Mini App whitelist symbols (cached)."""
    async with _SIGNAL_SNAPSHOT_LOCK:
        now = time.time()
        if (
            now - float(_SIGNAL_SNAPSHOT.get("at", 0.0)) < SIGNAL_SNAPSHOT_TTL_SEC
            and _SIGNAL_SNAPSHOT.get("by_symbol")
        ):
            return _SIGNAL_SNAPSHOT["by_symbol"], _SIGNAL_SNAPSHOT["sentiment"]

        symbols = list(getattr(bot_main, "MINI_APP_WHITELIST", []))
        ex = getattr(bot_main, "EXCHANGE_INSTANCE", None)
        if ex is None or not symbols:
            empty = {s: 0 for s in symbols} if symbols else {}
            sentiment = _sentiment_from_signals(empty)
            _SIGNAL_SNAPSHOT["at"] = now
            _SIGNAL_SNAPSHOT["by_symbol"] = empty
            _SIGNAL_SNAPSHOT["sentiment"] = sentiment
            return empty, sentiment

        sem = asyncio.Semaphore(3)

        async def _bounded(sym: str) -> tuple[str, int]:
            async with sem:
                return await _scan_symbol_signal(ex, sym)

        pairs = await asyncio.gather(*(_bounded(s) for s in symbols))
        by_symbol = dict(pairs)
        sentiment = _sentiment_from_signals(by_symbol)
        _SIGNAL_SNAPSHOT["at"] = now
        _SIGNAL_SNAPSHOT["by_symbol"] = by_symbol
        _SIGNAL_SNAPSHOT["sentiment"] = sentiment
        return by_symbol, sentiment


def _parse_float(value: Any) -> float:
    try:
        return float(str(value).strip())
    except Exception:
        return 0.0


def _display_market_symbol(sym: str) -> str:
    """BTC/USDT:USDT -> BTC/USDT for Mini App labels."""
    s = str(sym).strip()
    if s.endswith(":USDT"):
        return s[: -len(":USDT")]
    return s


def _signal_label_from_int(sig: int) -> str:
    if sig == 1:
        return "LONG"
    if sig == -1:
        return "SHORT"
    return "WAIT"


def _trend_from_change_24h(pct: float) -> str:
    if pct > 0.02:
        return "up"
    if pct < -0.02:
        return "down"
    return "flat"


def _parse_exit_dt(value: str) -> datetime | None:
    raw = str(value or "").strip()
    if not raw:
        return None
    normalized = raw.replace(" UTC", "+00:00").replace("Z", "+00:00")
    for parser in (
        lambda s: datetime.fromisoformat(s),
        lambda s: datetime.strptime(s, "%Y-%m-%d %H:%M:%S %z"),
        lambda s: datetime.strptime(s, "%Y-%m-%d %H:%M:%S"),
    ):
        try:
            return parser(normalized)
        except Exception:
            continue
    return None


class ToggleCoinPayload(BaseModel):
    symbol: str
    status: bool


class SetRiskPayload(BaseModel):
    risk_pct: float


class SetLeveragePayload(BaseModel):
    leverage: int


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if isinstance(k, str):
                out[k] = _json_safe(v)
        return out
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    # Exclude complex runtime objects (classes, DataFrames, clients, etc.)
    return str(value)


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(bot_main.main(), name="trading-bot-main-loop")
    app.state.bot_task = task
    try:
        yield
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


app = FastAPI(title="Crypto Bot Mini App API", lifespan=lifespan)
base_path = os.path.dirname(os.path.abspath(__file__))
templates = Jinja2Templates(directory=os.path.join(base_path, "web", "templates"))
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def index(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"request": request},
    )


@app.get("/api/status")
async def api_status():
    st = bot_main.RUNTIME_STATE or {}
    settings = await get_settings()
    is_paused = bool(getattr(bot_main, "TRADING_PAUSED", False))
    if bot_main.RUNTIME_STATE is not None:
        bot_main.RUNTIME_STATE["trading_paused"] = is_paused

    await api_tickers()
    ticker_data: dict[str, Any] = dict(TICKERS_CACHE.get("data", {}))
    signals_by_symbol, sentiment = await _refresh_signal_snapshot()
    enabled_syms = set(bot_main.WATCHLIST)
    symbols = list(getattr(bot_main, "MINI_APP_WHITELIST", []))
    state_prices = st.get("last_prices", {}) if isinstance(st.get("last_prices"), dict) else {}
    state_signals = (
        st.get("signals_by_symbol", {}) if isinstance(st.get("signals_by_symbol"), dict) else {}
    )
    watchlist_out: list[dict[str, Any]] = []
    for sym in symbols:
        tick = ticker_data.get(sym) if isinstance(ticker_data.get(sym), dict) else {}
        state_price = state_prices.get(sym) or state_prices.get(_display_market_symbol(sym))
        raw_price = (
            tick.get("price")
            if isinstance(tick, dict) and tick.get("price") not in (None, "")
            else state_price
        )
        price_f: float | None = None
        if raw_price not in (None, ""):
            try:
                price_f = float(raw_price)
            except (TypeError, ValueError):
                price_f = None
        sig_raw = state_signals.get(sym, signals_by_symbol.get(sym, 0))
        sig_i = _normalize_signal_value(sig_raw)
        chg_24h = float(tick.get("change_24h_pct") or 0.0) if isinstance(tick, dict) else 0.0
        watchlist_out.append(
            {
                "symbol": _display_market_symbol(sym),
                "symbol_id": sym,
                "enabled": sym in enabled_syms,
                "price": price_f,
                "signal": _signal_label_from_int(sig_i),
                "trend": _trend_from_change_24h(chg_24h),
            }
        )

    return {
        "balance": balance,
        "daily_pnl": float(st.get("daily_pnl", 0.0) or 0.0),
        "macro_filter_enabled": bool(st.get("macro_filter_enabled", True)),
        "watchlist": watchlist_out,
        "sentiment": sentiment,
        "open_positions_count": int(st.get("open_positions_count", 0) or 0),
        "open_positions": _json_safe(st.get("open_positions", [])),
        "trading_paused": bool(st.get("trading_paused", is_paused)),
        "is_paused": is_paused,
        "current_risk_pct": float(settings.get("risk_pct", 5.0)),
        "current_leverage": int(settings.get("leverage", 10)),
    }


@app.get("/api/sentiment")
async def api_sentiment():
    _, sentiment = await _refresh_signal_snapshot()
    return sentiment


@app.get("/api/markets")
async def api_markets():
    """Watchlist symbols with last price, ensemble signal, 24h trend (tickers cache)."""
    await api_tickers()
    ticker_data: dict[str, Any] = dict(TICKERS_CACHE.get("data", {}))
    signals_by_symbol, _ = await _refresh_signal_snapshot()
    symbols = list(getattr(bot_main, "MINI_APP_WHITELIST", []))
    enabled = set(bot_main.WATCHLIST)
    out: list[dict[str, Any]] = []
    for sym in symbols:
        tick = ticker_data.get(sym) if isinstance(ticker_data.get(sym), dict) else {}
        last = tick.get("price")
        chg = float(tick.get("change_24h_pct") or 0.0)
        sig_i = int(signals_by_symbol.get(sym, 0))
        price_f: float | None = None
        if last not in (None, ""):
            try:
                price_f = float(last)
            except (TypeError, ValueError):
                price_f = None
        out.append(
            {
                "symbol": _display_market_symbol(sym),
                "symbol_id": sym,
                "price": price_f,
                "signal": _signal_label_from_int(sig_i),
                "trend": _trend_from_change_24h(chg),
                "enabled": sym in enabled,
            }
        )
    return out


def _net_pnl_from_csv_row(row: dict[str, Any]) -> float:
    for key in (
        "PnL_net_USDT",
        "pnl_net",
        "net_pnl",
        "Realized_PnL",
        "realized_pnl",
        "PnL",
        "pnl",
        "Профит",
        "profit",
    ):
        if key in row and row[key] not in (None, ""):
            return _parse_float(row[key])
    return 0.0


def _exit_label_time_from_row(row: dict[str, Any]) -> tuple[str, datetime | None]:
    exit_raw = (
        row.get("Exit_Time")
        or row.get("exit_time")
        or row.get("close_time")
        or row.get("Дата")
        or row.get("date")
        or row.get("Time")
        or row.get("time")
    )
    exit_dt = _parse_exit_dt(str(exit_raw or ""))
    label = (
        exit_dt.strftime("%H:%M")
        if exit_dt is not None
        else str(exit_raw or "").strip() or "—"
    )
    return label, exit_dt


def _trade_rows_from_csv_files() -> list[dict[str, Any]]:
    paths = [
        TRADES_CSV_DATA,
        LIVE_TRADES_CSV_ROOT,
        TRADES_CSV_ROOT,
    ]
    for path in paths:
        if not path.is_file():
            continue
        rows: list[dict[str, Any]] = []
        try:
            with path.open("r", encoding="utf-8", errors="ignore", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    net = _net_pnl_from_csv_row(row)
                    label, exit_dt = _exit_label_time_from_row(row)
                    rows.append(
                        {
                            "net_pnl": net,
                            "exit_label": label,
                            "exit_time": exit_dt,
                            "source": path.name,
                        }
                    )
        except Exception:
            logger.exception("Failed reading trade CSV: %s", path)
            continue
        if rows:
            return rows
    return []


def _trade_rows_from_sqlite() -> list[dict[str, Any]]:
    if not SQLITE_DB_PATH.is_file():
        return []
    try:
        import sqlite3

        conn = sqlite3.connect(str(SQLITE_DB_PATH))
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            """
            SELECT pnl, close_time FROM trades
            WHERE status = 'closed' AND pnl IS NOT NULL AND close_time IS NOT NULL
            ORDER BY close_time ASC
            """
        )
        out: list[dict[str, Any]] = []
        for r in cur.fetchall():
            net = _parse_float(r["pnl"])
            exit_dt = _parse_exit_dt(str(r["close_time"] or ""))
            label = (
                exit_dt.strftime("%H:%M")
                if exit_dt is not None
                else str(r["close_time"] or "")[:16]
            )
            out.append(
                {
                    "net_pnl": net,
                    "exit_label": label,
                    "exit_time": exit_dt,
                    "source": "bot_persistence.db",
                }
            )
        conn.close()
        return out
    except Exception:
        logger.exception("SQLite stats read failed.")
        return []


def _build_stats_payload(rows: list[dict[str, Any]], source_note: str) -> dict[str, Any]:
    if not rows:
        return {
            "winrate": 0.0,
            "total_trades": 0,
            "net_pnl": 0.0,
            "chart_labels": [],
            "chart_data": [],
            "pnl_curve": [],
            "source_file": None,
            "note": source_note,
        }
    rows = sorted(rows, key=lambda r: r["exit_time"] or datetime.min)
    total_trades = len(rows)
    profitable = sum(1 for r in rows if float(r["net_pnl"]) > 0.0)
    net_pnl = float(sum(float(r["net_pnl"]) for r in rows))
    winrate = (profitable / total_trades * 100.0) if total_trades > 0 else 0.0

    cumulative = 0.0
    chart_labels: list[str] = ["00:00"]
    chart_data: list[float] = [0.0]
    pnl_curve: list[dict[str, Any]] = [{"x": "00:00", "y": 0.0}]
    for r in rows:
        cumulative += float(r["net_pnl"])
        label = str(r["exit_label"])
        chart_labels.append(label)
        chart_data.append(round(cumulative, 6))
        pnl_curve.append({"x": label, "y": round(cumulative, 6)})

    return {
        "winrate": round(winrate, 2),
        "total_trades": total_trades,
        "net_pnl": round(net_pnl, 6),
        "chart_labels": chart_labels,
        "chart_data": chart_data,
        "pnl_curve": pnl_curve,
        "source_file": str(rows[0].get("source", "mixed")),
        "note": source_note,
    }


@app.post("/api/toggle_coin")
async def api_toggle_coin(payload: ToggleCoinPayload):
    symbol = payload.symbol.strip()
    if symbol not in bot_main.MINI_APP_WHITELIST:
        raise HTTPException(status_code=400, detail="Unknown symbol")
    if payload.status:
        if symbol not in bot_main.WATCHLIST:
            bot_main.WATCHLIST.append(symbol)
    else:
        bot_main.WATCHLIST[:] = [s for s in bot_main.WATCHLIST if s != symbol]
    if bot_main.RUNTIME_STATE is not None:
        bot_main.RUNTIME_STATE["watchlist_symbols"] = list(bot_main.WATCHLIST)
    await DB_MANAGER_PRIMARY.set_setting(
        "active_coins_json", json.dumps(list(bot_main.WATCHLIST))
    )
    return {"ok": True, "watchlist": list(bot_main.WATCHLIST)}


@app.post("/api/set_risk")
async def api_set_risk(payload: SetRiskPayload):
    risk_pct = float(payload.risk_pct)
    if risk_pct < 1 or risk_pct > 100:
        raise HTTPException(status_code=400, detail="risk_pct must be in [1..100]")
    settings = await update_settings("risk_pct", risk_pct)
    if bot_main.RUNTIME_STATE is not None:
        bot_main.RUNTIME_STATE["risk_pct"] = float(settings["risk_pct"])
    return {"ok": True, "current_risk_pct": float(settings["risk_pct"])}


@app.post("/api/set_leverage")
async def api_set_leverage(payload: SetLeveragePayload):
    leverage = int(payload.leverage)
    if leverage < 1 or leverage > 100:
        raise HTTPException(status_code=400, detail="leverage must be in [1..100]")
    settings = await update_settings("leverage", leverage)
    if bot_main.RUNTIME_STATE is not None:
        bot_main.RUNTIME_STATE["leverage"] = int(settings["leverage"])
    return {"ok": True, "current_leverage": int(settings["leverage"])}


@app.post("/api/close_all")
async def api_close_all():
    if bot_main.RUNTIME_STATE is None:
        raise HTTPException(status_code=503, detail="Bot state is not ready")
    bot_main.RUNTIME_STATE["close_all_execute"] = True
    return JSONResponse({"ok": True, "message": "close_all queued"})


@app.get("/api/tickers")
async def api_tickers():
    now = time.time()
    ttl_seconds = 15.0
    if now - float(TICKERS_CACHE.get("last_updated", 0.0)) < ttl_seconds:
        return {
            "data": TICKERS_CACHE.get("data", {}),
            "last_updated": float(TICKERS_CACHE.get("last_updated", 0.0)),
            "cached": True,
        }

    async with TICKERS_LOCK:
        now = time.time()
        if now - float(TICKERS_CACHE.get("last_updated", 0.0)) < ttl_seconds:
            return {
                "data": TICKERS_CACHE.get("data", {}),
                "last_updated": float(TICKERS_CACHE.get("last_updated", 0.0)),
                "cached": True,
            }

        ex = bot_main.EXCHANGE_INSTANCE
        symbols = list(getattr(bot_main, "MINI_APP_WHITELIST", []))
        if ex is None or not symbols:
            return {
                "data": TICKERS_CACHE.get("data", {}),
                "last_updated": float(TICKERS_CACHE.get("last_updated", 0.0)),
                "cached": True,
            }

        try:
            await ex.sync_time()
            tickers_raw = await ex.exchange.fetch_tickers(
                symbols=symbols,
                params={"category": "linear"},
            )
            out: dict[str, dict[str, float]] = {}
            for sym in symbols:
                row = tickers_raw.get(sym) if isinstance(tickers_raw, dict) else None
                if not isinstance(row, dict):
                    continue
                last = row.get("last")
                pct = row.get("percentage")
                if last in (None, ""):
                    continue
                out[sym] = {
                    "price": float(last),
                    "change_24h_pct": float(pct or 0.0),
                }
            if out:
                TICKERS_CACHE["data"] = out
                TICKERS_CACHE["last_updated"] = now
        except Exception:
            # Never fail Mini App when exchange is temporarily unavailable.
            pass

        return {
            "data": TICKERS_CACHE.get("data", {}),
            "last_updated": float(TICKERS_CACHE.get("last_updated", 0.0)),
            "cached": True,
        }


@app.post("/api/toggle_pause")
async def api_toggle_pause():
    bot_main.TRADING_PAUSED = not bool(getattr(bot_main, "TRADING_PAUSED", False))
    if bot_main.RUNTIME_STATE is not None:
        bot_main.RUNTIME_STATE["trading_paused"] = bool(bot_main.TRADING_PAUSED)
    return {"ok": True, "is_paused": bool(bot_main.TRADING_PAUSED)}


@app.get("/api/logs")
async def api_logs():
    fallback = ["Система запущена", "Ожидание данных..."]
    candidates = [
        BASE_DIR / "bot.log",
        BASE_DIR / "data" / "app.log",
    ]
    log_path = next((p for p in candidates if p.exists()), None)
    if log_path is None:
        return {"lines": fallback}
    try:
        lines = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        tail = lines[-30:] if lines else fallback
        return {"lines": tail}
    except Exception:
        return {"lines": fallback}


@app.get("/api/stats")
async def get_stats():
    rows = _trade_rows_from_csv_files()
    if not rows:
        rows = _trade_rows_from_sqlite()
    if not rows:
        return _build_stats_payload(
            [],
            "no closed trades (tried CSV: data/live_trades_full.csv, live_trades_full.csv, trades.csv; DB)",
        )
    return _build_stats_payload(rows, "ok")

