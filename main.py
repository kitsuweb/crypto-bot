import asyncio
import json
import logging
import math
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
import pandas_ta  # noqa: F401  # EMA in senior-TF confirmation logs

from core.db_manager import DbManager
from core.exchange_manager import ExchangeManager
from core.inference import SignalGenerator
from core.orchestrator import StrategyOrchestrator
from core.risk_manager import RiskManager
from core.settings_manager import get_settings
from core.tg_notifier import TelegramNotifier
from core.fees import net_pnl_after_taker_fees
from core.trade_logger import append_trade_close
from core.visualizer import generate_pnl_chart
from strategies.breakout import BreakoutStrategy
from strategies.mean_reversion_linreg import MeanReversionLinRegStrategy
from strategies.mean_reversion import MeanReversionStrategy
from strategies.super_signal import SuperSignalStrategy
from strategies.trend_follower import TrendFollowerStrategy
from strategies.volatility_breakout import VolatilityBreakoutStrategy
from strategies.vwap_trend import VWAPTrendStrategy


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_WATCHLIST = [
    "BTC/USDT:USDT",
    "ETH/USDT:USDT",
    "AAVE/USDT:USDT",
    "ICP/USDT:USDT",
    "JASMY/USDT:USDT",
    "PYTH/USDT:USDT",
    "LINK/USDT:USDT",
    "XRP/USDT:USDT",
    "DOGE/USDT:USDT",
    "STRK/USDT:USDT",
    "RENDER/USDT:USDT",
    "SOL/USDT:USDT",
    "OP/USDT:USDT",
    "GALA/USDT:USDT",
    "ENA/USDT:USDT",
    "JUP/USDT:USDT",
    "TAO/USDT:USDT",
    "APT/USDT:USDT",
    "ONDO/USDT:USDT",
]
# Символы, доступные в Telegram Mini App (OOS whitelist, без JASMY/LINK и т.д.)
MINI_APP_WHITELIST = [
    "BTC/USDT:USDT",
    "ETH/USDT:USDT",
    "SOL/USDT:USDT",
    "OP/USDT:USDT",
    "AAVE/USDT:USDT",
    "PYTH/USDT:USDT",
    "RENDER/USDT:USDT",
    "DOGE/USDT:USDT",
]
WATCHLIST = list(DEFAULT_WATCHLIST)
RUNTIME_STATE: dict[str, object] | None = None
EXCHANGE_INSTANCE: ExchangeManager | None = None
TRADING_PAUSED = False
RISK_PCT = 5.0
CURRENT_LEVERAGE = 10
IS_HEDGE_MODE = False


def _configure_app_file_logging() -> Path:
    """Пишет логи в data/app.log для команды /logs в Telegram."""
    log_dir = _PROJECT_ROOT / "data"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "app.log"
    root_log = logging.getLogger()
    for h in root_log.handlers:
        if isinstance(h, logging.FileHandler):
            try:
                if Path(h.baseFilename).resolve() == log_path.resolve():
                    return log_path
            except Exception:
                continue
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    )
    fh.setLevel(logging.INFO)
    root_log.addHandler(fh)
    return log_path


async def _notify_breakeven_sl_if_needed(
    *,
    notifier: TelegramNotifier,
    pdb: DbManager,
    t_row: dict,
    symbol: str,
    old_sl: float,
    new_sl: float,
) -> None:
    """Первый перенос SL за/на уровень входа (в сторону прибыли) → Telegram + флаг в БД."""
    if t_row.get("breakeven_notified"):
        return
    side = str(t_row.get("side") or "").lower()
    entry = float(t_row.get("entry_price") or 0.0)
    if entry <= 0 or new_sl <= 0:
        return
    eps = 1e-10
    crossed = False
    if side == "long":
        crossed = old_sl < entry - eps and new_sl >= entry - eps
    elif side == "short":
        crossed = old_sl > entry + eps and new_sl <= entry + eps
    if not crossed:
        return
    tid = int(t_row["id"])
    await pdb.set_breakeven_notified(tid, True)
    t_row["breakeven_notified"] = True
    if bool((notifier.shared_state or {}).get("telegram_notifications", True)):
        await notifier.send_message(
            f"🛡️ Безубыток: Стоп по {symbol} {side.upper()} перенесен в + "
            f"(Цена входа: {entry:.8g}, Новый SL: {new_sl:.8g})"
        )

MAX_OPEN_POSITIONS = 8
MAX_DIRECTIONAL_POSITIONS = 5
FAT_FINGER_MAX_DEVIATION = 0.05
EMERGENCY_LOSS_PCT = -5.0
PROFIT_TARGET_PCT = 2.0
ATR_MULTIPLIER = 1.5
MIN_STOP_DISTANCE_PCT = 0.5
RISK_REWARD_RATIO = 2.0
MIN_RISK_PCT = 0.03
MID_RISK_PCT = 0.05
MAX_RISK_PCT = 0.08
SCAN_TIMEFRAMES = ["1d", "4h", "1h", "15m", "5m", "1m"]
DAILY_LOSS_FRACTION_OF_BANK = 0.30
# Bybit linear USDT perps — taker fee per side (round-trip = entry + exit notional × rate).
TAKER_FEE_RATE = 0.00055


def log_senior_timeframe_confirmation(
    dfs: dict[str, pd.DataFrame], final_signal: int
) -> None:
    if final_signal == 0:
        return
    want_long = final_signal == 1
    bias = "LONG" if want_long else "SHORT"
    parts: list[str] = []
    for tf in ("1d", "4h", "1h"):
        sub = dfs.get(tf)
        if sub is None or len(sub) < 25:
            parts.append(f"{tf}: insufficient data")
            continue
        ema9 = sub.ta.ema(length=9)
        ema21 = sub.ta.ema(length=21)
        if ema9 is None or ema21 is None:
            parts.append(f"{tf}: n/a")
            continue
        e9 = float(ema9.iloc[-1])
        e21 = float(ema21.iloc[-1])
        aligned = (e9 > e21) if want_long else (e9 < e21)
        rel = "EMA9>EMA21" if want_long else "EMA9<EMA21"
        parts.append(f"{tf}: {rel} OK={aligned} (9={e9:.6g} 21={e21:.6g})")
    logger.info("Senior TF confirmation [%s]: %s", bias, " | ".join(parts))


def _strategy_names_for_signal(
    orchestrator_result: dict, final_signal: int
) -> str:
    details = orchestrator_result.get("details") or {}
    names = sorted(
        n
        for n, s in details.items()
        if int(s.get("signal", 0)) == final_signal
    )
    return "+".join(names) if names else "ensemble"


async def sleep_until_next_utc_midnight() -> None:
    now = datetime.now(timezone.utc)
    next_midnight = datetime(
        now.year, now.month, now.day, tzinfo=timezone.utc
    ) + timedelta(days=1)
    delay = (next_midnight - now).total_seconds()
    await asyncio.sleep(max(1.0, delay))


def _seconds_until_next_15m_utc_bar_close_plus_buffer() -> float:
    """Seconds (UTC) until calendar :00/:15/:30/:45, plus 3–5s for candle finalization."""
    now = datetime.now(timezone.utc)
    midnight = datetime(now.year, now.month, now.day, tzinfo=timezone.utc)
    elapsed = (now - midnight).total_seconds()
    period_sec = 15 * 60
    next_boundary = math.ceil(elapsed / period_sec) * period_sec
    buffer_sec = random.uniform(3.0, 5.0)
    return max(0.5, next_boundary - elapsed + buffer_sec)


async def sleep_until_next_15m_utc_bar_close() -> None:
    delay = _seconds_until_next_15m_utc_bar_close_plus_buffer()
    logger.info(
        "Bar-close sync (15m UTC): next iteration in %.1fs (boundary + buffer).",
        delay,
    )
    await asyncio.sleep(delay)


def _effective_max_open_positions(shared_state: dict[str, object]) -> int:
    raw = int(shared_state.get("max_open_trades", MAX_OPEN_POSITIONS))
    return raw if raw in (3, 5, 8) else MAX_OPEN_POSITIONS


def _dynamic_risk_fraction(total_score: float, threshold: float) -> float:
    t = max(float(threshold), 1e-9)
    s = abs(float(total_score))
    if s <= t:
        return MIN_RISK_PCT
    if s > 2.0:
        return MAX_RISK_PCT
    if s > 1.2:
        return MID_RISK_PCT
    return MIN_RISK_PCT


def _btc_regime_signal(data_btc_4h: pd.DataFrame | None) -> int:
    if data_btc_4h is None or data_btc_4h.empty or len(data_btc_4h) < 210:
        return 0
    ema200 = data_btc_4h["close"].astype(float).ewm(span=200, adjust=False).mean()
    close = float(data_btc_4h["close"].iloc[-1])
    ema = float(ema200.iloc[-1])
    if close > ema:
        return 1
    if close < ema:
        return -1
    return 0


def _dry_run_counts(open_trades: list[dict]) -> tuple[int, int]:
    n_long = sum(1 for t in open_trades if str(t.get("side")) == "long")
    n_short = sum(1 for t in open_trades if str(t.get("side")) == "short")
    return n_long, n_short


def _roi_pct(entry: float, mark: float, side: str) -> float:
    if entry <= 0:
        return 0.0
    if side == "long":
        return ((mark - entry) / entry) * 100.0
    if side == "short":
        return ((entry - mark) / entry) * 100.0
    return 0.0


def _r_multiple(
    entry: float, mark: float, initial_sl: float | None, side: str
) -> float | None:
    if initial_sl is None or entry <= 0:
        return None
    isl = float(initial_sl)
    if side == "long":
        risk = entry - isl
        fav = mark - entry
    elif side == "short":
        risk = isl - entry
        fav = entry - mark
    else:
        return None
    if risk <= 0:
        return None
    return max(0.0, fav / risk)


def _ticker_tag(symbol: str) -> str:
    base = str(symbol).replace("/", "").replace(":", "")
    return f"#{base.upper()}"


def _normalize_signal(raw_signal: object) -> int:
    """Normalize strategy output to {-1, 0, 1}."""
    if isinstance(raw_signal, str):
        s = raw_signal.strip().lower()
        if s in {"1", "long", "buy"}:
            return 1
        if s in {"-1", "short", "sell"}:
            return -1
        if s in {"0", "flat", "none", ""}:
            return 0
        raise ValueError(f"Unsupported textual signal: {raw_signal!r}")
    val = int(raw_signal)
    if val not in (-1, 0, 1):
        raise ValueError(f"Unsupported numeric signal: {val}")
    return val


def _drop_incomplete_last_candle(
    frames: dict[str, pd.DataFrame] | None,
) -> dict[str, pd.DataFrame] | None:
    """Use only closed candles: drop the latest (in-progress) bar per timeframe."""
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


async def main() -> None:
    global RUNTIME_STATE, EXCHANGE_INSTANCE, TRADING_PAUSED, IS_HEDGE_MODE
    app_log_path = _configure_app_file_logging()
    exchange = ExchangeManager()
    EXCHANGE_INSTANCE = exchange
    IS_HEDGE_MODE = await exchange.detect_position_mode()
    logger.info(
        "[SYSTEM] Bybit Position Mode: %s",
        "Hedge" if IS_HEDGE_MODE else "One-Way",
    )
    pdb = DbManager()
    await pdb.setup()
    saved_leverage_raw = await pdb.get_setting("leverage", "20")
    try:
        saved_leverage = int(float(saved_leverage_raw or 20))
    except (TypeError, ValueError):
        saved_leverage = 20
    saved_leverage = max(1, min(saved_leverage, 125))
    saved_min_order_raw = await pdb.get_setting("min_order_percent", "")
    try:
        saved_min_order_percent = (
            float(saved_min_order_raw)
            if saved_min_order_raw not in (None, "")
            else None
        )
    except (TypeError, ValueError):
        saved_min_order_percent = None
    saved_tg_notifications_raw = await pdb.get_setting("telegram_notifications", "1")
    saved_tg_notifications = str(saved_tg_notifications_raw).strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    active_coins_raw = await pdb.get_setting("active_coins_json", "")
    try:
        configured_active_coins = (
            json.loads(active_coins_raw)
            if active_coins_raw
            else list(DEFAULT_WATCHLIST)
        )
    except Exception:
        configured_active_coins = list(DEFAULT_WATCHLIST)
    if isinstance(configured_active_coins, list):
        WATCHLIST[:] = [
            s for s in configured_active_coins if isinstance(s, str) and s in DEFAULT_WATCHLIST
        ]
        if not WATCHLIST:
            WATCHLIST[:] = list(DEFAULT_WATCHLIST)

    shared_state: dict[str, object] = {
        "balance": 0.0,
        "daily_pnl": 0.0,
        "open_positions_count": 0,
        "open_positions": [],
        "halt_new_entries": False,
        "daily_stats_block": "",
        "max_open_trades": MAX_OPEN_POSITIONS,
        "macro_filter_enabled": False,
        "btc_price": None,
        "btc_ema200": None,
        "btc_regime_label": "N/A",
        "trading_paused": False,
        "watchlist_symbols": [],
        "leverage": 10,
        "risk_pct": 5.0,
    }
    initial_settings = await get_settings()
    shared_state["leverage"] = int(initial_settings.get("leverage", 10))
    shared_state["risk_pct"] = float(initial_settings.get("risk_pct", 5.0))
    notifier = TelegramNotifier(
        shared_state=shared_state,
        db_manager=pdb,
        exchange_manager=exchange,
        log_file_path=app_log_path,
    )
    RUNTIME_STATE = shared_state
    if exchange.dry_run:
        await pdb.clear_all_trades_dry_run()
        logger.warning(
            "DRY RUN: persistence DB очищена, старт с чистого листа."
        )
    risk_manager = RiskManager(risk_per_trade_percent=1.0)
    mean_rev = MeanReversionStrategy(weight=1.2)
    mean_rev_lr = MeanReversionLinRegStrategy(weight=1.1)
    trend_fol = TrendFollowerStrategy(weight=1.0)
    breakout = BreakoutStrategy(weight=1.5)
    vol_break = VolatilityBreakoutStrategy(weight=1.3)
    super_sig = SuperSignalStrategy(weight=1.8)
    vwap_trend = VWAPTrendStrategy(weight=1.0, confirmation_confidence=0.2)
    orchestrator = StrategyOrchestrator(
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
    brain = SignalGenerator()
    logger.info("SignalGenerator initialized: %s", brain.__class__.__name__)
    markets = await exchange.load_markets()
    market_symbols_set = set(markets.keys())
    active_watchlist = [sym for sym in WATCHLIST if sym in market_symbols_set]
    dropped = [sym for sym in WATCHLIST if sym not in markets]
    if dropped:
        logger.warning("Watchlist symbols not on exchange and skipped: %s", dropped)
    logger.info(
        "🚀 Активный Watchlist (%s монет): %s",
        len(active_watchlist),
        active_watchlist,
    )
    if not active_watchlist:
        logger.error("Active watchlist is empty after market filter. Stopping bot.")
        return
    shared_state["watchlist_symbols"] = list(active_watchlist)

    open_trade_ids: dict[str, int] = {}
    break_even_done: set[str] = set()
    trading_halted_until_day_end = False
    scan_cycle = 0
    dry_day_start_balance = float(exchange.virtual_balance) if exchange.dry_run else 0.0
    dry_day = datetime.now(timezone.utc).date() if exchange.dry_run else None
    telegram_polling_task = (
        asyncio.create_task(notifier.start_polling()) if notifier.enabled else None
    )

    scheduler = AsyncIOScheduler(timezone=timezone.utc)

    async def _notify_text(text: str) -> None:
        if bool(shared_state.get("telegram_notifications", True)):
            await notifier.send_message(text)

    async def _notify_photo(photo_buf, caption: str) -> None:
        if bool(shared_state.get("telegram_notifications", True)):
            await notifier.send_photo_bytes(photo_buf, caption=caption)

    async def scheduled_daily_utc_report() -> None:
        if not notifier.enabled:
            return
        try:
            y = (datetime.now(timezone.utc).date() - timedelta(days=1)).isoformat()
            row_pnl = await pdb.get_daily_stats_pnl_for_day(y)
            if row_pnl is not None:
                day_pnl = float(row_pnl)
            else:
                day_pnl = await pdb.sum_closed_pnl_on_day(y)
            n = await pdb.count_closed_trades_on_day(y)
            bal_details = await exchange.get_usdt_balance()
            bal = float(bal_details.get("total_equity", 0.0) or 0.0)
            roi_d = (day_pnl / bal * 100.0) if bal > 1e-9 else 0.0
            await _notify_text(
                f"Итоги дня ({y}): {day_pnl:+.4f} USDT ({roi_d:+.2f}%) | Сделок: {n}"
            )
            rows = await pdb.get_daily_stats_chronological_all()
            chart_buf = generate_pnl_chart(
                rows, reference_balance=float(bal) if bal > 0 else None
            )
            await _notify_photo(chart_buf, "PnL за весь период (daily_stats, UTC)")
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Scheduled daily UTC report failed.")

    scheduler.add_job(
        scheduled_daily_utc_report,
        CronTrigger(hour=0, minute=0, second=5, timezone=timezone.utc),
        id="daily_pnl_utc",
        replace_existing=True,
    )
    scheduler.start()

    async def _reconcile_db_vs_exchange() -> None:
        if exchange.dry_run:
            return
        rows = await pdb.get_open_trades()
        sym_ex = await exchange.fetch_open_linear_symbols()
        for t in rows:
            sym = str(t["symbol"])
            if sym not in sym_ex:
                tid = int(t["id"])
                side = str(t.get("side") or "")
                entry = float(t.get("entry_price") or 0.0)
                amount = float(t.get("qty") or t.get("amount") or 0.0)
                real_pnl, close_reason = await exchange.infer_closed_trade_result(
                    symbol=sym,
                    side=side,
                    entry_price=entry,
                    amount=amount,
                    lookback_limit=10,
                )
                if real_pnl is None:
                    real_pnl = 0.0
                await pdb.close_trade_external(tid, pnl=float(real_pnl))
                logger.info(
                    "БД: id=%s %s open, позиция исчезла с биржи — запись закрыта (pnl=%.6f).",
                    tid,
                    sym,
                    float(real_pnl),
                )
                await _notify_text(
                    f"🛑 Сделка закрыта ({close_reason}) | {sym} | "
                    f"PnL: {float(real_pnl):+.4f} USDT."
                )

    async def _refresh_open_positions_shared(open_rows: list) -> None:
        ui: list[dict] = []
        for t in open_rows:
            sym = str(t.get("symbol", ""))
            side = str(t.get("side", ""))
            entry = float(t.get("entry_price") or 0.0)
            sl = float(t.get("stop_loss") or 0.0)
            lp = await exchange.get_last_price(sym)
            mark = float(lp) if lp is not None else entry
            roi = _roi_pct(entry, mark, side)
            ui.append(
                {
                    "symbol": sym,
                    "side": side,
                    "entry_price": entry,
                    "current_price": mark,
                    "current_sl": sl,
                    "roi_pct": roi,
                }
            )
        shared_state["open_positions"] = ui
        shared_state["open_positions_count"] = len(ui)

    async def _run_close_all_emergency() -> None:
        if exchange.dry_run:
            rows = await pdb.get_open_trades()
            total_pnl = 0.0
            lines: list[str] = []
            for t in rows:
                tid = int(t["id"])
                sym = str(t["symbol"])
                side = str(t["side"])
                entry = float(t["entry_price"] or 0.0)
                qty = float(t["qty"] or 0.0)
                lp = await exchange.get_last_price(sym)
                mark = float(lp) if lp is not None else entry
                if side == "long":
                    pnl_raw = (mark - entry) * qty
                else:
                    pnl_raw = (entry - mark) * qty
                pnl_net, fee_dry = net_pnl_after_taker_fees(
                    pnl_raw, qty, entry, mark, rate=TAKER_FEE_RATE
                )
                entry_side = "buy" if side == "long" else "sell"
                await exchange.close_position_market(sym, entry_side, qty)
                total_pnl += pnl_net
                exchange.virtual_balance = float(exchange.virtual_balance) + pnl_net
                await pdb.close_trade(
                    tid,
                    pnl=pnl_net,
                    pnl_gross=pnl_raw,
                    fee_paid=fee_dry,
                )
                lines.append(
                    f"  {sym}: {pnl_net:+.4f} USDT net "
                    f"(gross {pnl_raw:+.4f}, fee ~{fee_dry:.4f})"
                )
            break_even_done.clear()
            open_trade_ids.clear()
            shared_state["open_positions"] = []
            shared_state["open_positions_count"] = 0
            body = "\n".join(lines) if lines else "  (открытых записей не было)"
            await _notify_text(
                f"🛑 [DRY RUN] Закрыть всё — готово.\n{body}\n\n"
                f"Итого PnL: {total_pnl:+.4f} USDT"
            )
            return
        _open_for_ids = await pdb.get_open_trades()
        ids_map = {str(t["symbol"]): int(t["id"]) for t in _open_for_ids}
        details = await exchange.fetch_open_linear_positions_detail()
        lines_live: list[str] = []
        sum_live = 0.0
        for row in details:
            sym = str(row["symbol"])
            pnl_est = float(row["unrealized_pnl"])
            order = await exchange.close_position_market(
                sym,
                str(row["entry_side"]),
                float(row["amount"]),
            )
            if order is None:
                logger.error("close_all: не удалось закрыть %s", sym)
                lines_live.append(f"  {sym}: ошибка закрытия")
                continue
            exit_px = float(order.get("average") or order.get("price") or 0.0)
            if exit_px <= 0:
                lp_c = await exchange.get_last_price(sym)
                exit_px = float(lp_c) if lp_c is not None else 0.0
            entry_p = float(row.get("entry_price") or 0.0)
            amt = float(row["amount"])
            if entry_p <= 0 and exit_px > 0:
                entry_p = exit_px
            pnl_net, fee_live = net_pnl_after_taker_fees(
                float(pnl_est), amt, entry_p, exit_px, rate=TAKER_FEE_RATE
            )
            tid = ids_map.pop(sym, None)
            if tid is not None:
                await pdb.close_trade(
                    int(tid),
                    pnl=pnl_net,
                    pnl_gross=float(pnl_est),
                    fee_paid=fee_live,
                )
            else:
                await pdb.close_trade_latest_open_by_symbol(
                    sym,
                    pnl=pnl_net,
                    pnl_gross=float(pnl_est),
                    fee_paid=fee_live,
                )
            sum_live += pnl_net
            lines_live.append(
                f"  {sym}: {pnl_net:+.4f} USDT net "
                f"(gross {pnl_est:+.4f}, fee ~{fee_live:.4f})"
            )
        for t in await pdb.get_open_trades():
            await pdb.close_trade_external(int(t["id"]), pnl=0.0)
            lines_live.append(f"  {t.get('symbol')}: 0.00 USDT (закрыто в БД без ордера)")
        break_even_done.clear()
        open_trade_ids.clear()
        shared_state["open_positions"] = []
        shared_state["open_positions_count"] = 0
        body_l = "\n".join(lines_live) if lines_live else "  (позиций на бирже не было)"
        await _notify_text(
            f"🛑 Закрыть всё — отчёт\n{body_l}\n\n"
            f"Сумма PnL по закрытым (оценка): {sum_live:+.4f} USDT"
        )

    try:
        while True:
            try:
                if trading_halted_until_day_end:
                    logger.info(
                        "Ожидание следующего UTC-дня (торговля приостановлена)."
                    )
                    await sleep_until_next_utc_midnight()
                    trading_halted_until_day_end = False
                    scan_cycle = 0
                    logger.info(
                        "Новый календарный день (UTC). Сканирование возобновлено."
                    )

                if shared_state.pop("close_all_execute", False):
                    try:
                        await _run_close_all_emergency()
                    except Exception:
                        logger.exception("Экстренное закрытие завершилось с ошибкой.")

                bank_details = await exchange.get_usdt_balance()
                bank = float(bank_details.get("total_equity", 0.0) or 0.0)
                if exchange.dry_run:
                    now_day = datetime.now(timezone.utc).date()
                    if dry_day is None or now_day != dry_day:
                        dry_day = now_day
                        dry_day_start_balance = float(exchange.virtual_balance)
                    # В DRY_RUN считаем дневной PnL только по виртуальному балансу.
                    daily_pnl = float(exchange.virtual_balance) - float(dry_day_start_balance)
                else:
                    daily_pnl = await pdb.get_today_realized_pnl_utc()
                loss_ceiling = -DAILY_LOSS_FRACTION_OF_BANK * max(bank, 0.0)
                shared_state["balance"] = float(bank)
                shared_state["balance_details"] = dict(bank_details)
                shared_state["daily_pnl"] = float(daily_pnl)
                if bank > 0 and daily_pnl < loss_ceiling:
                    logger.error(
                        "⛔ КРИТИЧЕСКИЙ УБЫТОК ЗА ДЕНЬ. ТОРГОВЛЯ ОСТАНОВЛЕНА."
                    )
                    logger.error(
                        "PnL за сегодня: %.2f USDT, порог (30%% банка): %.2f USDT, банк: %.2f.",
                        daily_pnl,
                        loss_ceiling,
                        bank,
                    )
                    trading_halted_until_day_end = True
                    continue

                scan_cycle += 1
                shared_state["trading_paused"] = bool(TRADING_PAUSED)
                if scan_cycle % 10 == 0:
                    n_trades, pnl_sum = await pdb.get_today_closed_trade_stats()
                    logger.info(
                        "Всего сделок за сегодня: %s | Профит: %.2f USDT",
                        n_trades,
                        pnl_sum,
                    )

                await _reconcile_db_vs_exchange()
                open_trades = await pdb.get_open_trades()
                open_trade_ids.clear()
                open_trade_ids.update({str(t["symbol"]): int(t["id"]) for t in open_trades})
                open_by_symbol = {str(t["symbol"]): t for t in open_trades}
                open_positions_count = len(open_trades)
                shared_state["open_positions_count"] = int(open_positions_count)
                shared_state["daily_stats_block"] = await pdb.format_daily_stats_block(14)
                if open_trades:
                    await _refresh_open_positions_shared(open_trades)
                else:
                    shared_state["open_positions"] = []
                    shared_state["open_positions_count"] = 0

                btc_frames = await exchange.get_kline_data("BTC/USDT:USDT", ["4h"], limit=220)
                btc_4h = btc_frames.get("4h") if isinstance(btc_frames, dict) else None
                btc_regime = _btc_regime_signal(btc_4h)
                if btc_4h is not None and not btc_4h.empty and len(btc_4h) >= 210:
                    ema200_s = btc_4h["close"].astype(float).ewm(span=200, adjust=False).mean()
                    shared_state["btc_price"] = float(btc_4h["close"].iloc[-1])
                    shared_state["btc_ema200"] = float(ema200_s.iloc[-1])
                    shared_state["btc_regime_label"] = (
                        "BULLISH"
                        if btc_regime > 0
                        else ("BEARISH" if btc_regime < 0 else "NEUTRAL")
                    )
                else:
                    shared_state["btc_price"] = None
                    shared_state["btc_ema200"] = None
                    shared_state["btc_regime_label"] = "N/A"

                max_open = _effective_max_open_positions(shared_state)
                active_watchlist = [sym for sym in WATCHLIST if sym in market_symbols_set]
                shared_state["watchlist_symbols"] = list(active_watchlist)
                if not active_watchlist:
                    await sleep_until_next_15m_utc_bar_close()
                    continue

                for idx, symbol in enumerate(active_watchlist):
                    if idx > 0:
                        await asyncio.sleep(0.5)
                    if open_positions_count >= max_open:
                        logger.info(
                            "Max open positions reached (%s/%s). Waiting next cycle.",
                            open_positions_count,
                            max_open,
                        )
                        break

                    raw_klines = await exchange.get_kline_data(symbol, SCAN_TIMEFRAMES, limit=200)
                    data_frames_closed = _drop_incomplete_last_candle(raw_klines)
                    if data_frames_closed is None:
                        logger.warning("Klines fetch failed for %s", symbol)
                        continue
                    has_open = symbol in open_by_symbol

                    if has_open:
                        data_frames = data_frames_closed
                        t_row = open_by_symbol.get(symbol)
                        if t_row is None:
                            await asyncio.sleep(1)
                            continue
                        try:
                            # One-Way reversal: opposite signal closes current side first.
                            rev_orch = await orchestrator.get_combined_signal(data_frames)
                            rev_signal = _normalize_signal(rev_orch.get("final_signal"))
                            current_side = str(t_row.get("side") or "").lower()
                            opposite_reversal = (
                                (current_side == "long" and rev_signal == -1)
                                or (current_side == "short" and rev_signal == 1)
                            )
                            if opposite_reversal:
                                pnl_data_rev = await exchange.get_position_pnl(symbol)
                                contracts_rev = float(pnl_data_rev.get("contracts") or 0.0)
                                entry_side_rev = "buy" if current_side == "long" else "sell"
                                if contracts_rev > 0:
                                    logger.info(
                                        "One-Way reversal %s: close %s first, then wait next cycle for new entry.",
                                        symbol,
                                        current_side.upper(),
                                    )
                                    close_order = await exchange.close_position_market(
                                        symbol=symbol,
                                        side=entry_side_rev,
                                        amount=contracts_rev,
                                    )
                                    if close_order is not None:
                                        tid_rev = open_trade_ids.pop(symbol, None)
                                        pnl_rev_raw = float(
                                            pnl_data_rev.get("unrealized_pnl") or 0.0
                                        )
                                        exit_rev = float(
                                            close_order.get("average")
                                            or close_order.get("price")
                                            or 0.0
                                        )
                                        if exit_rev <= 0:
                                            lp_r = await exchange.get_last_price(symbol)
                                            exit_rev = float(lp_r) if lp_r is not None else 0.0
                                        entry_rev = float(
                                            pnl_data_rev.get("entry_price")
                                            or t_row.get("entry_price")
                                            or 0.0
                                        )
                                        if entry_rev <= 0 and exit_rev > 0:
                                            entry_rev = exit_rev
                                        net_rev, fee_rev = net_pnl_after_taker_fees(
                                            pnl_rev_raw,
                                            contracts_rev,
                                            entry_rev,
                                            exit_rev,
                                            rate=TAKER_FEE_RATE,
                                        )
                                        if tid_rev is not None:
                                            await pdb.close_trade(
                                                int(tid_rev),
                                                pnl=net_rev,
                                                pnl_gross=pnl_rev_raw,
                                                fee_paid=fee_rev,
                                            )
                                        else:
                                            await pdb.close_trade_latest_open_by_symbol(
                                                symbol,
                                                pnl=net_rev,
                                                pnl_gross=pnl_rev_raw,
                                                fee_paid=fee_rev,
                                            )
                                        break_even_done.discard(symbol)
                                        cur_positions = [
                                            p
                                            for p in list(shared_state.get("open_positions", []))
                                            if str(p.get("symbol")) != symbol
                                        ]
                                        shared_state["open_positions"] = cur_positions
                                        shared_state["open_positions_count"] = len(cur_positions)
                                await asyncio.sleep(1)
                                continue

                            if exchange.dry_run:
                                side_db = str(t_row.get("side") or "")
                                entry = float(t_row.get("entry_price") or 0.0)
                                qty = float(t_row.get("qty") or 0.0)
                                sl_v = float(t_row.get("stop_loss") or 0.0)
                                tp_v = float(t_row.get("take_profit") or 0.0)
                                trail_anchor = float(t_row.get("trail_anchor") or entry)
                                df_5m_open = (
                                    data_frames.get("5m")
                                    if isinstance(data_frames, dict)
                                    else None
                                )
                                if df_5m_open is None or df_5m_open.empty:
                                    await asyncio.sleep(1)
                                    continue
                                mark = float(df_5m_open.iloc[-1]["close"])

                                # Virtual trailing: подтягиваем SL по движению в нашу сторону.
                                if side_db == "long":
                                    trail_anchor_new = max(trail_anchor, mark)
                                    sl_new = max(sl_v, trail_anchor_new * 0.99)
                                else:
                                    trail_anchor_new = min(trail_anchor, mark)
                                    sl_new = min(sl_v, trail_anchor_new * 1.01) if sl_v > 0 else (
                                        trail_anchor_new * 1.01
                                    )
                                if abs(sl_new - sl_v) > 1e-12 or abs(trail_anchor_new - trail_anchor) > 1e-12:
                                    old_sl_trail = float(sl_v)
                                    await pdb.update_sl_trail(
                                        int(t_row["id"]),
                                        current_sl=sl_new,
                                        trail_anchor=trail_anchor_new,
                                    )
                                    sl_v = sl_new
                                    t_row["stop_loss"] = sl_new
                                    t_row["trail_anchor"] = trail_anchor_new
                                    if abs(sl_new - old_sl_trail) > 1e-12:
                                        await _notify_breakeven_sl_if_needed(
                                            notifier=notifier,
                                            pdb=pdb,
                                            t_row=t_row,
                                            symbol=symbol,
                                            old_sl=old_sl_trail,
                                            new_sl=float(sl_new),
                                        )

                                if side_db == "long":
                                    upnl = (mark - entry) * qty
                                    ppct = ((mark - entry) / entry) * 100.0 if entry > 0 else 0.0
                                    hit_tp = tp_v > 0 and mark >= tp_v
                                    hit_sl = sl_v > 0 and mark <= sl_v
                                else:
                                    upnl = (entry - mark) * qty
                                    ppct = ((entry - mark) / entry) * 100.0 if entry > 0 else 0.0
                                    hit_tp = tp_v > 0 and mark <= tp_v
                                    hit_sl = sl_v > 0 and mark >= sl_v
                                pnl_data = {
                                    "unrealized_pnl": upnl,
                                    "pnl_percent": ppct,
                                    "side": side_db,
                                    "contracts": qty,
                                    "entry_price": entry,
                                    "dry_hit_tp": hit_tp,
                                    "dry_hit_sl": hit_sl,
                                    "dry_mark": mark,
                                    "dry_sl": sl_v,
                                }
                                r_m = _r_multiple(entry, mark, t_row.get("initial_sl"), side_db)
                                if r_m is not None:
                                    prev_m = float(t_row.get("max_r_reached") or 0.0)
                                    if r_m > prev_m:
                                        await pdb.update_sl_trail(int(t_row["id"]), max_r_reached=r_m)
                                        t_row["max_r_reached"] = r_m
                            else:
                                pnl_data = await exchange.get_position_pnl(symbol)
                            upnl = float(pnl_data["unrealized_pnl"])
                            ppct = float(pnl_data["pnl_percent"])
                            logger.info(
                                "┌─ %s ─ PnL %+.4f USDT ─ ROI %+.2f%% ─┐",
                                symbol,
                                upnl,
                                ppct,
                            )
                            cur_positions = list(shared_state.get("open_positions", []))
                            for p in cur_positions:
                                if str(p.get("symbol")) == symbol:
                                    p["roi_pct"] = ppct
                                    if exchange.dry_run:
                                        p["current_price"] = float(
                                            pnl_data.get("dry_mark")
                                            or p.get("current_price")
                                            or p.get("entry_price")
                                            or 0.0
                                        )
                                        p["current_sl"] = float(
                                            pnl_data.get("dry_sl", p.get("current_sl", 0.0))
                                        )
                                    else:
                                        lp_u = await exchange.get_last_price(symbol)
                                        if lp_u is not None:
                                            p["current_price"] = float(lp_u)
                                        ep_u = pnl_data.get("entry_price")
                                        if ep_u is not None:
                                            p["entry_price"] = float(ep_u)
                            shared_state["open_positions"] = cur_positions
                            if not exchange.dry_run:
                                lpx = await exchange.get_last_price(symbol)
                                em = (
                                    float(lpx)
                                    if lpx is not None
                                    else float(pnl_data.get("entry_price") or 0.0)
                                )
                                ent = float(pnl_data.get("entry_price") or 0.0)
                                ps = str(pnl_data.get("side") or "")
                                r_m = _r_multiple(ent, em, t_row.get("initial_sl"), ps)
                                if r_m is not None:
                                    prev_m = float(t_row.get("max_r_reached") or 0.0)
                                    if r_m > prev_m:
                                        await pdb.update_sl_trail(int(t_row["id"]), max_r_reached=r_m)
                                        t_row["max_r_reached"] = r_m
                            if (
                                ppct >= 10.0
                                and symbol not in break_even_done
                            ):
                                ep = pnl_data.get("entry_price")
                                pos_side_be = pnl_data.get("side")
                                if (
                                    ep is not None
                                    and float(ep) > 0
                                    and pos_side_be in ("long", "short")
                                ):
                                    logger.info(
                                        "🛡️ %s: Профит > 10%%, переводим стоп в безубыток",
                                        symbol,
                                    )
                                    entry_side_be = (
                                        "buy"
                                        if pos_side_be == "long"
                                        else "sell"
                                    )
                                    sl_before_be = float(t_row.get("stop_loss") or 0.0)
                                    be_res = await exchange.move_to_break_even(
                                        symbol,
                                        entry_side_be,
                                        float(ep),
                                    )
                                    if be_res is not None:
                                        break_even_done.add(symbol)
                                        tid_be = open_trade_ids.get(symbol)
                                        if tid_be is not None:
                                            ep_f = float(ep)
                                            await pdb.update_sl_trail(
                                                int(tid_be),
                                                current_sl=ep_f,
                                                trail_anchor=ep_f,
                                            )
                                            t_row["stop_loss"] = ep_f
                                            await _notify_breakeven_sl_if_needed(
                                                notifier=notifier,
                                                pdb=pdb,
                                                t_row=t_row,
                                                symbol=symbol,
                                                old_sl=sl_before_be,
                                                new_sl=ep_f,
                                            )
                                        for p in shared_state.get("open_positions", []):
                                            if str(p.get("symbol")) == symbol:
                                                p["current_sl"] = float(ep)
                                                break
                            if ppct > 1.0:
                                logger.info(
                                    "🔥 Позиция в хорошем плюсе, работает Trailing Stop"
                                )
                            profit_reversal_exit = False
                            loss_reversal_exit = False
                            if data_frames is not None:
                                orch = await orchestrator.get_combined_signal(
                                    data_frames
                                )
                                logger.info(
                                    "Orchestrator (open position) for %s: %s",
                                    symbol,
                                    orch,
                                )
                                total_score = float(orch["total_score"])
                                pos_side = pnl_data.get("side")
                                ppct_now = float(pnl_data["pnl_percent"])
                                opposing_trend = (
                                    (pos_side == "long" and total_score < 0)
                                    or (
                                        pos_side == "short"
                                        and total_score > 0
                                    )
                                )
                                profit_reversal_exit = (
                                    ppct_now > 10.0 and opposing_trend
                                )
                                loss_reversal_exit = (
                                    ppct_now < EMERGENCY_LOSS_PCT
                                    and opposing_trend
                                )

                            hit_tp = bool(pnl_data.get("dry_hit_tp", False))
                            hit_sl = bool(pnl_data.get("dry_hit_sl", False))
                            if profit_reversal_exit or loss_reversal_exit or hit_tp or hit_sl:
                                reason = "profit > 10% + opposing trend"
                                if loss_reversal_exit:
                                    reason = "-5% loss + opposing trend confirmed"
                                if hit_tp:
                                    reason = "virtual_take_profit"
                                elif hit_sl:
                                    reason = "virtual_stop_loss_or_trailing"
                                logger.info(
                                    "Smart exit for %s (%s): pnl_percent=%s",
                                    symbol,
                                    reason,
                                    pnl_data["pnl_percent"],
                                )
                                pos_side = pnl_data.get("side")
                                contracts = float(pnl_data.get("contracts") or 0.0)
                                if (
                                    pos_side not in ("long", "short")
                                    or contracts <= 0
                                ):
                                    logger.warning(
                                        "Cannot close %s: missing side or size (side=%s contracts=%s).",
                                        symbol,
                                        pos_side,
                                        contracts,
                                    )
                                else:
                                    entry_side = (
                                        "buy" if pos_side == "long" else "sell"
                                    )
                                    if exchange.dry_run:
                                        order = {"id": "dry-close", "dry_run": True}
                                    else:
                                        order = await exchange.close_position_market(
                                            symbol=symbol,
                                            side=entry_side,
                                            amount=contracts,
                                        )
                                    if order is not None:
                                        if exchange.dry_run:
                                            exit_px = float(pnl_data.get("dry_mark") or 0.0)
                                        else:
                                            exit_px = order.get("average") or order.get(
                                                "price"
                                            )
                                            if exit_px is None:
                                                exit_px = await exchange.get_last_price(
                                                    symbol
                                                )
                                            if exit_px is None:
                                                exit_px = 0.0
                                            else:
                                                exit_px = float(exit_px)
                                        pnl_raw = float(pnl_data["unrealized_pnl"])
                                        entry_close = float(
                                            pnl_data.get("entry_price")
                                            or t_row.get("entry_price")
                                            or 0.0
                                        )
                                        if entry_close <= 0 and exit_px > 0:
                                            entry_close = exit_px
                                        pnl_net, pnl_fee = net_pnl_after_taker_fees(
                                            pnl_raw,
                                            contracts,
                                            entry_close,
                                            exit_px,
                                            rate=TAKER_FEE_RATE,
                                        )
                                        notional = abs(entry_close * contracts)
                                        pnl_p = (
                                            (pnl_net / notional) * 100.0
                                            if notional > 1e-12
                                            else float(pnl_data["pnl_percent"])
                                        )
                                        if exchange.dry_run:
                                            exchange.virtual_balance += pnl_net
                                        tid = open_trade_ids.pop(symbol, None)
                                        if tid is not None:
                                            await pdb.close_trade(
                                                int(tid),
                                                pnl=pnl_net,
                                                pnl_gross=pnl_raw,
                                                fee_paid=pnl_fee,
                                            )
                                            logger.info(
                                                "Trade %s closed in DB (net=%.4f gross=%.4f fee=%.4f pnl_pct=%.2f).",
                                                tid,
                                                pnl_net,
                                                pnl_raw,
                                                pnl_fee,
                                                pnl_p,
                                            )
                                        else:
                                            closed_ok = await pdb.close_trade_latest_open_by_symbol(
                                                symbol,
                                                pnl=pnl_net,
                                                pnl_gross=pnl_raw,
                                                fee_paid=pnl_fee,
                                            )
                                            if closed_ok:
                                                logger.info(
                                                    "Latest OPEN trade for %s closed (net=%.4f gross=%.4f fee=%.4f pnl_pct=%.2f).",
                                                    symbol,
                                                    pnl_net,
                                                    pnl_raw,
                                                    pnl_fee,
                                                    pnl_p,
                                                )
                                            else:
                                                logger.warning(
                                                    "No OPEN trade found in DB for %s while market close succeeded.",
                                                    symbol,
                                                )
                                        append_trade_close(
                                            symbol=symbol,
                                            side=pos_side,
                                            profit_usdt=pnl_net,
                                            pnl_gross_usdt=pnl_raw,
                                            fee_usdt=pnl_fee,
                                        )
                                        tag = _ticker_tag(symbol)
                                        side_label = "LONG 📈" if pos_side == "long" else "SHORT 📉"
                                        if pnl_net > 0:
                                            title = f"🟢 <b>ПРОФИТ | {tag}</b>"
                                            money_emoji = "💰"
                                        elif pnl_net < 0:
                                            title = f"🔴 <b>УБЫТОК | {tag}</b>"
                                            money_emoji = "🩸"
                                        else:
                                            title = f"⚪️ <b>ЗАКРЫТО В Б/У | {tag}</b>"
                                            money_emoji = "⚖️"
                                        close_reason_label = (
                                            "Take Profit"
                                            if reason == "virtual_take_profit"
                                            else "Stop Loss"
                                            if reason == "virtual_stop_loss_or_trailing"
                                            else "Trailing"
                                            if "profit > 10%" in reason
                                            else "Risk Exit"
                                        )
                                        close_msg = (
                                            f"{title}\n\n"
                                            f"Направление: <b>{side_label}</b>\n"
                                            f"PnL (нетто): <b>{pnl_net:+.4f} USDT</b> ({pnl_p:+.2f}%) {money_emoji}\n"
                                            f"Брутто: {pnl_raw:+.4f} · Комиссия (taker ~{TAKER_FEE_RATE * 100:.3f}%×2): ~{pnl_fee:.4f} USDT\n\n"
                                            f"Вход: {float(pnl_data.get('entry_price') or t_row.get('entry_price') or 0.0):.6g}\n"
                                            f"Выход: {float(exit_px):.6g}\n"
                                            f"Причина: {close_reason_label}\n"
                                        )
                                        if exchange.dry_run:
                                            close_msg += "\n<i>DRY RUN</i>"
                                        await notifier.send_message(close_msg)
                                        break_even_done.discard(symbol)
                                        # Мгновенно обновляем shared_state, чтобы Telegram UI
                                        # показывал актуальный список позиций без ожидания
                                        # следующего цикла сканирования.
                                        cur_positions = list(shared_state.get("open_positions", []))
                                        cur_positions = [
                                            p
                                            for p in cur_positions
                                            if str(p.get("symbol")) != symbol
                                        ]
                                        shared_state["open_positions"] = cur_positions
                                        shared_state["open_positions_count"] = len(cur_positions)
                        finally:
                            del data_frames
                        await asyncio.sleep(1)
                        continue

                    if bool(TRADING_PAUSED):
                        await asyncio.sleep(1)
                        continue

                    data_frames = data_frames_closed
                    if data_frames is None:
                        logger.warning(
                            "Пропуск монеты %s из-за отсутствия данных.", symbol
                        )
                        await asyncio.sleep(1)
                        continue

                    try:
                        orchestrator_result = await orchestrator.get_combined_signal(
                            data_frames
                        )
                        logger.info(
                            "Orchestrator result for %s: %s",
                            symbol,
                            orchestrator_result,
                        )

                        try:
                            signal = _normalize_signal(orchestrator_result.get("final_signal"))
                        except Exception:
                            logger.exception(
                                "%s: invalid final_signal from orchestrator: %r",
                                symbol,
                                orchestrator_result.get("final_signal"),
                            )
                            await asyncio.sleep(1)
                            continue
                        total_score = float(orchestrator_result.get("total_score", 0.0))
                        if signal == 0:
                            await asyncio.sleep(1)
                            continue
                        if bool(shared_state.get("halt_new_entries", False)):
                            logger.warning("Новые входы остановлены через /stop.")
                            await asyncio.sleep(1)
                            continue

                        log_senior_timeframe_confirmation(data_frames, signal)

                        if signal == 1:
                            side = "buy"
                        elif signal == -1:
                            side = "sell"
                        else:
                            logger.warning("%s: normalized signal is out of expected range: %s", symbol, signal)
                            await asyncio.sleep(1)
                            continue
                        if exchange.dry_run:
                            n_long, n_short = _dry_run_counts(open_trades)
                        else:
                            n_long, n_short = await exchange.count_open_positions_by_side()
                        if side == "buy" and n_long >= MAX_DIRECTIONAL_POSITIONS:
                            logger.info(
                                "Max LONG exposure (%s/%s) — пропуск нового LONG по %s.",
                                n_long,
                                MAX_DIRECTIONAL_POSITIONS,
                                symbol,
                            )
                            await asyncio.sleep(1)
                            continue
                        if side == "sell" and n_short >= MAX_DIRECTIONAL_POSITIONS:
                            logger.info(
                                "Max SHORT exposure (%s/%s) — пропуск нового SHORT по %s.",
                                n_short,
                                MAX_DIRECTIONAL_POSITIONS,
                                symbol,
                            )
                            await asyncio.sleep(1)
                            continue

                        balance_details = await exchange.get_usdt_balance()
                        balance = float(balance_details.get("total_equity", 0.0) or 0.0)
                        if balance < 10:
                            logger.warning("Недостаточно средств")
                            await asyncio.sleep(1)
                            continue

                        df_5m = data_frames.get("5m")
                        if df_5m is None or df_5m.empty:
                            logger.warning(
                                "%s: missing 5m data for entry price/ATR.", symbol
                            )
                            await asyncio.sleep(1)
                            continue

                        entry_price = float(df_5m.iloc[-1]["close"])
                        ref_close = entry_price
                        last_live = await exchange.get_last_price(symbol)
                        if (
                            last_live is not None
                            and ref_close > 0
                            and abs(last_live - ref_close) / ref_close
                            > FAT_FINGER_MAX_DEVIATION
                        ):
                            logger.warning(
                                "Fat finger guard: %s ref_close=%.8g vs last=%.8g "
                                "(>|%.1f%%|) — вход отменён.",
                                symbol,
                                ref_close,
                                last_live,
                                FAT_FINGER_MAX_DEVIATION * 100.0,
                            )
                            await asyncio.sleep(1)
                            continue
                        atr_dist = risk_manager.calculate_atr_stop(df_5m, ATR_MULTIPLIER)
                        if atr_dist is None or atr_dist <= 0:
                            atr_dist = entry_price * 0.01

                        # Предохранитель: стоп не уже 0.5% от входа.
                        min_stop_dist = entry_price * (MIN_STOP_DISTANCE_PCT / 100.0)
                        stop_dist = max(float(atr_dist), float(min_stop_dist))
                        sl_pct = (stop_dist / entry_price) * 100.0 if entry_price > 0 else 0.0

                        if side == "buy":
                            sl_raw = entry_price - stop_dist
                            tp_raw = entry_price + (entry_price - sl_raw) * RISK_REWARD_RATIO
                        else:
                            sl_raw = entry_price + stop_dist
                            tp_raw = entry_price - (sl_raw - entry_price) * RISK_REWARD_RATIO
                        sl, tp = round(sl_raw, 6), round(tp_raw, 6)

                        # Risk engine uses persisted settings (single source of truth).
                        current_settings = await get_settings()
                        configured_risk_pct = float(current_settings.get("risk_pct", 5.0))
                        base_leverage = float(current_settings.get("leverage", 10))
                        shared_state["risk_pct"] = configured_risk_pct
                        shared_state["leverage"] = int(base_leverage)
                        quote_usdt = (balance * configured_risk_pct / 100.0) * base_leverage
                        amount = quote_usdt / entry_price if entry_price > 0 else 0.0

                        if amount <= 0:
                            logger.warning(
                                "Calculated amount is invalid for %s (amount=%s). Skipping order.",
                                symbol,
                                amount,
                            )
                            await asyncio.sleep(1)
                            continue

                        order_cost_usdt = amount * entry_price
                        if order_cost_usdt > balance:
                            logger.error(
                                "Sanity-check reject for %s: order_cost=%.6f USDT, "
                                "balance=%.6f",
                                symbol,
                                order_cost_usdt,
                                balance,
                            )
                            await asyncio.sleep(1)
                            continue

                        sl_dist_pct = (
                            abs(entry_price - sl) / entry_price * 100.0
                            if entry_price > 0
                            else 0.0
                        )
                        logger.info(
                            "🧪 Dry-run контроль: при входе сейчас по ~%s стоп-лосс был бы "
                            "на уровне %s (расстояние ≈%.3f%% от цены входа).",
                            entry_price,
                            sl,
                            sl_dist_pct,
                        )

                        logger.info(
                            "Placing market order: symbol=%s price=%s amount=%s sl=%s tp=%s (sl_pct≈%.3f%% ATRx%s)",
                            symbol,
                            entry_price,
                            amount,
                            sl,
                            tp,
                            sl_pct,
                            ATR_MULTIPLIER,
                        )
                        order = await exchange.create_market_order(
                            symbol=symbol,
                            side=side,
                            amount=amount,
                            stop_loss=sl,
                            take_profit=tp,
                        )
                        if order is not None:
                            pos_side = "long" if side == "buy" else "short"
                            strat_tag = _strategy_names_for_signal(
                                orchestrator_result, signal
                            )
                            trade_id = await pdb.insert_open_trade(
                                symbol=symbol,
                                side=pos_side,
                                entry_price=entry_price,
                                amount=amount,
                                initial_sl=sl,
                                current_sl=sl,
                                take_profit=tp,
                                trail_anchor=entry_price,
                            )
                            open_trade_ids[symbol] = trade_id
                            break_even_done.discard(symbol)
                            logger.info(
                                "DB open trade id=%s symbol=%s hint=%s",
                                trade_id,
                                symbol,
                                strat_tag,
                            )
                            # Мгновенно обновляем shared_state, чтобы кнопка "Открытые позиции"
                            # в Telegram отражала новую сделку сразу после входа.
                            cur_positions = list(shared_state.get("open_positions", []))
                            cur_positions = [
                                p
                                for p in cur_positions
                                if str(p.get("symbol")) != symbol
                            ]
                            cur_positions.append(
                                {
                                    "symbol": symbol,
                                    "side": pos_side,
                                    "entry_price": float(entry_price),
                                }
                            )
                            shared_state["open_positions"] = cur_positions
                            shared_state["open_positions_count"] = len(cur_positions)
                            entry_tag = _ticker_tag(symbol)
                            entry_side_label = "LONG 📈" if pos_side == "long" else "SHORT 📉"
                            await notifier.send_new_position_message(
                                symbol=symbol,
                                entry_tag=entry_tag,
                                entry_side_label=entry_side_label,
                                entry_price=float(entry_price),
                                amount=float(amount),
                                sl=float(sl),
                                tp=float(tp),
                            )

                            # Bybit V5 race-condition: позиция может быть еще "нулевой"
                            # сразу после create_order. Даем бирже время зафиксировать позу.
                            await asyncio.sleep(2.0)
                            try:
                                await exchange.set_trailing_stop(
                                    symbol=symbol,
                                    side=side,
                                    callback_rate=0.01,
                                )
                            except Exception as e:
                                if "zero position" in str(e).lower():
                                    logger.warning(
                                        "%s: trailing stop hit zero-position race; retry in 3s.",
                                        symbol,
                                    )
                                    await asyncio.sleep(3.0)
                                    try:
                                        await exchange.set_trailing_stop(
                                            symbol=symbol,
                                            side=side,
                                            callback_rate=0.01,
                                        )
                                    except Exception:
                                        logger.exception(
                                            "%s: trailing stop retry failed.", symbol
                                        )
                                else:
                                    logger.exception(
                                        "%s: trailing stop failed with non-retry error.",
                                        symbol,
                                    )
                            logger.info(
                                "Order for %s placed successfully. Cooling down for 60 seconds.",
                                symbol,
                            )
                            await asyncio.sleep(60)

                        await asyncio.sleep(1)
                    finally:
                        del data_frames

                await sleep_until_next_15m_utc_bar_close()
            except KeyboardInterrupt:
                logger.info("KeyboardInterrupt received. Stopping trading loop.")
                break
            except Exception:
                logger.exception("Main trading loop error. Retry in 10s.")
                await asyncio.sleep(10)
    finally:
        try:
            scheduler.shutdown(wait=False)
        except Exception:
            logger.debug("Scheduler shutdown.", exc_info=True)
        if telegram_polling_task is not None:
            telegram_polling_task.cancel()
            try:
                await telegram_polling_task
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.warning("Telegram polling task finished with error.", exc_info=True)
        await notifier.close()
        await exchange.close()
        EXCHANGE_INSTANCE = None
        RUNTIME_STATE = None
        logger.info("Exchange session closed.")


if __name__ == "__main__":
    asyncio.run(main())

