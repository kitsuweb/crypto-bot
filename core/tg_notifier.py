from __future__ import annotations

import html
import io
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aiogram import Bot, Dispatcher, F
from aiogram.enums import ParseMode
from aiogram.filters import Command
from aiogram.types import (
    BufferedInputFile,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    KeyboardButton,
    Message,
    ReplyKeyboardMarkup,
    WebAppInfo,
)
from dotenv import load_dotenv

from core.settings_manager import get_settings, update_settings
from core.visualizer import generate_pnl_chart

if TYPE_CHECKING:
    from core.db_manager import DbManager
    from core.exchange_manager import ExchangeManager

logger = logging.getLogger(__name__)

_DEFAULT_LOG_PATH = Path(__file__).resolve().parent.parent / "data" / "app.log"


def _tail_log_file(path: Path, *, max_lines: int = 15, max_chars: int = 3500) -> str:
    if not path.is_file():
        return "(файл логов ещё не создан — нужен хотя бы один запуск с файловым логированием)"
    try:
        with path.open("rb") as f:
            f.seek(0, 2)
            size = f.tell()
            chunk = min(65536, max(size, 1))
            f.seek(max(0, size - chunk))
            raw = f.read().decode("utf-8", errors="replace")
    except OSError:
        return "(ошибка чтения файла логов)"
    lines = raw.splitlines()
    tail = "\n".join(lines[-max_lines:])
    if len(tail) > max_chars:
        tail = tail[-max_chars:]
    return tail


def _stop_distance_parts(side: str, current: float, sl: float) -> tuple[float, float]:
    if sl <= 0 or current <= 0:
        return 0.0, 0.0
    s = str(side).lower()
    if s == "long":
        dist = current - sl
    elif s == "short":
        dist = sl - current
    else:
        return 0.0, 0.0
    pct = (dist / current) * 100.0
    return dist, pct


class TelegramNotifier:
    def __init__(
        self,
        shared_state: dict[str, Any] | None = None,
        *,
        db_manager: DbManager | None = None,
        exchange_manager: ExchangeManager | None = None,
        log_file_path: Path | None = None,
    ) -> None:
        load_dotenv()
        self.token = (os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
        self.chat_id = (os.getenv("TELEGRAM_CHAT_ID") or "").strip()
        self.shared_state: dict[str, Any] = shared_state if shared_state is not None else {}
        self.db = db_manager
        self.exchange = exchange_manager
        self.log_file_path = log_file_path or _DEFAULT_LOG_PATH
        self.enabled = bool(self.token and self.chat_id)
        self.bot: Bot | None = None
        self.dp: Dispatcher | None = None
        if not self.enabled:
            logger.warning(
                "Telegram notifier disabled: TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID missing."
            )
            return
        self.bot = Bot(token=self.token)
        self.dp = Dispatcher()
        self._register_handlers()

    @property
    def _menu(self) -> ReplyKeyboardMarkup:
        return ReplyKeyboardMarkup(
            keyboard=[
                [
                    KeyboardButton(text="📊 Статус"),
                    KeyboardButton(text="💼 Открытые позиции"),
                ],
                [
                    KeyboardButton(text="📈 График"),
                    KeyboardButton(text="📜 История"),
                ],
                [
                    KeyboardButton(text="⛔ Стоп входов"),
                    KeyboardButton(text="🛑 Закрыть всё"),
                ],
                [
                    KeyboardButton(text="📋 Логи"),
                ],
            ],
            resize_keyboard=True,
        )

    async def _status_text(self) -> str:
        paused = bool(self.shared_state.get("trading_paused", False))
        mode_line = (
            "Статус: ⏸️ Пауза (только ведение сделок)"
            if paused
            else "Статус: 🟢 Активен"
        )
        balance = float(self.shared_state.get("balance", 0.0))
        daily_pnl = float(self.shared_state.get("daily_pnl", 0.0))
        open_count = int(self.shared_state.get("open_positions_count", 0))
        hist = str(self.shared_state.get("daily_stats_block", "")).strip()
        btc_px = self.shared_state.get("btc_price")
        btc_ema = self.shared_state.get("btc_ema200")
        regime = str(self.shared_state.get("btc_regime_label", "N/A"))
        max_o = int(self.shared_state.get("max_open_trades", 8))
        macro_on = bool(self.shared_state.get("macro_filter_enabled", True))
        settings = await get_settings()
        risk_cfg = float(settings.get("risk_pct", 5.0))
        lev_cfg = int(settings.get("leverage", 10))
        self.shared_state["risk_pct"] = risk_cfg
        self.shared_state["leverage"] = lev_cfg
        btc_line = "BTC: данные 4h недостаточны"
        if btc_px is not None and btc_ema is not None:
            btc_line = (
                f"BTC: {float(btc_px):.2f} USDT | EMA200: {float(btc_ema):.2f} | "
                f"Режим: {regime}"
            )
        base = (
            "📊 Статус бота\n"
            f"{mode_line}\n"
            f"Баланс: {balance:.2f} USDT\n"
            f"Дневной PnL (закрытый, UTC): {daily_pnl:+.4f} USDT\n"
            f"Открыто позиций: {open_count}\n"
            f"{btc_line}\n"
            f"Лимит позиций: {max_o} | MACRO (BTC EMA200): {'ON' if macro_on else 'OFF'}\n"
            f"Риск (config): {risk_cfg:.2f}% | Плечо (config): {lev_cfg}x"
        )
        if hist:
            return f"{base}\n\n{hist}"
        return base

    def _positions_text(self) -> str:
        positions = self.shared_state.get("open_positions") or []
        if not positions:
            return "Сделок пока нет 😴"
        lines = ["💼 Открытые позиции:"]
        for p in positions:
            symbol = str(p.get("symbol", "?"))
            side = str(p.get("side", "?")).upper()
            entry = float(p.get("entry_price", 0.0))
            cur = float(p.get("current_price", entry))
            sl = float(p.get("current_sl", 0.0))
            d_abs, d_pct = _stop_distance_parts(side, cur, sl)
            lines.append(
                f"- {symbol} {side} | Вход: {entry:.6g} | Текущая: {cur:.6g} | SL: {sl:.6g} | "
                f"до SL: {d_abs:+.6g} ({d_pct:+.2f}%)"
            )
        return "\n".join(lines)

    async def _settings_keyboard(self) -> InlineKeyboardMarkup:
        max_o = int(self.shared_state.get("max_open_trades", 8))
        macro = bool(self.shared_state.get("macro_filter_enabled", True))
        settings = await get_settings()
        lev = int(settings.get("leverage", 10))
        self.shared_state["leverage"] = lev
        row_max = [
            InlineKeyboardButton(
                text=f"{'✓ ' if max_o == 3 else ''}MAX 3",
                callback_data="cfg:max:3",
            ),
            InlineKeyboardButton(
                text=f"{'✓ ' if max_o == 5 else ''}MAX 5",
                callback_data="cfg:max:5",
            ),
            InlineKeyboardButton(
                text=f"{'✓ ' if max_o == 8 else ''}MAX 8",
                callback_data="cfg:max:8",
            ),
        ]
        row_macro = [
            InlineKeyboardButton(
                text=("✓ MACRO ON" if macro else "MACRO ON"),
                callback_data="cfg:macro:1",
            ),
            InlineKeyboardButton(
                text=("✓ MACRO OFF" if not macro else "MACRO OFF"),
                callback_data="cfg:macro:0",
            ),
        ]
        row_lev = [
            InlineKeyboardButton(
                text=f"{'✓ ' if lev == 5 else ''}LEV 5x",
                callback_data="cfg:lev:5",
            ),
            InlineKeyboardButton(
                text=f"{'✓ ' if lev == 10 else ''}LEV 10x",
                callback_data="cfg:lev:10",
            ),
            InlineKeyboardButton(
                text=f"{'✓ ' if lev == 20 else ''}LEV 20x",
                callback_data="cfg:lev:20",
            ),
        ]
        return InlineKeyboardMarkup(inline_keyboard=[row_max, row_macro, row_lev])

    def _register_handlers(self) -> None:
        if self.dp is None:
            return

        @self.dp.message(Command("start"))
        async def _on_start(message: Message) -> None:
            await message.answer(
                "Привет! Управление ботом доступно через кнопки ниже.",
                reply_markup=self._menu,
            )

        @self.dp.message(Command("status"))
        async def _on_status(message: Message) -> None:
            await message.answer(await self._status_text(), reply_markup=self._menu)

        @self.dp.message(Command("positions"))
        async def _on_positions(message: Message) -> None:
            await message.answer(self._positions_text(), reply_markup=self._menu)

        @self.dp.message(Command("stop"))
        async def _on_stop(message: Message) -> None:
            self.shared_state["halt_new_entries"] = True
            await message.answer(
                "⛔ Новые входы остановлены. Открытые позиции продолжают сопровождаться.",
                reply_markup=self._menu,
            )

        @self.dp.message(Command("close_all"))
        async def _on_close_all_cmd(message: Message) -> None:
            self.shared_state["close_all_execute"] = True
            await message.answer(
                "Запрос принят: в ближайшем цикле все позиции будут закрыты по рынку, "
                "статус в БД обновлён. Отчёт придёт отдельным сообщением.",
                reply_markup=self._menu,
            )

        @self.dp.message(Command("logs"))
        async def _on_logs_cmd(message: Message) -> None:
            tail = _tail_log_file(self.log_file_path, max_lines=15)
            escaped = html.escape(tail, quote=True)
            text = f"<pre><code>{escaped}</code></pre>"
            await message.answer(
                text,
                parse_mode=ParseMode.HTML,
                reply_markup=self._menu,
            )

        @self.dp.message(Command("pause"))
        async def _on_pause_cmd(message: Message) -> None:
            self.shared_state["trading_paused"] = True
            await message.answer(
                "⏸️ Техническая пауза: новые входы отключены, открытые позиции сопровождаются.",
                reply_markup=self._menu,
            )

        @self.dp.message(Command("resume"))
        async def _on_resume_cmd(message: Message) -> None:
            self.shared_state["trading_paused"] = False
            await message.answer(
                "▶️ Торговля возобновлена: поиск сигналов снова активен.",
                reply_markup=self._menu,
            )

        @self.dp.message(Command("chart"))
        async def _on_chart_cmd(message: Message) -> None:
            if self.db is None or self.bot is None:
                await message.answer("БД недоступна.", reply_markup=self._menu)
                return
            rows = await self.db.get_daily_stats_chronological_all()
            ref = float(self.shared_state.get("balance", 0.0)) or None
            bio = generate_pnl_chart(rows, reference_balance=ref)
            raw = bio.read()
            await message.answer_photo(
                BufferedInputFile(raw, filename="equity.png"),
                caption="Накопленный PnL (UTC, daily_stats)",
                reply_markup=self._menu,
            )

        @self.dp.message(Command("history"))
        async def _on_history_cmd(message: Message) -> None:
            if self.db is None:
                await message.answer("БД недоступна.", reply_markup=self._menu)
                return
            trades = await self.db.get_recent_closed_trades(10)
            if not trades:
                await message.answer("Закрытых сделок в БД пока нет.", reply_markup=self._menu)
                return
            lines = ["📜 Последние закрытые сделки:"]
            for t in trades:
                sym = str(t.get("symbol", "?"))
                roi = float(t.get("roi_pct", 0.0))
                pnl = float(t.get("pnl", 0.0))
                lines.append(f"- {sym} | ROI: {roi:+.2f}% | {pnl:+.4f} USDT")
            await message.answer("\n".join(lines), reply_markup=self._menu)

        @self.dp.message(Command("settings"))
        async def _on_settings_cmd(message: Message) -> None:
            await message.answer(
                "⚙️ Настройки (применяются в торговом цикле):\n"
                "— MAX: максимум одновременно открытых позиций в БД.\n"
                "— MACRO: фильтр входов по BTC EMA200 на 4h.\n"
                "— LEVERAGE: изменить плечо для активного watchlist.",
                reply_markup=await self._settings_keyboard(),
            )

        @self.dp.message(Command("app"))
        async def _on_app_cmd(message: Message) -> None:
            kb = InlineKeyboardMarkup(
                inline_keyboard=[
                    [
                        InlineKeyboardButton(
                            text="🧩 Открыть Mini App",
                            web_app=WebAppInfo(url="https://your-ngrok-url.com"),
                        )
                    ]
                ]
            )
            await message.answer(
                "Открой Mini App для управления ботом:",
                reply_markup=kb,
            )

        @self.dp.message(Command("leverage"))
        async def _on_leverage_cmd(message: Message) -> None:
            if self.exchange is None:
                await message.answer("Exchange manager недоступен.", reply_markup=self._menu)
                return
            txt = (message.text or "").strip()
            parts = txt.split()
            if len(parts) < 2:
                await message.answer(
                    "Использование: /leverage <число>, например /leverage 10",
                    reply_markup=self._menu,
                )
                return
            try:
                lev = int(parts[1])
            except ValueError:
                await message.answer("Плечо должно быть целым числом.", reply_markup=self._menu)
                return
            if lev < 1 or lev > 125:
                await message.answer("Допустимый диапазон плеча: 1..125.", reply_markup=self._menu)
                return
            symbols = list(self.shared_state.get("watchlist_symbols") or [])
            if not symbols:
                await message.answer("Watchlist пока пуст.", reply_markup=self._menu)
                return
            ok, total, errs = await self.exchange.set_global_leverage(lev, symbols)
            settings = await update_settings("leverage", lev)
            self.shared_state["leverage"] = int(settings["leverage"])
            if errs:
                preview = "\n".join(errs[:5])
                await message.answer(
                    f"✅ Плечо изменено на {int(settings['leverage'])}x: {ok}/{total}\n"
                    f"Ошибки:\n{preview}",
                    reply_markup=self._menu,
                )
            else:
                confirmed = await get_settings()
                await message.answer(
                    f"✅ Плечо успешно изменено на {int(confirmed['leverage'])}x для всех монет.",
                    reply_markup=self._menu,
                )

        @self.dp.message(Command("risk"))
        async def _on_risk_cmd(message: Message) -> None:
            txt = (message.text or "").strip()
            parts = txt.split()
            if len(parts) < 2:
                await message.answer(
                    "Использование: /risk <число>, например /risk 5",
                    reply_markup=self._menu,
                )
                return
            try:
                risk_pct = float(parts[1])
            except ValueError:
                await message.answer("Риск должен быть числом.", reply_markup=self._menu)
                return
            if risk_pct < 1 or risk_pct > 100:
                await message.answer("Допустимый диапазон риска: 1..100%.", reply_markup=self._menu)
                return
            settings = await update_settings("risk_pct", risk_pct)
            self.shared_state["risk_pct"] = float(settings["risk_pct"])
            confirmed = await get_settings()
            await message.answer(
                f"✅ Риск успешно изменен на {float(confirmed['risk_pct']):.2f}%.",
                reply_markup=self._menu,
            )

        @self.dp.callback_query(F.data.startswith("cfg:"))
        async def _on_cfg_callback(query: CallbackQuery) -> None:
            data = (query.data or "").strip()
            parts = data.split(":")
            if len(parts) != 3 or parts[0] != "cfg":
                await query.answer()
                return
            _, key, val = parts
            if key == "max":
                try:
                    n = int(val)
                except ValueError:
                    await query.answer("Некорректное значение")
                    return
                if n not in (3, 5, 8):
                    await query.answer("Допустимо: 3, 5, 8")
                    return
                self.shared_state["max_open_trades"] = n
                await query.answer(f"MAX_OPEN = {n}")
            elif key == "macro":
                self.shared_state["macro_filter_enabled"] = val == "1"
                await query.answer(
                    "MACRO включён" if self.shared_state["macro_filter_enabled"] else "MACRO выключен"
                )
            elif key == "lev":
                if self.exchange is None:
                    await query.answer("Exchange manager недоступен")
                    return
                try:
                    lev = int(val)
                except ValueError:
                    await query.answer("Некорректное плечо")
                    return
                symbols = list(self.shared_state.get("watchlist_symbols") or [])
                if not symbols:
                    await query.answer("Watchlist пуст")
                    return
                ok, total, errs = await self.exchange.set_global_leverage(lev, symbols)
                settings = await update_settings("leverage", lev)
                self.shared_state["leverage"] = int(settings["leverage"])
                if errs:
                    await query.answer(f"Leverage {lev}x: {ok}/{total}")
                    if query.message:
                        preview = "\n".join(errs[:4])
                        await query.message.answer(f"⚠️ Ошибки по плечу:\n{preview}")
                else:
                    confirmed = await get_settings()
                    await query.answer(f"Плечо {int(confirmed['leverage'])}x применено")
            else:
                await query.answer()
                return
            if query.message:
                try:
                    await query.message.edit_reply_markup(
                        reply_markup=await self._settings_keyboard()
                    )
                except Exception:
                    logger.debug("edit_reply_markup failed", exc_info=True)

        @self.dp.message(F.text == "📊 Статус")
        async def _on_status_btn(message: Message) -> None:
            await message.answer(await self._status_text(), reply_markup=self._menu)

        @self.dp.message(F.text == "💼 Открытые позиции")
        async def _on_positions_btn(message: Message) -> None:
            await message.answer(self._positions_text(), reply_markup=self._menu)

        @self.dp.message(F.text == "📈 График")
        async def _on_chart_btn(message: Message) -> None:
            await _on_chart_cmd(message)

        @self.dp.message(F.text == "📜 История")
        async def _on_history_btn(message: Message) -> None:
            await _on_history_cmd(message)

        @self.dp.message(F.text == "⛔ Стоп входов")
        async def _on_stop_btn(message: Message) -> None:
            self.shared_state["halt_new_entries"] = True
            await message.answer(
                "⛔ Новые входы остановлены. Открытые позиции продолжают сопровождаться.",
                reply_markup=self._menu,
            )

        @self.dp.message(F.text == "🛑 Закрыть всё")
        async def _on_close_all_btn(message: Message) -> None:
            self.shared_state["close_all_execute"] = True
            await message.answer(
                "Запрос принят: в ближайшем цикле все позиции будут закрыты по рынку, "
                "статус в БД обновлён. Отчёт придёт отдельным сообщением.",
                reply_markup=self._menu,
            )

        @self.dp.message(F.text == "📋 Логи")
        async def _on_logs_btn(message: Message) -> None:
            await _on_logs_cmd(message)

    async def send_new_position_message(
        self,
        *,
        symbol: str,
        entry_tag: str,
        entry_side_label: str,
        entry_price: float,
        amount: float,
        sl: float,
        tp: float,
    ) -> bool:
        """Риск/плечо из актуального bot_settings.json; при расхождении — плечо с биржи."""
        settings = await get_settings()
        risk = float(settings.get("risk_pct", 5.0))
        lev_cfg = int(settings.get("leverage", 10))
        self.shared_state["risk_pct"] = risk
        self.shared_state["leverage"] = lev_cfg

        lev_note = ""
        if self.exchange is not None and not self.exchange.dry_run:
            lev_ex = await self.exchange.get_linear_symbol_leverage(symbol)
            if lev_ex is not None and lev_ex != lev_cfg:
                lev_note = (
                    f"\n<i>На бирже: {lev_ex}x "
                    f"(в настройках бота: {lev_cfg}x)</i>"
                )

        text = (
            f"🔵 <b>НОВАЯ ПОЗИЦИЯ | {entry_tag}</b>\n\n"
            f"Направление: <b>{entry_side_label}</b>\n"
            f"Вход: <b>{entry_price:.6g}</b>\n"
            f"Объем: <b>{amount:.8g}</b>\n"
            f"Риск: <b>{risk:.2f}%</b>\n"
            f"Плечо: <b>{lev_cfg}x</b>{lev_note}\n"
            f"SL: {sl:.6g} | TP: {tp:.6g}"
        )
        return await self.send_message(text)

    async def send_message(self, text: str) -> bool:
        if not self.enabled or self.bot is None:
            return False
        try:
            await self.bot.send_message(
                chat_id=self.chat_id,
                text=text,
                parse_mode=ParseMode.HTML,
            )
            return True
        except Exception:
            logger.warning("Failed to send Telegram message.", exc_info=True)
            return False

    async def send_photo_bytes(
        self,
        photo: io.BytesIO,
        *,
        caption: str = "",
    ) -> bool:
        if not self.enabled or self.bot is None:
            return False
        try:
            photo.seek(0)
            raw = photo.read()
            await self.bot.send_photo(
                chat_id=self.chat_id,
                photo=BufferedInputFile(raw, filename="chart.png"),
                caption=caption[:1024] if caption else None,
            )
            return True
        except Exception:
            logger.warning("Failed to send Telegram photo.", exc_info=True)
            return False

    async def start_polling(self) -> None:
        if not self.enabled or self.bot is None or self.dp is None:
            return
        try:
            await self.dp.start_polling(self.bot, handle_signals=False)
        except Exception:
            logger.warning("Telegram polling stopped with error.", exc_info=True)
            raise

    async def close(self) -> None:
        if self.bot is not None:
            await self.bot.session.close()
