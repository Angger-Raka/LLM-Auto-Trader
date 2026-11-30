"""Two-way interactive Telegram command & inline-button handler."""

from __future__ import annotations

import html
import time
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from telegram import BotCommand, InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ParseMode
from telegram.error import BadRequest
from telegram.ext import Application, CallbackQueryHandler, CommandHandler, ContextTypes

from src.utils.logger import get_logger

if TYPE_CHECKING:
    from src.bot import TradingBot

log = get_logger(__name__)

_TELEGRAM_COMMANDS: list[BotCommand] = [
    BotCommand("menu", "Tampilkan menu tombol interaktif"),
    BotCommand("help", "Daftar semua fitur & perintah bot"),
    BotCommand("status", "Status bot, equity, breaker & budget LLM"),
    BotCommand("positions", "Daftar posisi terbuka saat ini"),
    BotCommand("market", "Harga live & perubahan 15m watchlist"),
    BotCommand("last", "Hasil & alasan analisis LLM terakhir"),
    BotCommand("pnl", "Statistik win rate & riwayat trade"),
    BotCommand("analyze", "Paksa jalankan analisis LLM sekarang"),
    BotCommand("pause", "Jeda pembukaan posisi baru"),
    BotCommand("resume", "Lanjutkan pembukaan posisi baru"),
    BotCommand("resetbreaker", "Reset halt / circuit breaker"),
    BotCommand("close", "Tutup posisi simbol tertentu (/close BTC)"),
    BotCommand("closeall", "Tutup semua posisi terbuka (konfirmasi)"),
]


def _esc(value: object) -> str:
    """Escape dynamic text for Telegram HTML parse mode."""
    return html.escape(str(value), quote=False)


def _format_price(price: float) -> str:
    if price >= 100:
        return f"${price:,.2f}"
    if price >= 1:
        return f"${price:,.4f}"
    return f"${price:,.5f}"


def _format_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        return f"{seconds / 60:.0f}m"
    if seconds < 86400:
        return f"{seconds / 3600:.1f}h"
    return f"{seconds / 86400:.1f}d"


class TelegramCommandHandler:
    """Handles two-way Telegram slash commands and inline menu buttons."""

    def __init__(
        self,
        trading_bot: TradingBot,
        bot_token: str,
        chat_id: str,
    ):
        self._trading_bot = trading_bot
        self._bot_token = bot_token
        self._chat_id = str(chat_id).strip()
        self._enabled = bool(bot_token and self._chat_id)
        self._app: Application | None = None

    @staticmethod
    def build_main_menu(is_paused: bool = False) -> InlineKeyboardMarkup:
        """Build the main inline button menu."""
        pause_btn = (
            InlineKeyboardButton("▶️ Resume", callback_data="cb:toggle_pause")
            if is_paused
            else InlineKeyboardButton("⏸️ Pause", callback_data="cb:toggle_pause")
        )
        keyboard = [
            [
                InlineKeyboardButton("📊 Status", callback_data="cb:status"),
                InlineKeyboardButton("💼 Positions", callback_data="cb:positions"),
            ],
            [
                InlineKeyboardButton("📈 Market", callback_data="cb:market"),
                InlineKeyboardButton("🧠 Last LLM", callback_data="cb:last"),
            ],
            [
                InlineKeyboardButton("💰 PnL & History", callback_data="cb:pnl"),
                InlineKeyboardButton("⚡ Analyze Now", callback_data="cb:analyze"),
            ],
            [
                pause_btn,
                InlineKeyboardButton("❓ Help", callback_data="cb:help"),
            ],
        ]
        return InlineKeyboardMarkup(keyboard)

    def _is_authorized(self, update: Update) -> bool:
        """Restrict interaction strictly to the configured TELEGRAM_CHAT_ID."""
        chat = update.effective_chat
        if chat is None:
            return False
        if str(chat.id) != self._chat_id:
            log.warning("telegram_unauthorized_access", chat_id=str(chat.id))
            return False
        return True

    def _build_application(self) -> Application:
        app = Application.builder().token(self._bot_token).build()
        command_map = {
            "start": self._cmd_help,
            "menu": self._cmd_help,
            "help": self._cmd_help,
            "status": self._cmd_status,
            "positions": self._cmd_positions,
            "market": self._cmd_market,
            "last": self._cmd_last,
            "pnl": self._cmd_pnl,
            "history": self._cmd_pnl,
            "analyze": self._cmd_analyze,
            "pause": self._cmd_pause,
            "resume": self._cmd_resume,
            "resetbreaker": self._cmd_resetbreaker,
            "close": self._cmd_close,
            "closeall": self._cmd_closeall,
        }
        for name, handler in command_map.items():
            app.add_handler(CommandHandler(name, handler))
        app.add_handler(CallbackQueryHandler(self._handle_callback))
        return app

    async def start(self) -> None:
        """Initialize and start non-blocking Telegram polling."""
        if not self._enabled:
            log.debug("telegram_commands_disabled")
            return
        try:
            self._app = self._build_application()
            await self._app.initialize()
            try:
                await self._app.bot.set_my_commands(_TELEGRAM_COMMANDS)
            except Exception as cmd_err:
                log.warning("telegram_set_commands_failed", error=str(cmd_err))
            await self._app.start()
            if self._app.updater is not None:
                await self._app.updater.start_polling(drop_pending_updates=True)
            log.info("telegram_commands_started")
        except Exception as e:
            log.error("telegram_commands_start_failed", error=str(e))
            self._app = None

    async def stop(self) -> None:
        """Stop Telegram polling cleanly."""
        if self._app is None:
            return
        try:
            if self._app.updater is not None and self._app.updater.running:
                await self._app.updater.stop()
            if self._app.running:
                await self._app.stop()
            await self._app.shutdown()
            log.info("telegram_commands_stopped")
        except Exception as e:
            log.warning("telegram_commands_stop_failed", error=str(e))
        finally:
            self._app = None

    # --- Reply helpers ---

    async def _reply(
        self,
        update: Update,
        text: str,
        reply_markup: InlineKeyboardMarkup | None = None,
        edit: bool = False,
    ) -> None:
        if edit and update.callback_query is not None:
            try:
                await update.callback_query.edit_message_text(
                    text=text,
                    parse_mode=ParseMode.HTML,
                    reply_markup=reply_markup,
                )
            except BadRequest as e:
                if "Message is not modified" not in str(e):
                    log.warning("telegram_edit_failed", error=str(e))
        elif update.effective_message is not None:
            await update.effective_message.reply_text(
                text=text,
                parse_mode=ParseMode.HTML,
                reply_markup=reply_markup,
            )

    # --- Formatters ---

    def _format_help_text(self) -> str:
        return (
            "🤖 <b>PANDUAN &amp; MENU BOT TRADING</b>\n\n"
            "<b>Monitoring:</b>\n"
            "• /status — Kondisi bot, equity, breaker &amp; budget LLM\n"
            "• /positions — Daftar posisi terbuka saat ini\n"
            "• /market — Harga live &amp; perubahan 15m watchlist\n"
            "• /last — Hasil &amp; alasan analisis LLM terakhir\n"
            "• /pnl atau /history — Statistik win rate &amp; 5 trade terakhir\n\n"
            "<b>Kontrol Bot:</b>\n"
            "• /analyze — Paksa analisis LLM pada tick berikutnya\n"
            "• /pause — Jeda entry baru (SL/TP tetap dijaga)\n"
            "• /resume — Aktifkan kembali entry baru\n"
            "• /resetbreaker — Reset halt / circuit breaker\n"
            "• /close <code>BTC</code> — Tutup posisi tertentu (pakai konfirmasi)\n"
            "• /closeall — Tutup semua posisi (pakai konfirmasi)\n"
            "• /menu atau /help — Tampilkan menu tombol ini"
        )

    async def _format_status_text(self) -> str:
        bot = self._trading_bot
        balance = await bot.market.fetch_balance()
        unrealized = bot.position_manager.total_unrealized_pnl
        equity = balance.get("total", 0) + unrealized
        pos_count = bot.position_manager.position_count

        state_label = "⏸️ PAUSED" if bot.is_paused else "🟢 AKTIF"
        halted = bot.circuit_breakers.is_trading_halted
        breaker_label = "🚨 HALTED" if halted else "✅ Normal"

        has_pos = bot.position_manager.has_positions
        next_call = bot.scheduler.get_next_call_in(
            has_open_position=has_pos,
            budget_ok=bot.cost_tracker.can_afford_call(),
        )
        next_str = "Segera" if next_call <= 0 else _format_duration(next_call)

        cost = bot.cost_tracker.get_summary()
        return (
            "📊 <b>STATUS BOT</b>\n\n"
            f"Mode: <code>{_esc(bot.settings.bot_mode)}</code> | Status: {state_label}\n"
            f"Exchange: <code>{_esc(bot.settings.exchange.name)}</code> | "
            f"Model: <code>{_esc(bot.settings.llm.model)}</code>\n"
            f"Equity: <code>${equity:,.2f}</code> (Unrealized: <code>${unrealized:+,.2f}</code>)\n"
            f"Open Positions: <b>{pos_count}</b>\n"
            f"Circuit Breaker: {breaker_label}\n"
            f"Analisis LLM Berikutnya: <code>{next_str}</code>\n"
            f"LLM Hari Ini: {cost.get('calls_today', 0)} calls "
            f"(<code>${cost.get('today_spend', 0):.4f}</code> / "
            f"<code>${bot.cost_tracker.daily_budget:.2f}</code>)"
        )

    def _format_positions_text(self) -> str:
        positions = self._trading_bot.position_manager.open_positions
        if not positions:
            return "💼 <b>POSISI TERBUKA</b>\n\nTidak ada posisi terbuka saat ini."

        lines = ["💼 <b>POSISI TERBUKA</b>\n"]
        for p in positions:
            emoji = "🟢" if p.side == "long" else "🔴"
            mark = p.mark_price or p.entry_price
            sl_str = _format_price(p.stop_loss) if p.stop_loss else "-"
            tp_str = _format_price(p.take_profit) if p.take_profit else "-"
            lines.append(
                f"{emoji} <b>{_esc(p.symbol)}</b> ({_esc(p.side.upper())} {p.leverage}x)\n"
                f"   Entry: <code>{_format_price(p.entry_price)}</code> → "
                f"Mark: <code>{_format_price(mark)}</code>\n"
                f"   PnL: <code>${p.unrealized_pnl:+,.2f}</code> ({p.pnl_pct:+.2f}%)\n"
                f"   SL: <code>{sl_str}</code> | TP: <code>{tp_str}</code> | Dur: {p.duration_str}"
            )
        return "\n".join(lines)

    def _format_market_text(self) -> str:
        bot = self._trading_bot
        symbols = getattr(bot, "_symbols", [])
        if not symbols:
            return "📈 <b>MARKET WATCHLIST</b>\n\nBelum ada simbol tervalidasi."

        lines = ["📈 <b>MARKET WATCHLIST (Live WS)</b>\n"]
        for sym in symbols:
            state = bot.websocket.get_price_state(sym)
            short = sym.split("/")[0]
            if state and state.current_price > 0:
                chg = state.change_15m_pct
                arrow = "🟢" if chg > 0 else ("🔴" if chg < 0 else "⚪")
                lines.append(
                    f"{arrow} <b>{_esc(short)}</b>: "
                    f"<code>{_format_price(state.current_price)}</code> "
                    f"(15m: <code>{chg:+.2f}%</code>)"
                )
            else:
                lines.append(f"⚪ <b>{_esc(short)}</b>: <code>menunggu tick...</code>")
        return "\n".join(lines)

    def _format_last_analysis_text(self) -> str:
        last = self._trading_bot.last_analysis
        if not last:
            return "🧠 <b>ANALISIS LLM TERAKHIR</b>\n\nBelum ada analisis LLM yang selesai di sesi ini."

        ts_str = datetime.fromtimestamp(last["timestamp"], tz=timezone.utc).strftime(
            "%Y-%m-%d %H:%M UTC"
        )
        factors = "\n".join(f"  • {_esc(f)}" for f in last.get("key_factors", []))
        actions = last.get("actions") or []
        if actions:
            act_lines = "\n".join(
                f"  • <code>{_esc(a['action'])}</code> {_esc(a['symbol'])}: {_esc(a['reasoning'][:120])}"
                for a in actions
            )
        else:
            act_lines = "  • <code>hold</code> (tidak ada aksi)"

        risk_notes = last.get("risk_notes") or "-"
        return (
            "🧠 <b>ANALISIS LLM TERAKHIR</b>\n"
            f"Waktu: <code>{ts_str}</code> ({last.get('elapsed_ms', 0)} ms)\n\n"
            f"Trend: <b>{_esc(last.get('trend', '-'))}</b> | "
            f"Regime: <code>{_esc(last.get('regime', '-'))}</code> | "
            f"Confidence: <code>{last.get('confidence', 0):.0%}</code>\n"
            f"Next check: <code>{last.get('next_check_minutes', 30)}m</code>\n\n"
            f"<b>Key Factors:</b>\n{factors}\n\n"
            f"<b>Actions:</b>\n{act_lines}\n\n"
            f"<b>Notes:</b> <i>{_esc(str(risk_notes)[:250])}</i>"
        )

    async def _format_pnl_text(self) -> str:
        db = self._trading_bot.db
        stats = await db.get_trade_stats()
        recent = await db.get_recent_trades(5)

        total = stats.get("total_trades", 0)
        wins = stats.get("wins", 0)
        losses = stats.get("losses", 0)
        win_rate = (wins / total * 100) if total > 0 else 0.0
        total_pnl = stats.get("total_pnl", 0.0)
        total_fees = stats.get("total_fees", 0.0)

        lines = [
            "💰 <b>PNL &amp; RIWAYAT TRADE</b>\n",
            f"Total Trades: <b>{total}</b> (W:{wins} / L:{losses} | WR: {win_rate:.1f}%)",
            f"Total Net PnL: <code>${total_pnl:+,.2f}</code> | Fees: <code>${total_fees:,.2f}</code>\n",
        ]
        if recent:
            lines.append("<b>5 Trade Terakhir:</b>")
            for t in recent:
                pnl = float(t.get("pnl") or 0)
                emoji = "✅" if pnl > 0 else "❌"
                lines.append(
                    f"{emoji} {_esc(t.get('symbol', '?'))} "
                    f"{_esc(str(t.get('side', '?')).upper())} "
                    f"<code>${pnl:+,.2f}</code> ({float(t.get('pnl_pct') or 0):+.1f}%)"
                )
        else:
            lines.append("<i>Belum ada riwayat trade yang ditutup.</i>")
        return "\n".join(lines)

    # --- Command handlers ---

    async def _cmd_help(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            return
        await self._reply(
            update,
            self._format_help_text(),
            reply_markup=self.build_main_menu(self._trading_bot.is_paused),
        )

    async def _cmd_status(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            return
        text = await self._format_status_text()
        await self._reply(
            update, text, reply_markup=self.build_main_menu(self._trading_bot.is_paused)
        )

    async def _cmd_positions(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            return
        await self._reply(
            update,
            self._format_positions_text(),
            reply_markup=self.build_main_menu(self._trading_bot.is_paused),
        )

    async def _cmd_market(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            return
        await self._reply(
            update,
            self._format_market_text(),
            reply_markup=self.build_main_menu(self._trading_bot.is_paused),
        )

    async def _cmd_last(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            return
        await self._reply(
            update,
            self._format_last_analysis_text(),
            reply_markup=self.build_main_menu(self._trading_bot.is_paused),
        )

    async def _cmd_pnl(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            return
        text = await self._format_pnl_text()
        await self._reply(
            update, text, reply_markup=self.build_main_menu(self._trading_bot.is_paused)
        )

    async def _cmd_analyze(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            return
        msg = self._trigger_analyze_message()
        await self._reply(
            update, msg, reply_markup=self.build_main_menu(self._trading_bot.is_paused)
        )

    def _trigger_analyze_message(self) -> str:
        bot = self._trading_bot
        bot.trigger_manual_analysis()
        notes = []
        if bot.is_paused:
            notes.append("Bot sedang PAUSED (jalankan /resume agar analisis berjalan).")
        if bot.circuit_breakers.is_trading_halted:
            notes.append("Circuit breaker sedang HALTED (jalankan /resetbreaker jika aman).")
        elapsed = bot.scheduler.seconds_since_last_call
        if elapsed < bot.scheduler.min_interval:
            wait = int(bot.scheduler.min_interval - elapsed)
            notes.append(f"Cooldown min_interval aktif (~{wait}s lagi).")
        extra = ("\n⚠️ " + " ".join(notes)) if notes else ""
        return f"⚡ <b>Analisis LLM dijadwalkan</b> pada tick berikutnya.{extra}"

    async def _cmd_pause(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            return
        self._trading_bot.set_paused(True)
        await self._reply(
            update,
            "⏸️ <b>Bot di-PAUSE.</b> Entry baru dihentikan sementara (SL/TP tetap dipantau).",
            reply_markup=self.build_main_menu(True),
        )

    async def _cmd_resume(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            return
        self._trading_bot.set_paused(False)
        await self._reply(
            update,
            "▶️ <b>Bot di-RESUME.</b> Analisis &amp; entry baru aktif kembali.",
            reply_markup=self.build_main_menu(False),
        )

    async def _cmd_resetbreaker(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            return
        self._trading_bot.reset_breakers()
        await self._reply(
            update,
            "✅ <b>Circuit breaker &amp; counter error LLM sudah di-reset.</b>",
            reply_markup=self.build_main_menu(self._trading_bot.is_paused),
        )

    async def _cmd_close(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            return
        args = context.args or []
        if not args:
            await self._reply(
                update,
                "ℹ️ Gunakan format: <code>/close BTC</code> atau <code>/close BTC/USDT:USDT</code>",
            )
            return

        query = args[0].strip().upper()
        matched = self._resolve_open_symbol(query)
        if not matched:
            await self._reply(
                update,
                f"⚠️ Tidak ada posisi terbuka yang cocok dengan <code>{_esc(query)}</code>.",
            )
            return

        kb = InlineKeyboardMarkup([
            [
                InlineKeyboardButton(
                    f"✅ Ya, Tutup {matched.split('/')[0]}",
                    callback_data=f"cb:confirm_close:{matched}",
                ),
                InlineKeyboardButton("❌ Batal", callback_data="cb:cancel"),
            ]
        ])
        await self._reply(
            update,
            f"⚠️ Konfirmasi tutup posisi <b>{_esc(matched)}</b> sekarang?",
            reply_markup=kb,
        )

    async def _cmd_closeall(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            return
        count = self._trading_bot.position_manager.position_count
        if count == 0:
            await self._reply(update, "ℹ️ Tidak ada posisi terbuka untuk ditutup.")
            return

        kb = InlineKeyboardMarkup([
            [
                InlineKeyboardButton(
                    f"🚨 Ya, Tutup SEMUA ({count})",
                    callback_data="cb:confirm_closeall",
                ),
                InlineKeyboardButton("❌ Batal", callback_data="cb:cancel"),
            ]
        ])
        await self._reply(
            update,
            f"⚠️ Konfirmasi tutup <b>SEMUA ({count}) posisi terbuka</b> sekarang?",
            reply_markup=kb,
        )

    def _resolve_open_symbol(self, query: str) -> str | None:
        for pos in self._trading_bot.position_manager.open_positions:
            sym_upper = pos.symbol.upper()
            base = sym_upper.split("/")[0]
            if query == sym_upper or query == base:
                return pos.symbol
        return None

    # --- Callback query handler ---

    async def _handle_callback(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        if not self._is_authorized(update):
            return
        query = update.callback_query
        if query is None:
            return
        await query.answer()

        data = query.data or ""
        bot = self._trading_bot
        menu = self.build_main_menu(bot.is_paused)

        if data == "cb:help":
            await self._reply(update, self._format_help_text(), reply_markup=menu, edit=True)
        elif data == "cb:status":
            text = await self._format_status_text()
            await self._reply(update, text, reply_markup=menu, edit=True)
        elif data == "cb:positions":
            await self._reply(update, self._format_positions_text(), reply_markup=menu, edit=True)
        elif data == "cb:market":
            await self._reply(update, self._format_market_text(), reply_markup=menu, edit=True)
        elif data == "cb:last":
            await self._reply(
                update, self._format_last_analysis_text(), reply_markup=menu, edit=True
            )
        elif data == "cb:pnl":
            text = await self._format_pnl_text()
            await self._reply(update, text, reply_markup=menu, edit=True)
        elif data == "cb:analyze":
            await self._reply(
                update, self._trigger_analyze_message(), reply_markup=menu, edit=True
            )
        elif data == "cb:toggle_pause":
            new_state = not bot.is_paused
            bot.set_paused(new_state)
            msg = (
                "⏸️ <b>Bot di-PAUSE.</b> Entry baru dihentikan sementara (SL/TP tetap dipantau)."
                if new_state
                else "▶️ <b>Bot di-RESUME.</b> Analisis &amp; entry baru aktif kembali."
            )
            await self._reply(
                update, msg, reply_markup=self.build_main_menu(new_state), edit=True
            )
        elif data.startswith("cb:confirm_close:"):
            symbol = data.split("cb:confirm_close:", 1)[1]
            trade = await bot.close_symbol_manual(symbol)
            if trade:
                pnl = float(trade.get("pnl", 0))
                text = (
                    f"✅ Posisi <b>{_esc(symbol)}</b> ditutup.\n"
                    f"PnL: <code>${pnl:+,.2f}</code> ({float(trade.get('pnl_pct', 0)):+.2f}%)"
                )
            else:
                text = f"⚠️ Posisi <b>{_esc(symbol)}</b> sudah tidak ada atau gagal ditutup."
            await self._reply(update, text, reply_markup=menu, edit=True)
        elif data == "cb:confirm_closeall":
            closed = await bot.close_all_manual()
            await self._reply(
                update,
                f"🚨 <b>{closed}</b> posisi terbuka telah ditutup.",
                reply_markup=menu,
                edit=True,
            )
        elif data == "cb:cancel":
            await self._reply(update, "❌ Aksi dibatalkan.", reply_markup=menu, edit=True)
