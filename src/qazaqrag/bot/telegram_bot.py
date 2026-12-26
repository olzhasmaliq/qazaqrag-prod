"""Thin aiogram 3 Telegram bot (webhook + long-polling) backed by the QazaqRAG FastAPI service."""

from __future__ import annotations

import asyncio
import html
import os

import httpx
from aiogram import Bot, Dispatcher, F, Router
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.filters import CommandStart
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message
from aiohttp import web

from qazaqrag.api.ratelimit import SlidingWindowRateLimiter
from qazaqrag.config import Settings, get_settings
from qazaqrag.schemas import AskResponse

START_MESSAGE = (
    "<b>QazaqRAG-Prod</b> — KZ / RU / EN Enterprise Hybrid RAG Demo\n\n"
    "🇰🇿 ҚР Еңбек кодексі, eGov.kz және Astana Hub нұсқаулықтары бойынша сұрақ қойыңыз.\n"
    "🇷🇺 Задайте вопрос по Трудовому кодексу РК, госуслугам eGov.kz и Astana Hub.\n"
    "🇬🇧 Ask about Kazakhstan Labor Code, eGov.kz services, or Astana Hub guides.\n\n"
    "<i>Disclaimer: Engineering demonstration over a frozen public-guide/synthetic "
    "benchmark corpus. Not legal or HR advice.</i>"
)

SAMPLE_QUESTIONS: dict[str, tuple[str, str]] = {
    "sample:kz": (
        "🇰🇿 Жыл сайынғы демалыс (ТК РК)",
        "ҚР Еңбек кодексі бойынша жыл сайынғы ақылы демалыс кемінде неше күн?",
    ),
    "sample:ru": (
        "🇷🇺 ЭЦП онлайн без ЦОН (eGov)",
        "Как получить или продлить ЭЦП онлайн по биометрии без визита в ЦОН?",
    ),
    "sample:en": (
        "🇬🇧 Astana Hub C3 Tech Visa",
        "How long is the Astana Hub C3 work visa valid for foreign IT specialists?",
    ),
}


def build_start_keyboard() -> InlineKeyboardMarkup:
    """Create 3 clickable trilingual sample-question buttons (1 KZ, 1 RU, 1 EN)."""
    rows = [
        [InlineKeyboardButton(text=label, callback_data=cb_key)]
        for cb_key, (label, _q) in SAMPLE_QUESTIONS.items()
    ]
    return InlineKeyboardMarkup(inline_keyboard=rows)


def format_ask_response_for_telegram(resp: AskResponse) -> str:
    """Format an AskResponse cleanly into Telegram HTML with verified citations and latency."""
    escaped_answer = html.escape(resp.answer)
    if resp.abstained:
        reason = html.escape(resp.abstention_reason or "below_tau_threshold")
        return (
            f"⚠️ <b>Abstained ({reason})</b>\n\n"
            f"{escaped_answer}\n\n"
            f"<code>lang={resp.detected_language} | score={resp.rerank_top_score:.2f} "
            f"&lt; tau={resp.abstention_tau:.2f} | {resp.total_latency_ms:.1f}ms</code>"
        )

    lines = [escaped_answer, "", "<b>Verified Citations:</b>"]
    for cit in resp.citations[:3]:
        ref = html.escape(cit.article_ref)
        quote = html.escape(cit.quote[:180])
        lines.append(f"• <b>{ref}</b>: <i>“{quote}”</i>")

    lines.append("")
    lines.append(
        f"<code>lang={resp.detected_language} | {resp.strategy} | "
        f"score={resp.rerank_top_score:.2f} | {resp.total_latency_ms:.1f}ms</code>"
    )
    return "\n".join(lines)


class TelegramRAGService:
    """Handles Telegram query forwarding with per-user sliding-window rate limiting."""

    def __init__(
        self,
        settings: Settings,
        http_client: httpx.AsyncClient | None = None,
        rate_limiter: SlidingWindowRateLimiter | None = None,
    ) -> None:
        self.settings = settings
        self._external_client = http_client
        self.limiter = rate_limiter or SlidingWindowRateLimiter(
            max_requests=settings.bot_rate_limit_per_min,
            window_seconds=60.0,
        )

    async def handle_user_query(self, user_id: int, query_text: str) -> str:
        """Rate-limit user, call FastAPI /ask, and return Telegram HTML message."""
        decision = self.limiter.check(f"tg:{user_id}")
        if not decision.allowed:
            wait_sec = max(1, int(decision.retry_after_seconds))
            return (
                f"⏳ Rate limit reached ({self.limiter.max_requests}/min). "
                f"Please wait {wait_sec}s before sending another question."
            )

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.settings.api_key:
            headers["Authorization"] = f"Bearer {self.settings.api_key}"

        payload = {
            "query": query_text.strip(),
            "strategy": "hybrid_rerank",
            "top_k": self.settings.final_top_k,
            "channel": "telegram",
        }
        url = f"{self.settings.api_base_url.rstrip('/')}/ask"

        try:
            if self._external_client is not None:
                resp = await self._external_client.post(url, json=payload, headers=headers)
            else:
                async with httpx.AsyncClient(timeout=30.0) as client:
                    resp = await client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            parsed = AskResponse.model_validate(resp.json())
            return format_ask_response_for_telegram(parsed)
        except Exception as exc:  # noqa: BLE001 — surface concise user-safe error
            return f"⚠️ Service temporarily unavailable ({type(exc).__name__}). Please try again."


def build_dispatcher(service: TelegramRAGService) -> Dispatcher:
    """Wire aiogram 3 Router & handlers for /start, sample buttons, and free-text queries."""
    router = Router(name="qazaqrag_bot")

    @router.message(CommandStart())
    async def cmd_start(message: Message) -> None:
        await message.answer(START_MESSAGE, reply_markup=build_start_keyboard())

    @router.callback_query(F.data.startswith("sample:"))
    async def on_sample_click(callback: CallbackQuery) -> None:
        cb_key = callback.data or ""
        entry = SAMPLE_QUESTIONS.get(cb_key)
        await callback.answer()
        if not entry or callback.message is None:
            return
        _label, sample_query = entry
        uid = callback.from_user.id if callback.from_user else 0
        reply = await service.handle_user_query(uid, sample_query)
        await callback.message.answer(reply)

    @router.message(F.text)
    async def on_text(message: Message) -> None:
        if not message.text or message.text.startswith("/"):
            return
        uid = message.from_user.id if message.from_user else 0
        reply = await service.handle_user_query(uid, message.text)
        await message.answer(reply)

    dp = Dispatcher()
    dp.include_router(router)
    return dp


async def _run_polling(bot: Bot, dp: Dispatcher) -> None:
    await bot.delete_webhook(drop_pending_updates=True)
    await dp.start_polling(bot)


async def _run_webhook(bot: Bot, dp: Dispatcher, settings: Settings) -> None:
    from aiogram.webhook.aiohttp_server import SimpleRequestHandler, setup_application

    webhook_url = settings.telegram_webhook_url
    assert webhook_url is not None
    webhook_path = "/telegram/webhook"
    await bot.set_webhook(
        url=f"{webhook_url.rstrip('/')}{webhook_path}",
        secret_token=settings.telegram_webhook_secret,
    )

    web_app = web.Application()
    handler = SimpleRequestHandler(
        dispatcher=dp,
        bot=bot,
        secret_token=settings.telegram_webhook_secret,
    )
    handler.register(web_app, path=webhook_path)
    setup_application(web_app, dp, bot=bot)

    port = int(os.environ.get("PORT", "8081"))
    runner = web.AppRunner(web_app)
    await runner.setup()
    site = web.TCPSite(runner, host="0.0.0.0", port=port)
    await site.start()
    try:
        await asyncio.Event().wait()
    finally:
        await runner.cleanup()


def main() -> None:
    """CLI entrypoint (`qazaqrag-bot`) supporting webhook (cloud) and polling (local) modes."""
    settings = get_settings()
    if not settings.telegram_bot_token:
        raise SystemExit("TELEGRAM_BOT_TOKEN environment variable is required to run the bot.")
    bot = Bot(
        token=settings.telegram_bot_token,
        default=DefaultBotProperties(parse_mode=ParseMode.HTML),
    )
    service = TelegramRAGService(settings=settings)
    dp = build_dispatcher(service)
    if settings.telegram_webhook_url:
        asyncio.run(_run_webhook(bot, dp, settings))
    else:
        asyncio.run(_run_polling(bot, dp))


if __name__ == "__main__":
    main()
