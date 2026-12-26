"""Thin aiogram 3 Telegram bot supporting webhook and long-polling modes."""

from qazaqrag.bot.telegram_bot import (
    SAMPLE_QUESTIONS,
    START_MESSAGE,
    TelegramRAGService,
    build_dispatcher,
    build_start_keyboard,
    format_ask_response_for_telegram,
)

__all__ = [
    "SAMPLE_QUESTIONS",
    "START_MESSAGE",
    "TelegramRAGService",
    "build_dispatcher",
    "build_start_keyboard",
    "format_ask_response_for_telegram",
]
