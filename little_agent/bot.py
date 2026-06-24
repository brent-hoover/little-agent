"""Telegram front-end for the little agent.

Each chat gets its own conversation history (kept in ``context.chat_data``), so
the agent loop in :mod:`little_agent.agent` runs per user turn just like the CLI
REPL does, but reads from and replies to Telegram instead of the console.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from dotenv import load_dotenv
from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from .agent import run

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)


def _final_reply(messages: list[dict[str, Any]]) -> str:
    """Pull the last assistant text out of the agent's message history."""
    for msg in reversed(messages):
        if msg.get("role") == "assistant" and msg.get("content"):
            return msg["content"]
    return "[no response from agent]"


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    context.chat_data.pop("messages", None)
    await context.bot.send_message(
        chat_id=update.effective_chat.id,
        text="little-agent ready. Send me a message.",
    )


async def agent(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Drive one agent turn for this chat and reply with the final answer."""
    await context.bot.send_chat_action(
        chat_id=update.effective_chat.id, action=ChatAction.TYPING
    )

    messages = context.chat_data.get("messages")
    messages = await run(update.message.text, messages, verbose=False)
    context.chat_data["messages"] = messages

    await context.bot.send_message(
        chat_id=update.effective_chat.id, text=_final_reply(messages)
    )


def main() -> None:
    load_dotenv()
    token = os.environ["TELEGRAM_BOT_TOKEN"]

    application = ApplicationBuilder().token(token).build()
    application.add_handler(CommandHandler("start", start))
    application.add_handler(MessageHandler(filters.TEXT & (~filters.COMMAND), agent))
    application.run_polling()


if __name__ == "__main__":
    main()
