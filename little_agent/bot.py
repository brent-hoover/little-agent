"""Telegram front-end for the little agent.

Each chat gets its own conversation history (kept in ``context.chat_data``), so
the agent loop in :mod:`little_agent.agent` runs per user turn just like the CLI
REPL does, but reads from and replies to Telegram instead of the console.
"""

from __future__ import annotations

import asyncio
import datetime
import logging
import os
import zoneinfo
from typing import Any

from dotenv import load_dotenv
from tzlocal import get_localzone
from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import (
    Application,
    ApplicationBuilder,
    CommandHandler,
    ContextTypes,
    JobQueue,
    MessageHandler,
    filters,
)

from . import schedules
from .agent import run

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)

# Timezone for scheduled prompts: SCHEDULE_TZ (IANA name) if set, else the
# host's local zone. Schedule times entered by users are interpreted in it.
_tz_name = os.environ.get("SCHEDULE_TZ")
TZ = zoneinfo.ZoneInfo(_tz_name) if _tz_name else get_localzone()
TZ_LABEL = TZ.key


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
        text=(
            "little-agent ready. Send me a message.\n\n"
            f"/schedule HH:MM <prompt> — run a prompt daily ({TZ_LABEL})\n"
            "/jobs — list this chat's scheduled prompts\n"
            "/unschedule <id> — cancel one"
        ),
    )


async def _scheduled_turn(context: ContextTypes.DEFAULT_TYPE) -> None:
    """Run a one-shot agent turn for a scheduled prompt and deliver the result."""
    job = context.job
    # Fresh history per run (messages=[]) so scheduled prompts don't share or
    # clobber the interactive conversation's persisted history file.
    messages = await run(job.data["prompt"], [], verbose=False)
    await context.bot.send_message(chat_id=job.chat_id, text=_final_reply(messages))


# Unicode colon look-alikes that mobile keyboards/autocorrect substitute for ":".
_COLONS = str.maketrans({"：": ":", "∶": ":"})


def _parse_time(text: str) -> datetime.time:
    """Parse 24h ``HH:MM`` into a ``TZ``-aware time, raising ValueError if invalid."""
    hh, mm = (int(p) for p in text.strip().translate(_COLONS).split(":", 1))
    return datetime.time(hh, mm, tzinfo=TZ)


def _register(job_queue: JobQueue, chat_id: int, schedule_id: int, time: str, prompt: str) -> None:
    """Register one daily job. The job name embeds the persistent schedule id."""
    job_queue.run_daily(
        _scheduled_turn,
        time=_parse_time(time),
        chat_id=chat_id,
        name=f"{chat_id}:{schedule_id}",
        data={"time": time, "prompt": prompt},
    )


async def schedule(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/schedule HH:MM <prompt> — persist and register a daily agent run."""
    chat_id = update.effective_chat.id
    if len(context.args) < 2:
        await update.effective_message.reply_text("usage: /schedule HH:MM <prompt>")
        return
    time = context.args[0]
    try:
        _parse_time(time)
    except ValueError:
        await update.effective_message.reply_text("bad time — use 24h HH:MM, e.g. 09:00")
        return

    prompt = " ".join(context.args[1:])
    schedule_id = await asyncio.to_thread(schedules.add, chat_id, time, prompt)
    _register(context.job_queue, chat_id, schedule_id, time, prompt)
    await update.effective_message.reply_text(
        f"scheduled #{schedule_id} daily at {time} {TZ_LABEL}: {prompt}"
    )


async def jobs(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/jobs — list scheduled prompts for this chat."""
    chat_id = update.effective_chat.id
    rows = await asyncio.to_thread(schedules.for_chat, chat_id)
    if not rows:
        await update.effective_message.reply_text("no scheduled prompts.")
        return
    lines = [f"#{r['id']} @ {r['time']} {TZ_LABEL} — {r['prompt']}" for r in rows]
    await update.effective_message.reply_text("\n".join(lines))


async def unschedule(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """/unschedule <id> — delete a scheduled prompt and stop its job."""
    chat_id = update.effective_chat.id
    try:
        schedule_id = int(context.args[0])
    except (IndexError, ValueError):
        await update.effective_message.reply_text("usage: /unschedule <id>")
        return

    removed = await asyncio.to_thread(schedules.remove, chat_id, schedule_id)
    for job in context.job_queue.get_jobs_by_name(f"{chat_id}:{schedule_id}"):
        job.schedule_removal()
    await update.effective_message.reply_text(
        f"cancelled #{schedule_id}." if removed else f"no scheduled prompt #{schedule_id}."
    )


async def _restore_jobs(application: Application) -> None:
    """On startup, re-register a job for every persisted schedule."""
    rows = await asyncio.to_thread(schedules.all_schedules)
    for r in rows:
        _register(application.job_queue, r["chat_id"], r["id"], r["time"], r["prompt"])
    if rows:
        logging.info("restored %d scheduled prompt(s)", len(rows))


async def agent(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Drive one agent turn for this chat and reply with the final answer."""
    await context.bot.send_chat_action(
        chat_id=update.effective_chat.id, action=ChatAction.TYPING
    )

    messages = context.chat_data.get("messages")
    messages = await run(update.effective_message.text, messages, verbose=False)
    context.chat_data["messages"] = messages

    await context.bot.send_message(
        chat_id=update.effective_chat.id, text=_final_reply(messages)
    )


def main() -> None:
    load_dotenv()
    token = os.environ["TELEGRAM_BOT_TOKEN"]

    application = ApplicationBuilder().token(token).post_init(_restore_jobs).build()
    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("schedule", schedule))
    application.add_handler(CommandHandler("jobs", jobs))
    application.add_handler(CommandHandler("unschedule", unschedule))
    application.add_handler(MessageHandler(filters.TEXT & (~filters.COMMAND), agent))
    application.run_polling()


if __name__ == "__main__":
    main()
