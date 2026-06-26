"""SQLite-backed storage for the Telegram bot's scheduled prompts.

PTB's :class:`~telegram.ext.JobQueue` keeps its jobs in memory, so they are lost
on restart. Rather than wire a persistent APScheduler jobstore (which would
pickle the PTB-wrapped callback and bound application state — fragile across
restarts and library versions), we persist the *specs* here and re-register the
jobs on startup. A row's primary key is the user-facing schedule id.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from sqlalchemy import (
    Column,
    Integer,
    MetaData,
    String,
    Table,
    create_engine,
    delete,
    insert,
    select,
)

DB_PATH = Path(os.environ.get("SCHEDULE_DB", "schedules.db"))

_metadata = MetaData()
schedules = Table(
    "schedules",
    _metadata,
    Column("id", Integer, primary_key=True),
    Column("chat_id", Integer, nullable=False, index=True),
    Column("time", String, nullable=False),  # "HH:MM" in the bot's SCHEDULE_TZ
    Column("prompt", String, nullable=False),
)

_engine = create_engine(f"sqlite:///{DB_PATH}", future=True)
_metadata.create_all(_engine)


def add(chat_id: int, time: str, prompt: str) -> int:
    """Insert a schedule and return its id."""
    with _engine.begin() as conn:
        result = conn.execute(
            insert(schedules).values(chat_id=chat_id, time=time, prompt=prompt)
        )
        return result.inserted_primary_key[0]


def remove(chat_id: int, schedule_id: int) -> bool:
    """Delete a schedule owned by ``chat_id``; True if a row was removed."""
    with _engine.begin() as conn:
        result = conn.execute(
            delete(schedules).where(
                schedules.c.id == schedule_id, schedules.c.chat_id == chat_id
            )
        )
        return result.rowcount > 0


def for_chat(chat_id: int) -> list[dict[str, Any]]:
    """All schedules for one chat, ordered by id."""
    with _engine.begin() as conn:
        rows = conn.execute(
            select(schedules)
            .where(schedules.c.chat_id == chat_id)
            .order_by(schedules.c.id)
        )
        return [row._asdict() for row in rows]


def all_schedules() -> list[dict[str, Any]]:
    """Every schedule across all chats — used to rehydrate jobs on startup."""
    with _engine.begin() as conn:
        rows = conn.execute(select(schedules).order_by(schedules.c.id))
        return [row._asdict() for row in rows]
