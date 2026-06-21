"""Escalation advisor: consult a more capable model (Claude Opus) via the Anthropic SDK.

The main agent loop runs on a local model (Ollama via the OpenAI SDK). This module
is the one place that talks to Claude — exposed to the agent as the `ask_advisor`
tool so the local model can escalate hard problems.
"""

from __future__ import annotations

import os
from typing import Any

import anthropic

ADVISOR_SYSTEM = (
    "You are a senior technical advisor consulted by a smaller local model that is "
    "stuck or unsure. Give a direct, correct, complete answer it can act on. Reason "
    "carefully, state any assumptions, and be concrete."
)


async def ask_advisor(question: str, context: str = "") -> dict[str, Any]:
    """Escalate a hard question to a more capable model (Claude Opus)."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return {"error": "ANTHROPIC_API_KEY is not set"}

    client = anthropic.AsyncAnthropic()
    model = os.environ.get("ADVISOR_MODEL", "claude-opus-4-8")

    user_content = question if not context else f"{question}\n\n<context>\n{context}\n</context>"

    # Stream + get_final_message keeps us safe at high max_tokens with adaptive thinking.
    async with client.messages.stream(
        model=model,
        max_tokens=16000,
        thinking={"type": "adaptive"},
        system=[
            {
                "type": "text",
                "text": ADVISOR_SYSTEM,
                # Caches the system prompt once it crosses the model's minimum
                # cacheable prefix; a no-op below that, harmless either way.
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[{"role": "user", "content": user_content}],
    ) as stream:
        message = await stream.get_final_message()

    answer = "".join(b.text for b in message.content if b.type == "text")
    return {"model": model, "answer": answer}
