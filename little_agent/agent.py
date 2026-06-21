"""A minimal async tool-calling agent loop using the OpenAI SDK against a local model."""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any

from openai import AsyncOpenAI

from .tools import REGISTRY, TOOL_SCHEMAS

SYSTEM_PROMPT = (
    "You are a helpful assistant with access to tools: get_weather, read_files, "
    "write_files, fetch_web, and ask_advisor. Call them when they help answer the "
    "user, then give a clear final answer based on the results."
)

MAX_STEPS = 10


def make_client() -> AsyncOpenAI:
    """OpenAI SDK client pointed at local Ollama by default."""
    return AsyncOpenAI(
        base_url=os.environ.get("OPENAI_BASE_URL", "http://localhost:11434/v1"),
        api_key=os.environ.get("OPENAI_API_KEY", "ollama"),
    )


async def _run_tool(name: str, arguments: str) -> str:
    """Dispatch a single tool call; tool failures are surfaced to the model.

    Async tools are awaited directly; sync tools run in a thread so they never
    block the event loop.
    """
    func = REGISTRY.get(name)
    if func is None:
        return json.dumps({"error": f"unknown tool: {name}"})
    try:
        args = json.loads(arguments or "{}")
        if asyncio.iscoroutinefunction(func):
            result = await func(**args)
        else:
            result = await asyncio.to_thread(func, **args)
    except Exception as e:  # boundary: report failure back to the model, don't crash the loop
        return json.dumps({"error": f"{type(e).__name__}: {e}"})
    return json.dumps(result, default=str)


async def run(
    user_input: str,
    messages: list[dict[str, Any]] | None = None,
    *,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Run the agent loop for one user turn, returning the full message history."""
    client = make_client()
    model = os.environ.get("AGENT_MODEL", "qwen2.5:7b")

    if messages is None:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.append({"role": "user", "content": user_input})

    for _ in range(MAX_STEPS):
        response = await client.chat.completions.create(
            model=model,
            messages=messages,
            tools=TOOL_SCHEMAS,
            tool_choice="auto",
        )
        msg = response.choices[0].message
        messages.append(msg.model_dump(exclude_none=True))

        if not msg.tool_calls:
            if verbose and msg.content:
                print(f"\n{msg.content}")
            return messages

        if verbose:
            for call in msg.tool_calls:
                print(f"  → {call.function.name}({call.function.arguments})")

        # Run all tool calls in this turn concurrently.
        results = await asyncio.gather(
            *(_run_tool(c.function.name, c.function.arguments) for c in msg.tool_calls)
        )
        for call, result in zip(msg.tool_calls, results):
            if verbose:
                print(f"  ← {result[:300]}")
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": result,
                }
            )

    print("\n[reached max steps]")
    return messages
