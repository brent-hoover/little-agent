"""CLI entry point: an async REPL that drives the agent loop."""

from __future__ import annotations

import asyncio

from dotenv import load_dotenv

from .agent import run


async def _repl() -> None:
    print("little-agent (local qwen via Ollama). Ctrl-D or 'exit' to quit.\n")
    messages = None
    while True:
        try:
            user_input = (await asyncio.to_thread(input, "you> ")).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if user_input in {"exit", "quit"}:
            break
        if not user_input:
            continue
        messages = await run(user_input, messages)


def main() -> None:
    load_dotenv()
    asyncio.run(_repl())


if __name__ == "__main__":
    main()
