# little-agent

A minimal tool-calling agent loop. Uses the **OpenAI Python SDK** pointed at a
**local Qwen model on Ollama** (`http://localhost:11434/v1`), so no hosted API is
involved for inference.

## Tools

| Tool          | What it does                                          | Needs            |
|---------------|-------------------------------------------------------|------------------|
| `get_weather` | Current weather for a place name (Open-Meteo)         | — (keyless)      |
| `read_files`  | Read one or more text files                           | —                |
| `write_files` | Write one or more `{path, content}` files             | —                |
| `fetch_web`   | Web search via the You.com Search API                 | `YDC_API_KEY`    |
| `ask_advisor` | Escalate hard problems to Claude Opus (Anthropic SDK) | `ANTHROPIC_API_KEY` |

## Setup

```bash
uv sync
cp .env.example .env   # then fill in YDC_API_KEY for fetch_web
```

Requires Ollama running with the model pulled:

```bash
ollama pull qwen2.5:7b
```

## Run

```bash
uv run little-agent
```

```
you> what's the weather in Paris right now?
```

## Telegram

A Telegram front-end runs the same agent loop, replying in chat instead of the
console. Get a bot token from [@BotFather](https://t.me/BotFather), set
`TELEGRAM_BOT_TOKEN` in `.env`, then:

```bash
uv run little-agent-bot
```

In the chat, `/start` for help. Commands:

- `/schedule HH:MM <prompt>` — run a prompt automatically every day at that time
- `/jobs` — list this chat's scheduled prompts
- `/unschedule <id>` — cancel one

Times are interpreted in `SCHEDULE_TZ` (an IANA name like `America/Los_Angeles`),
defaulting to the host's local timezone. Scheduled prompts are stored in a SQLite
file (`SCHEDULE_DB`, default `schedules.db`) and re-registered on startup, so they
survive restarts. Each scheduled run uses a fresh conversation, separate from the
interactive history.

## Config (via `.env`)

- `OPENAI_BASE_URL` — inference endpoint (default `http://localhost:11434/v1`)
- `OPENAI_API_KEY` — dummy value for Ollama (default `ollama`)
- `AGENT_MODEL` — model name (default `qwen2.5:7b`)
- `YDC_API_KEY` — You.com API key for `fetch_web`
- `ANTHROPIC_API_KEY` — Anthropic key for the `ask_advisor` escalation tool
- `ADVISOR_MODEL` — advisor model (default `claude-opus-4-8`)
- `TELEGRAM_BOT_TOKEN` — bot token for the Telegram front-end (`little-agent-bot`)
- `SCHEDULE_DB` — SQLite file for scheduled prompts (default `schedules.db`)
- `SCHEDULE_TZ` — IANA timezone for schedule times (default: host local zone)

The advisor is the one component that uses a hosted model: the local qwen calls
`ask_advisor` to escalate hard problems to Claude Opus via the Anthropic SDK.
