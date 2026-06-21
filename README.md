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

## Config (via `.env`)

- `OPENAI_BASE_URL` — inference endpoint (default `http://localhost:11434/v1`)
- `OPENAI_API_KEY` — dummy value for Ollama (default `ollama`)
- `AGENT_MODEL` — model name (default `qwen2.5:7b`)
- `YDC_API_KEY` — You.com API key for `fetch_web`
- `ANTHROPIC_API_KEY` — Anthropic key for the `ask_advisor` escalation tool
- `ADVISOR_MODEL` — advisor model (default `claude-opus-4-8`)

The advisor is the one component that uses a hosted model: the local qwen calls
`ask_advisor` to escalate hard problems to Claude Opus via the Anthropic SDK.
