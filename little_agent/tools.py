"""Tool implementations and OpenAI-style schemas for the little agent."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable

import httpx

from .advisor import ask_advisor

# --- get_weather ---------------------------------------------------------------


async def get_weather(location: str) -> dict[str, Any]:
    """Current weather for a place name, via the keyless Open-Meteo API."""
    async with httpx.AsyncClient(timeout=15) as http:
        geo = (
            await http.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": location, "count": 1},
            )
        ).json()
        results = geo.get("results")
        if not results:
            return {"error": f"could not geocode location: {location!r}"}

        place = results[0]
        forecast = (
            await http.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": place["latitude"],
                    "longitude": place["longitude"],
                    "current": "temperature_2m,relative_humidity_2m,apparent_temperature,"
                    "wind_speed_10m,weather_code",
                },
            )
        ).json()
    return {
        "location": ", ".join(filter(None, [place.get("name"), place.get("country")])),
        "latitude": place["latitude"],
        "longitude": place["longitude"],
        "current": forecast.get("current", {}),
        "units": forecast.get("current_units", {}),
    }


# --- read_files / write_files (sync — local file I/O, dispatched via a thread) --


def read_files(paths: list[str]) -> dict[str, str]:
    """Read one or more text files. Per-file errors are reported in-band."""
    out: dict[str, str] = {}
    for p in paths:
        try:
            out[p] = Path(p).expanduser().read_text()
        except OSError as e:
            out[p] = f"ERROR: {e}"
    return out


def write_files(files: list[dict[str, str]]) -> dict[str, str]:
    """Write one or more {path, content} files, creating parent dirs as needed."""
    out: dict[str, str] = {}
    for f in files:
        path = Path(f["path"]).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f["content"])
        out[f["path"]] = f"wrote {len(f['content'])} bytes"
    return out


# --- fetch_web (You.com) -------------------------------------------------------


async def fetch_web(query: str, num_results: int = 5) -> dict[str, Any]:
    """Web search via the You.com Search API (v1). Requires YDC_API_KEY."""
    api_key = os.environ.get("YDC_API_KEY")
    if not api_key:
        return {"error": "YDC_API_KEY is not set"}

    async with httpx.AsyncClient(timeout=30) as http:
        resp = await http.get(
            "https://ydc-index.io/v1/search",
            params={"query": query, "count": num_results},
            headers={"X-API-Key": api_key},
        )
        resp.raise_for_status()
        # Response shape: {"results": {"web": [...], "news": [...]}, "metadata": {...}}.
        sections = resp.json().get("results", {})

    hits = [item for items in sections.values() for item in items]
    return {
        "query": query,
        "results": [
            {
                "title": h.get("title"),
                "url": h.get("url"),
                "description": h.get("description"),
                "snippets": h.get("snippets", []),
            }
            for h in hits[:num_results]
        ],
    }


# --- registry + schemas --------------------------------------------------------

REGISTRY: dict[str, Callable[..., Any]] = {
    "get_weather": get_weather,
    "read_files": read_files,
    "write_files": write_files,
    "fetch_web": fetch_web,
    "ask_advisor": ask_advisor,
}

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city or place name.",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "City or place name, e.g. 'Paris' or 'Austin, TX'.",
                    }
                },
                "required": ["location"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_files",
            "description": "Read the contents of one or more text files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "paths": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "File paths to read.",
                    }
                },
                "required": ["paths"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_files",
            "description": "Write one or more text files. Creates parent dirs; overwrites existing files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "files": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "path": {"type": "string"},
                                "content": {"type": "string"},
                            },
                            "required": ["path", "content"],
                        },
                        "description": "Objects of {path, content} to write.",
                    }
                },
                "required": ["files"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_web",
            "description": "Search the web via the You.com API and return results with snippets.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The web search query."},
                    "num_results": {
                        "type": "integer",
                        "description": "Max results to return (default 5).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ask_advisor",
            "description": (
                "Consult a more capable AI model (Claude Opus) for help on hard problems. "
                "Use this when the task needs deeper reasoning than you can provide, you're "
                "stuck or unsure, or you've failed the same step twice. Be specific."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "The specific question or problem to escalate.",
                    },
                    "context": {
                        "type": "string",
                        "description": "Relevant context: what you've tried, errors, constraints.",
                    },
                },
                "required": ["question"],
            },
        },
    },
]
