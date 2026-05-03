"""LLM configuration for AG2 agents.

Uses OpenRouter as an OpenAI-compatible gateway to Gemini 2.5 Flash.
"""
from __future__ import annotations

import os
from typing import Any

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def llm_config(temperature: float = 0.2, response_format: Any | None = None) -> dict[str, Any]:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set. Copy .env.example to .env and fill it in."
        )
    model = os.getenv("REPRO_MODEL", "google/gemini-2.5-flash")
    entry: dict[str, Any] = {
        "api_type": "openai",
        "model": model,
        "api_key": api_key,
        "base_url": OPENROUTER_BASE_URL,
        "price": [0, 0],
    }
    cfg: dict[str, Any] = {
        "config_list": [entry],
        "temperature": temperature,
        "cache_seed": None,
    }
    if response_format is not None:
        cfg["response_format"] = response_format
    return cfg
