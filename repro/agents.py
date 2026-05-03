"""Six AG2 ConversableAgents wired into the ReproAgent pipeline.

Reader, Retriever, Executor and Reporter are deterministic — they wrap real
tool calls (paper lookup, Tavily search, Daytona sandbox, JSON formatter) and
do not consume LLM tokens. Coder and Verifier use Gemini 2.5 Flash through
AG2 to do the work that actually requires reasoning: writing reproduction
code from a methodology description, and judging whether measured numbers
match the paper's claims.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any

from autogen import ConversableAgent

from .llm import llm_config


CODER_SYSTEM = """You are a senior ML engineer. Given a paper's methodology
and dataset reference, write a SINGLE self-contained Python script that
reproduces the headline quantitative claims.

Hard rules:
- Use only widely-available libraries: scikit-learn, numpy, pandas. No torch,
  no tensorflow, no internet downloads (assume the dataset is loadable from
  sklearn.datasets or already on disk).
- Use random_state=42 wherever a seed is configurable.
- The script's stdout MUST be a single JSON object on the LAST line, with
  one key per metric the verifier needs (e.g. {"accuracy": 0.9825,
  "roc_auc": 0.9954, "misclassifications": 2}). Print intermediate logs to
  stderr or not at all.
- Cast every metric value to a native Python type before serialising:
  `float(...)` for floats, `int(...)` for counts. Never pass numpy scalars
  (np.int64, np.float64) into json.dumps — they raise TypeError.
- Wrap your code in a single ```python fenced block. No prose outside the
  fence.
"""


VERIFIER_SYSTEM = """You are a meticulous reproducibility reviewer. You will
receive a list of paper claims (each with a metric name, claimed value, and
tolerance percentage) and a JSON object of measured values from a fresh
reproduction run.

For each claim, decide a verdict:
- "pass"   : measured value is within tolerance of the claim
- "warn"   : within 3x the tolerance but outside the tolerance band
- "fail"   : outside 3x the tolerance, or the metric was not measured

Reply with a single JSON object on a single line:
{"verdicts": [{"id": "C1", "verdict": "pass", "claimed": 0.9825,
"measured": 0.9825, "delta_pct": 0.0, "note": "exact match"}], ...}

Be terse in notes. Do not include any prose outside the JSON.
"""


def make_coder() -> ConversableAgent:
    return ConversableAgent(
        name="Coder",
        system_message=CODER_SYSTEM,
        llm_config=llm_config(temperature=0.1),
        human_input_mode="NEVER",
        code_execution_config=False,
    )


def make_verifier() -> ConversableAgent:
    return ConversableAgent(
        name="Verifier",
        system_message=VERIFIER_SYSTEM,
        llm_config=llm_config(temperature=0.0),
        human_input_mode="NEVER",
        code_execution_config=False,
    )


_FENCE_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL)


def extract_python(text: str) -> str:
    """Pull the first Python fenced block out of an LLM response."""
    m = _FENCE_RE.search(text)
    if m:
        return m.group(1).strip()
    return text.strip()


_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)


def extract_json(text: str) -> dict[str, Any]:
    """Pull the last JSON object out of a string (e.g. last line of stdout
    or a Verifier reply). Tolerant of leading/trailing prose."""
    text = text.strip()
    candidates: list[str] = []
    for line in reversed(text.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            candidates.append(line)
            break
    if not candidates:
        m = _JSON_OBJECT_RE.search(text)
        if m:
            candidates.append(m.group(0))
    for cand in candidates:
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            continue
    raise ValueError(f"No JSON object found in: {text[:200]}")


def tavily_search(query: str, max_results: int = 3) -> list[dict[str, str]]:
    """Lightweight wrapper around tavily-python. Returns [] if no API key."""
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return []
    try:
        from tavily import TavilyClient  # type: ignore
    except ImportError:
        return []
    client = TavilyClient(api_key=api_key)
    try:
        resp = client.search(query=query, max_results=max_results)
    except Exception as exc:  # network errors, quota, etc.
        return [{"title": "tavily error", "url": "", "content": str(exc)}]
    out: list[dict[str, str]] = []
    for r in resp.get("results", []):
        out.append(
            {
                "title": r.get("title", ""),
                "url": r.get("url", ""),
                "content": r.get("content", "")[:300],
            }
        )
    return out
