"""ReproAgent pipeline: Reader -> Retriever -> Coder -> Executor -> Verifier -> Reporter.

The pipeline is sequential and deterministic. Each stage emits SSE events to
an asyncio.Queue so the frontend can render the live agent log.
"""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any

from .agents import (
    extract_json,
    extract_python,
    make_coder,
    make_verifier,
    tavily_search,
)
from .papers import Claim, PaperRecord, get_paper
from .sandbox import run_python


@dataclass
class Event:
    type: str  # "agent_start" | "agent_done" | "agent_error" | "log" | "final" | "done"
    agent: str | None = None
    data: dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.time)

    def to_sse(self) -> str:
        payload = {
            "type": self.type,
            "agent": self.agent,
            "data": self.data,
            "ts": self.ts,
        }
        return f"data: {json.dumps(payload)}\n\n"


class EventBus:
    def __init__(self) -> None:
        self.queue: asyncio.Queue[Event] = asyncio.Queue()

    async def emit(self, event: Event) -> None:
        await self.queue.put(event)

    def emit_sync(self, event: Event) -> None:
        # used from sync agent code via the running loop
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                loop.call_soon_threadsafe(self.queue.put_nowait, event)
            else:
                self.queue.put_nowait(event)
        except RuntimeError:
            self.queue.put_nowait(event)


# ---------------------------------------------------------------------------
# Stage implementations
# ---------------------------------------------------------------------------


async def stage_reader(bus: EventBus, paper_id: str) -> PaperRecord:
    await bus.emit(Event("agent_start", "Reader", {"input": paper_id}))
    paper = get_paper(paper_id)
    await bus.emit(
        Event(
            "agent_done",
            "Reader",
            {
                "summary": f"Extracted {len(paper['claims'])} claims from "
                f"\"{paper['title'][:60]}...\"",
                "claims": paper["claims"],
                "dataset": paper["dataset"],
            },
        )
    )
    return paper


async def stage_retriever(bus: EventBus, paper: PaperRecord) -> dict[str, Any]:
    await bus.emit(Event("agent_start", "Retriever", {"query": paper["dataset"]}))
    # WDBC dataset is built into sklearn — no external download needed.
    dataset_status = "builtin:sklearn.datasets.load_breast_cancer"
    repo_query = f"{paper['title']} github code"
    repo_results = await asyncio.to_thread(tavily_search, repo_query, 3)
    summary = (
        f"Dataset available via {dataset_status}. "
        + (
            f"Found {len(repo_results)} candidate repos via Tavily."
            if repo_results
            else "No external repo lookup (Tavily disabled)."
        )
    )
    out = {
        "dataset_status": dataset_status,
        "repo_candidates": repo_results,
    }
    await bus.emit(Event("agent_done", "Retriever", {"summary": summary, **out}))
    return out


async def stage_coder(bus: EventBus, paper: PaperRecord) -> str:
    await bus.emit(Event("agent_start", "Coder", {"task": "generate reproduction script"}))
    coder = make_coder()
    metrics_needed = ", ".join(c["metric"] for c in paper["claims"])
    prompt = (
        f"Paper: {paper['title']}\n\n"
        f"Dataset: {paper['dataset']}\n\n"
        f"Methodology: {paper['methodology']}\n\n"
        f"Required metrics in the final JSON line: {metrics_needed}.\n\n"
        f"Write the reproduction script."
    )
    reply = await asyncio.to_thread(
        coder.generate_reply,
        messages=[{"role": "user", "content": prompt}],
    )
    text = reply if isinstance(reply, str) else reply.get("content", "")
    code = extract_python(text)
    await bus.emit(
        Event(
            "agent_done",
            "Coder",
            {
                "summary": f"Generated {len(code.splitlines())}-line reproduction script.",
                "code": code,
            },
        )
    )
    return code


async def stage_executor(
    bus: EventBus, code: str, pip_packages: list[str]
) -> dict[str, Any]:
    await bus.emit(
        Event(
            "agent_start",
            "Executor",
            {"sandbox": "daytona", "pip_packages": pip_packages},
        )
    )
    result = await asyncio.to_thread(run_python, code, pip_packages, 180)
    payload: dict[str, Any] = {
        "ok": result.ok,
        "exit_code": result.exit_code,
        "duration_s": round(result.duration_s, 2),
        "sandbox_id": result.sandbox_id,
        "stdout_tail": result.stdout[-1000:],
        "stderr_tail": result.stderr[-500:],
    }
    if not result.ok:
        await bus.emit(Event("agent_error", "Executor", payload))
        return {"ok": False, "measured": {}, **payload}
    try:
        measured = extract_json(result.stdout)
    except ValueError as exc:
        payload["parse_error"] = str(exc)
        await bus.emit(Event("agent_error", "Executor", payload))
        return {"ok": False, "measured": {}, **payload}
    payload["measured"] = measured
    payload["summary"] = (
        f"Sandbox ran in {payload['duration_s']}s. Measured: "
        + ", ".join(f"{k}={v}" for k, v in measured.items())
    )
    await bus.emit(Event("agent_done", "Executor", payload))
    return {"ok": True, "measured": measured, **payload}


async def stage_verifier(
    bus: EventBus, claims: list[Claim], measured: dict[str, Any]
) -> list[dict[str, Any]]:
    await bus.emit(
        Event(
            "agent_start",
            "Verifier",
            {"num_claims": len(claims), "measured": measured},
        )
    )
    verifier = make_verifier()
    prompt = (
        f"Claims:\n{json.dumps(claims, indent=2)}\n\n"
        f"Measured values from reproduction run:\n{json.dumps(measured, indent=2)}\n\n"
        f"Return your verdict JSON now."
    )
    reply = await asyncio.to_thread(
        verifier.generate_reply,
        messages=[{"role": "user", "content": prompt}],
    )
    text = reply if isinstance(reply, str) else reply.get("content", "")
    try:
        parsed = extract_json(text)
        verdicts = parsed.get("verdicts", [])
    except ValueError:
        verdicts = _fallback_verdicts(claims, measured)

    summary_counts = _summarise_verdicts(verdicts)
    await bus.emit(
        Event(
            "agent_done",
            "Verifier",
            {
                "summary": (
                    f"{summary_counts['pass']} pass / "
                    f"{summary_counts['warn']} warn / "
                    f"{summary_counts['fail']} fail"
                ),
                "verdicts": verdicts,
            },
        )
    )
    return verdicts


async def stage_reporter(
    bus: EventBus,
    paper: PaperRecord,
    verdicts: list[dict[str, Any]],
    measured: dict[str, Any],
    executor_payload: dict[str, Any],
) -> dict[str, Any]:
    await bus.emit(Event("agent_start", "Reporter", {}))
    overall = _overall_verdict(verdicts)
    card = {
        "paper": {
            "id": paper["paper_id"],
            "title": paper["title"],
            "url": paper["url"],
        },
        "overall": overall,
        "claims": [
            {**c, **_match_verdict(c, verdicts)}
            for c in paper["claims"]
        ],
        "measured": measured,
        "execution": {
            "ok": executor_payload.get("ok"),
            "duration_s": executor_payload.get("duration_s"),
            "sandbox_id": executor_payload.get("sandbox_id"),
        },
    }
    await bus.emit(Event("agent_done", "Reporter", {"summary": f"Overall: {overall}"}))
    await bus.emit(Event("final", None, {"card": card}))
    return card


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _summarise_verdicts(verdicts: list[dict[str, Any]]) -> dict[str, int]:
    counts = {"pass": 0, "warn": 0, "fail": 0}
    for v in verdicts:
        verdict = v.get("verdict", "fail")
        if verdict in counts:
            counts[verdict] += 1
    return counts


def _overall_verdict(verdicts: list[dict[str, Any]]) -> str:
    if not verdicts:
        return "fail"
    statuses = [v.get("verdict", "fail") for v in verdicts]
    if all(s == "pass" for s in statuses):
        return "pass"
    if any(s == "fail" for s in statuses):
        return "fail"
    return "warn"


def _match_verdict(claim: Claim, verdicts: list[dict[str, Any]]) -> dict[str, Any]:
    for v in verdicts:
        if v.get("id") == claim["id"]:
            return {
                "verdict": v.get("verdict", "fail"),
                "measured": v.get("measured"),
                "delta_pct": v.get("delta_pct"),
                "note": v.get("note", ""),
            }
    return {"verdict": "fail", "measured": None, "delta_pct": None, "note": "no verdict returned"}


def _fallback_verdicts(
    claims: list[Claim], measured: dict[str, Any]
) -> list[dict[str, Any]]:
    """If the Verifier LLM fails to return parseable JSON, do a deterministic
    numeric comparison so the demo still produces a card."""
    out: list[dict[str, Any]] = []
    for c in claims:
        m = measured.get(c["metric"])
        if m is None:
            out.append(
                {
                    "id": c["id"],
                    "verdict": "fail",
                    "claimed": c["value"],
                    "measured": None,
                    "delta_pct": None,
                    "note": "metric not measured",
                }
            )
            continue
        try:
            delta = abs(float(m) - float(c["value"]))
            base = max(abs(float(c["value"])), 1e-9)
            delta_pct = (delta / base) * 100
        except (TypeError, ValueError):
            out.append(
                {
                    "id": c["id"],
                    "verdict": "fail",
                    "claimed": c["value"],
                    "measured": m,
                    "delta_pct": None,
                    "note": "non-numeric measurement",
                }
            )
            continue
        tol = c["tolerance_pct"]
        if delta_pct <= tol:
            verdict = "pass"
        elif delta_pct <= tol * 3:
            verdict = "warn"
        else:
            verdict = "fail"
        out.append(
            {
                "id": c["id"],
                "verdict": verdict,
                "claimed": c["value"],
                "measured": m,
                "delta_pct": round(delta_pct, 2),
                "note": f"delta {delta_pct:.2f}% vs tolerance {tol}%",
            }
        )
    return out


# ---------------------------------------------------------------------------
# Top-level driver
# ---------------------------------------------------------------------------


async def run_pipeline(bus: EventBus, paper_id: str) -> dict[str, Any]:
    try:
        paper = await stage_reader(bus, paper_id)
        await stage_retriever(bus, paper)
        code = await stage_coder(bus, paper)
        executor_payload = await stage_executor(
            bus, code, ["scikit-learn", "numpy"]
        )
        if not executor_payload["ok"]:
            card = {
                "paper": {
                    "id": paper["paper_id"],
                    "title": paper["title"],
                    "url": paper["url"],
                },
                "overall": "fail",
                "claims": [
                    {**c, "verdict": "fail", "measured": None, "delta_pct": None,
                     "note": "execution failed"}
                    for c in paper["claims"]
                ],
                "measured": {},
                "execution": {
                    "ok": False,
                    "duration_s": executor_payload.get("duration_s"),
                    "sandbox_id": executor_payload.get("sandbox_id"),
                    "stderr_tail": executor_payload.get("stderr_tail"),
                },
            }
            await bus.emit(Event("final", None, {"card": card}))
            await bus.emit(Event("done", None, {}))
            return card

        verdicts = await stage_verifier(
            bus, paper["claims"], executor_payload["measured"]
        )
        card = await stage_reporter(
            bus, paper, verdicts, executor_payload["measured"], executor_payload
        )
        await bus.emit(Event("done", None, {}))
        return card
    except Exception as exc:
        await bus.emit(
            Event("agent_error", None, {"error": f"{type(exc).__name__}: {exc}"})
        )
        await bus.emit(Event("done", None, {}))
        raise
