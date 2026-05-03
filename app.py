"""ReproAgent FastAPI app: serves the 3-panel UI and the SSE event stream."""
from __future__ import annotations

import asyncio
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from repro.pipeline import EventBus, retrieve_paper, run_pipeline


load_dotenv()

ROOT = Path(__file__).parent
STATIC = ROOT / "static"

# in-memory store of active runs: run_id -> EventBus
RUNS: dict[str, EventBus] = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    RUNS.clear()


app = FastAPI(title="ReproAgent", lifespan=lifespan)


class RetrieveRequest(BaseModel):
    input: str


class RunRequest(BaseModel):
    paper_id: str | None = None
    paper: dict | None = None


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/healthz")
async def healthz() -> JSONResponse:
    return JSONResponse(
        {
            "ok": True,
            "openrouter": bool(os.getenv("OPENROUTER_API_KEY")),
            "daytona": bool(os.getenv("DAYTONA_API_KEY")),
            "tavily": bool(os.getenv("TAVILY_API_KEY")),
        }
    )


@app.post("/retrieve")
async def retrieve(req: RetrieveRequest) -> JSONResponse:
    try:
        paper = await asyncio.to_thread(retrieve_paper, req.input)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return JSONResponse({"paper": paper})


@app.post("/run")
async def start_run(req: RunRequest) -> JSONResponse:
    run_id = uuid.uuid4().hex[:12]
    bus = EventBus()
    RUNS[run_id] = bus

    paper = req.paper
    paper_id = req.paper_id
    if paper is None and paper_id is None:
        paper_id = "wdbc"

    async def _drive() -> None:
        try:
            await run_pipeline(bus, paper=paper, paper_id=paper_id)
        except Exception:
            pass

    asyncio.create_task(_drive())
    return JSONResponse({"run_id": run_id})


@app.get("/events/{run_id}")
async def stream(run_id: str):
    bus = RUNS.get(run_id)
    if bus is None:
        raise HTTPException(status_code=404, detail="run_id not found")

    async def event_gen():
        try:
            while True:
                event = await asyncio.wait_for(bus.queue.get(), timeout=300)
                yield {
                    "event": "message",
                    "data": event.to_sse().removeprefix("data: ").rstrip("\n"),
                }
                if event.type == "done":
                    break
        except asyncio.TimeoutError:
            yield {"event": "message", "data": '{"type":"timeout"}'}
        finally:
            RUNS.pop(run_id, None)

    return EventSourceResponse(event_gen())


app.mount("/static", StaticFiles(directory=STATIC), name="static")
