# ReproAgent

Automated paper reproducibility. Drop in a research paper, six AG2 agents
extract its quantitative claims, write a reproduction script, run it inside an
isolated Daytona sandbox, and return a reproducibility card with a
✅ / ⚠️ / ❌ verdict per claim.

![architecture](image.png)

## Stack

| Layer | Tool |
|---|---|
| Orchestration | AG2 (`ConversableAgent`s) |
| LLM | Gemini 2.5 Flash via OpenRouter |
| Code execution | Daytona SDK (one fresh sandbox per run) |
| Retrieval | Tavily (optional) |
| Backend | FastAPI + `sse-starlette` |
| Frontend | Plain HTML/JS, three-panel layout, EventSource |

## Quickstart

```bash
# 1. Python 3.11+ recommended
python3.12 -m venv .venv
source .venv/bin/activate

# 2. Install
pip install -r requirements.txt

# 3. Configure
cp .env.example .env
#   fill in OPENROUTER_API_KEY and DAYTONA_API_KEY
#   TAVILY_API_KEY is optional (Retriever falls back to a no-op)

# 4. Run
uvicorn app:app --reload --port 8000

# 5. Open http://localhost:8000 and click "Reproduce"
```

## Demo paper

Hardcoded for v1: medRxiv 2025.12.23.25342946v1 — *"A Fast and Interpretable
Logistic Regression Framework for Breast Tumor Classification Using the
Wisconsin Diagnostic Dataset"*. Three claims:

- accuracy = 98.25%
- ROC-AUC = 0.9954
- 2 misclassifications on 114-sample test set

The dataset ships with scikit-learn so the Daytona sandbox needs nothing
beyond `pip install scikit-learn numpy`. Expected outcome: all three claims
✅.

## How the pipeline works

```
paper_id ──▶ Reader  ──▶ Retriever ──▶ Coder ──▶ Executor ──▶ Verifier ──▶ Reporter
            (claims)    (Tavily)     (Gemini)   (Daytona)    (Gemini)    (card)
```

- **Reader** (`repro/papers.py`) — for v1, returns the hardcoded WDBC record.
  Easy to swap for a PDF/arXiv parser later.
- **Retriever** (`repro.agents.tavily_search`) — confirms dataset
  availability and looks for the official code repo via Tavily.
- **Coder** (Gemini 2.5 Flash) — given the methodology prose, writes a
  single-file Python script whose last stdout line is `{"accuracy": ...,
  "roc_auc": ..., "misclassifications": ...}`.
- **Executor** (`repro/sandbox.py`) — provisions a fresh Daytona sandbox,
  runs `pip install`, runs the generated code, captures stdout, deletes the
  sandbox.
- **Verifier** (Gemini 2.5 Flash) — compares measured to claimed values,
  returns `pass` / `warn` / `fail` per claim with a tolerance band. If it
  fails to return parseable JSON, the pipeline falls back to a deterministic
  numeric comparison so the demo never breaks.
- **Reporter** — formats the final reproducibility card, emitted as an SSE
  `final` event.

## Endpoints

- `GET /` — three-panel UI.
- `GET /healthz` — boolean status of each API key.
- `POST /run` `{ "paper_id": "wdbc" }` → `{ "run_id": "..." }`.
- `GET /events/{run_id}` — SSE stream of agent events
  (`agent_start`, `agent_done`, `agent_error`, `final`, `done`).

## Layout

```
ag2-hackathon/
├── app.py                 FastAPI entrypoint + SSE
├── repro/
│   ├── llm.py             Gemini via OpenRouter LLMConfig
│   ├── papers.py          Hardcoded WDBC paper record
│   ├── sandbox.py         Daytona wrapper
│   ├── agents.py          AG2 agent factories + helpers
│   └── pipeline.py        Sequential orchestration + event bus
├── static/
│   └── index.html         3-panel UI (paper / log / card)
├── requirements.txt
├── .env.example
└── README.md
```

## Demo script (60 seconds)

> "Reproducibility is the open wound of ML research. ReproAgent takes a
> paper's PDF, six AG2 agents collaborate — Reader extracts the claims,
> Retriever locates the dataset, Coder writes a fresh implementation,
> Executor runs it in an isolated Daytona sandbox, Verifier compares numbers
> to the paper's claims, Reporter renders the verdict. Watch."
>
> *click Reproduce. Pipeline streams in real time. ~30 seconds later, three
> green ✅ pills appear on the right.*
>
> "98.25% accuracy. 0.9954 ROC-AUC. The paper's claims hold up. We can run
> this against any quantitative ML paper, at scale."

## Extending

- **Add another paper**: append to `repro/papers.py`. The Reader picks it up
  by `paper_id`.
- **Live PDF parsing**: replace `stage_reader` with a `pypdf`/`docling` step
  that extracts methodology + claims via Gemini.
- **Different sandbox**: `repro/sandbox.py` is a thin wrapper. Swap Daytona
  for E2B or Modal by reimplementing `run_python`.
- **More retrieval**: add an `arxiv` lookup for the official code repo
  alongside Tavily.
