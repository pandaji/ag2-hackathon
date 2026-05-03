# ReproAgent v2: Universal Scientific Research Orchestrator

**Version:** 2.0 (Extension Session)
**Status:** Design specification
**Built on:** AG2 (autogen.beta) · Daytona · v0.app · Tavily

---

## 1. Vision

ReproAgent v1 reproduced ML paper claims by running generated code against known benchmarks. v2 generalises this into a **domain-agnostic scientific workflow orchestrator**: given any experiment spec (paper, protocol, hypothesis, or free-form task), the system dynamically plans and executes a workflow by composing agents drawn from a live registry — including physical lab equipment, code sandboxes, data pipelines, and external services.

The key architectural shift: the Coder + Executor pattern is replaced by a **Planner + Orchestrator** pair that reads from an **Agent Registry**, producing a reusable workflow DAG rather than a single disposable script.

---

## 2. Architecture Overview

```
Experiment spec (paper · protocol · hypothesis)
          │
          ▼
    Reader agent          ← extracts claims, resources, metric targets
          │
          ▼
    Planner agent ───── queries ──► Agent Registry
          │             ◄── capabilities ──
          ▼
  Orchestrator / executor ─── dispatches DAG steps ───►
          │
    ┌─────┴──────────────────────────────┐
    │                                    │
    ▼              ▼          ▼          ▼
Lab equipment  Computational  Data·search  Service·API
(Hardware·MCP) (Daytona)     (Tavily·repos) (REST·webhook)
    │              │          │            │
    └──────────────┴──────────┴────────────┘
                   │
                   ▼
          Results aggregator
                   │
                   ▼
           Verifier agent    ← compares outputs vs claims
                   │
                   ▼
           Reporter agent    ← structured results card
```

**Color coding in the architecture diagram:**
- Purple = core pipeline agents (Reader, Planner, Orchestrator, Verifier, Reporter)
- Amber = Agent Registry (central, persistent)
- Coral = Physical / lab equipment agents
- Teal = Computational + data agents
- Blue = External service agents

---

## 3. Agent Registry

The Agent Registry is the central directory of all available capabilities. It is queryable at runtime — the Planner reads it to discover what agents are available before constructing the workflow DAG.

### 3.1 Agent record schema

```json
{
  "agent_id": "hplc_controller_v1",
  "name": "HPLC Controller",
  "type": "equipment",
  "description": "Controls an Agilent 1260 HPLC system. Accepts a run protocol and returns raw chromatogram data.",
  "capabilities": ["liquid_chromatography", "uv_vis_detection", "fraction_collection"],
  "interface": {
    "type": "rest",
    "endpoint": "http://lab-gateway.internal:8080/hplc",
    "auth": "bearer"
  },
  "input_schema": {
    "protocol": "object",
    "sample_id": "string",
    "column": "string",
    "flow_rate_ml_min": "number"
  },
  "output_schema": {
    "chromatogram": "array",
    "retention_times": "array",
    "peak_areas": "object",
    "run_metadata": "object"
  },
  "availability": "online",
  "schedule": "24/7",
  "cost_hint": {"unit": "run", "currency": "USD", "amount": 2.50},
  "latency_hint": {"typical_seconds": 3600, "max_seconds": 7200},
  "execution_mode": "rest",
  "tags": ["chromatography", "analytical", "wet-lab"]
}
```

### 3.2 Supported execution modes

| Mode | Description | Use case |
|---|---|---|
| `daytona` | Code executed in an isolated Daytona sandbox | Python, R, Jupyter, arbitrary scripts |
| `rest` | HTTP call to a registered endpoint | Lab instruments, ELN APIs, databases |
| `mcp` | AG2 MCP server connection | Browser agents, structured data tools (v2 roadmap) |
| `sdk` | Python SDK invocation in-process | Tavily, HuggingFace, OpenAI APIs |
| `mock` | Returns a deterministic fixture | Testing and demo mode |

### 3.3 Registry API

```
POST   /registry/agents          Register a new agent
GET    /registry/agents          List agents (filter by type, capability, tag)
GET    /registry/agents/{id}     Get agent details
PUT    /registry/agents/{id}     Update agent record
PATCH  /registry/agents/{id}/status   Set availability (online / offline / maintenance)
DELETE /registry/agents/{id}     Deregister
```

---

## 4. Core Pipeline Agents

### 4.1 Reader agent

Unchanged from v1. System prompt extended to also extract:

- Required instrument or compute resource types (e.g. "HPLC", "GPU", "mass spec")
- Workflow ordering hints (e.g. "centrifuge before analysis")
- Environmental constraints (e.g. temperature, incubation time)
- Success criteria (numeric targets, pass/fail thresholds)

Output is a structured `ExperimentSpec` object:

```json
{
  "claims": [
    {"id": "c1", "text": "Compound X inhibits target Y with IC50 < 10 nM", "metric": "IC50", "threshold": 10, "unit": "nM", "comparison": "lt"}
  ],
  "required_resources": ["hplc", "mass_spectrometer", "python_analysis"],
  "workflow_hints": ["chromatography before mass spec"],
  "dataset_refs": ["ChEMBL compound ID: CHEMBL1234"],
  "code_refs": ["https://github.com/lab/assay-protocol"]
}
```

### 4.2 Planner agent (new in v2)

The Planner takes the `ExperimentSpec` from the Reader and the agent catalog from the Registry, then emits a **workflow DAG** — a directed acyclic graph of steps with explicit dependency edges.

System prompt contract:
- Input: `ExperimentSpec` + `List[AgentRecord]` from registry
- Output: `WorkflowDAG` (JSON, see §5)
- Must justify each agent selection
- Must flag unavailable required capabilities as `unresolvable_steps`

The Planner is the only agent that calls `registry.list()`. Once the DAG is produced, all subsequent agents work from it.

### 4.3 Orchestrator / executor (generalized from v1 Coder + Executor)

The Orchestrator reads the DAG and drives execution:

1. Topologically sorts steps
2. For each step with all dependencies resolved:
   - Resolves template variables (e.g. `{{step_1.output.chromatogram}}`)
   - Dispatches to the registered agent using its `execution_mode`
   - Polls for result with timeout (from `latency_hint.max_seconds`)
   - On success: marks step done, unblocks dependents
   - On failure: retries up to `max_retries` (default 2), then marks `failed`
3. Emits a full `WorkflowTrace` on completion

AG2 implementation: `GroupChat` with `allowed_transitions` enforcing the `Planner → Orchestrator` handoff. The Orchestrator uses `.as_tool()` to call each registered agent as a composable sub-agent.

### 4.4 Verifier agent (generalized in v2)

Now handles multi-modal outputs beyond numerical comparison:

| Output type | Verification method |
|---|---|
| Scalar (accuracy, IC50, BLEU) | Tolerance band (±5% = ✅, ±15% = ⚠️, else ❌) |
| Image / spectrogram | Structural similarity index (SSIM ≥ 0.9 = ✅) |
| Pass / fail outcome | Exact match |
| Time-series | Dynamic time warping distance |
| Free-text result | LLM-as-judge comparison to claim |

### 4.5 Reporter agent

Produces a structured `ReproducibilityCard`:

```json
{
  "paper_id": "arxiv:2501.xxxxx",
  "overall_score": 82,
  "claims": [
    {
      "id": "c1",
      "text": "98.25% accuracy on WDBC held-out test set",
      "claimed_value": 0.9825,
      "observed_value": 0.9825,
      "verdict": "reproduced",
      "agent_used": "python_general",
      "evidence": {"stdout": "accuracy=0.9825"}
    }
  ],
  "unresolvable_steps": [],
  "workflow_trace": [...],
  "runtime_seconds": 47,
  "generated_at": "2026-05-03T10:00:00Z"
}
```

---

## 5. Workflow DAG format

The Planner emits this JSON structure:

```json
{
  "dag_id": "wf_20260503_001",
  "spec_id": "expr_wdbc_logreg",
  "steps": [
    {
      "id": "step_retrieve_dataset",
      "agent_id": "tavily_search",
      "description": "Locate and download WDBC dataset",
      "inputs": {"query": "Breast Cancer Wisconsin Diagnostic dataset download"},
      "outputs": ["dataset_url"],
      "depends_on": [],
      "max_retries": 2,
      "timeout_seconds": 30
    },
    {
      "id": "step_run_experiment",
      "agent_id": "python_general",
      "description": "Fit logistic regression, compute accuracy and ROC-AUC",
      "inputs": {
        "dataset_url": "{{step_retrieve_dataset.output.dataset_url}}",
        "code": "..."
      },
      "outputs": ["accuracy", "roc_auc", "stdout"],
      "depends_on": ["step_retrieve_dataset"],
      "max_retries": 1,
      "timeout_seconds": 120
    }
  ],
  "unresolvable_steps": []
}
```

Template variables use `{{step_id.output.field}}` syntax and are resolved by the Orchestrator at dispatch time.

---

## 6. Agent categories and examples

### 6.1 Lab equipment agents

Each wraps a physical instrument via its vendor SDK or a REST gateway. Registered by lab IT as persistent services.

| Agent ID | Instrument | Interface | Latency |
|---|---|---|---|
| `hplc_controller` | HPLC (Agilent 1260) | REST | ~60 min |
| `mass_spec_lcms` | LC-MS (Waters Xevo) | REST | ~90 min |
| `pcr_thermocycler` | PCR (Bio-Rad CFX) | SDK | ~2 h |
| `plate_reader` | Microplate reader | REST | ~5 min |
| `fluorescence_microscope` | Microscope + stage | MCP | ~30 min |
| `robotic_liquid_handler` | Hamilton STAR | REST | ~20 min |

**Mock mode:** During the hackathon demo, all equipment agents run in `mock` mode — returning deterministic fixtures loaded from `fixtures/` — so the pipeline executes end-to-end without real hardware.

### 6.2 Computational agents

All run in isolated Daytona sandboxes. Each sandbox is created fresh per step, receives inputs as environment variables or mounted files, and returns outputs via stdout or output files.

| Agent ID | Runtime | Use case |
|---|---|---|
| `python_general` | Python 3.11 + scipy/sklearn/pandas | General ML, statistics |
| `r_statistical` | R 4.3 + tidyverse | Biostats, survival analysis |
| `jupyter_kernel` | Jupyter + nbconvert | Notebook reproduction |
| `matlab_engine` | MATLAB R2024b (licensed) | Signal processing, control |
| `gpu_torch` | Python + PyTorch + CUDA | Deep learning experiments |

### 6.3 Data / search agents

| Agent ID | Source | Use case |
|---|---|---|
| `tavily_search` | Tavily API | Web search for datasets, papers, repos |
| `pubmed_query` | PubMed E-utilities | Literature retrieval |
| `github_code_fetch` | GitHub API | Fetch referenced code |
| `hf_dataset_loader` | HuggingFace Datasets | Download benchmark datasets |
| `chembl_query` | ChEMBL REST API | Compound and bioactivity data |
| `sql_agent` | Registered DB | Query internal data stores |

### 6.4 External service agents

| Agent ID | Service | Use case |
|---|---|---|
| `eln_writer` | Electronic Lab Notebook | Append results to experiment record |
| `zenodo_depositor` | Zenodo API | Archive results with DOI |
| `slack_notifier` | Slack webhook | Post completion summary |
| `email_notifier` | SMTP | Send PDF report |

---

## 7. Orchestrator execution model

```
Planner emits DAG
        │
        ▼
Orchestrator: topological sort → ready_queue
        │
  ┌─────▼──────────────────────────────────────────────────┐
  │  while ready_queue not empty:                          │
  │    step = ready_queue.pop()                            │
  │    resolved_inputs = resolve_templates(step.inputs)    │
  │    agent = registry.get(step.agent_id)                 │
  │    result = dispatch(agent, resolved_inputs)           │  ← mode: daytona / rest / sdk / mcp
  │    if success:                                         │
  │      store(step.id, result)                            │
  │      unblock_dependents(step.id, ready_queue)          │
  │    elif retries_remaining:                             │
  │      retry(step, backoff=exponential)                  │
  │    else:                                               │
  │      mark_failed(step.id)                              │
  └───────────────────────────────────────────────────────-┘
        │
        ▼
Results aggregator → WorkflowTrace
        │
        ▼
Verifier → verdict per claim
        │
        ▼
Reporter → ReproducibilityCard
```

**AG2 implementation detail:** The Orchestrator is implemented as a single AG2 `ConversableAgent` whose system prompt includes the full DAG JSON and the available dispatch tools. Each registered agent is surfaced as an AG2 tool via `.as_tool()`, allowing the Orchestrator to call them natively within the AG2 function-calling loop. `max_round` is set to `len(dag.steps) * 3` to prevent runaway loops.

---

## 8. Extending the system — adding a new agent

1. **Implement the interface.** For a REST agent, deploy a service at a stable endpoint that accepts JSON and returns JSON. For a Daytona agent, write a Python script that reads from stdin and writes to stdout.

2. **Register the agent.**
```python
import requests

requests.post("http://reproc-registry/registry/agents", json={
    "agent_id": "alphafold_predictor",
    "name": "AlphaFold Structure Predictor",
    "type": "computational",
    "interface": {"type": "rest", "endpoint": "http://af2-server:5000/predict"},
    "input_schema": {"sequence": "string"},
    "output_schema": {"pdb_file": "string", "confidence_scores": "array"},
    "execution_mode": "rest",
    "latency_hint": {"typical_seconds": 600},
    "tags": ["structural_biology", "protein", "alphafold"]
})
```

3. **The Planner picks it up automatically.** On the next workflow plan where a protein structure prediction step is needed, the Planner will find `alphafold_predictor` in the registry and include it in the DAG. No changes to any other system component required.

---

## 9. v0.app frontend spec

Prompt v0 with this to generate the UI scaffold:

> "Four-panel research workflow dashboard. Left panel: drag-and-drop experiment spec input (PDF upload or text paste). Center-left panel: live agent pipeline log — a vertical list of step cards (agent name, status badge: running/done/failed, elapsed time, tool used). Center-right panel: workflow DAG visualization — boxes connected by arrows, green/red fill by status. Right panel: reproducibility card with per-claim verdict rows (claim text, claimed value, observed value, colored badge: Reproduced / Partial / Failed). Header shows overall reproducibility score 0–100. Clean academic UI, no decorative elements."

Wire the center panels to the AG-UI SSE stream from the FastAPI backend. Each agent activation event should trigger a status update on the corresponding step card and DAG node.

---

## 10. Demo configuration (hackathon phase)

Active registry for the demo (all others in mock mode):

```json
[
  {"agent_id": "python_general",   "execution_mode": "daytona", "status": "online"},
  {"agent_id": "tavily_search",    "execution_mode": "sdk",     "status": "online"},
  {"agent_id": "github_code_fetch","execution_mode": "sdk",     "status": "online"},
  {"agent_id": "hplc_controller",  "execution_mode": "mock",    "status": "mock"},
  {"agent_id": "pcr_thermocycler", "execution_mode": "mock",    "status": "mock"}
]
```

**Demo paper:** medRxiv Dec 2025 — logistic regression on WDBC  
`https://www.medrxiv.org/content/10.64898/2025.12.23.25342946v1`

Expected DAG output (2 steps):
1. `tavily_search` → locate WDBC dataset URL
2. `python_general` (Daytona) → run sklearn pipeline, report accuracy + ROC-AUC

Expected verdict: both claims ✅ (accuracy=0.9825, roc_auc=0.9954)

---

## 11. Roadmap

| Phase | Milestone |
|---|---|
| v1 (hackathon) | Paper reproduction via Daytona + Tavily, 3 demo papers |
| v2 (extension session) | Agent Registry, Planner agent, generalised Orchestrator, mock lab equipment |
| v3 | Real lab equipment agents via MCP servers, ELN integration |
| v4 | AG2 A2A protocol for cross-institution agent federation |
| v5 | Observability dashboard (telemetry middleware, per-step cost tracking) |
