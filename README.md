# Talent Market Scout Agent

![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-18171c?style=flat-square)
![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph%20%2B%20SqliteStore-5a46e5?style=flat-square)
![LangChain](https://img.shields.io/badge/LangChain-Tool%20Calling%20%2B%20Pydantic-16794c?style=flat-square)
![Tests](https://img.shields.io/badge/Tests-25%2F25%20Passing-16794c?style=flat-square)
![Lint](https://img.shields.io/badge/Ruff-0%20Issues-1e5aa8?style=flat-square)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Vercel-5a46e5?style=flat-square)](https://talent-market-scout-sigma.vercel.app)

A human-in-the-loop AI talent intelligence agent built with **LangGraph** and **LangChain** for Joveo's Customer Success workflow. Given a hiring request, it clarifies ambiguity when needed, plans and executes real jobs API searches via bound `@tool`s, analyzes `>200` job postings in parallel using LangGraph's `Send` API, computes deterministic traceable market statistics, and produces an executive **Talent Market Brief** in **JSON**, **Markdown**, and an interactive **Joveo split-pane Paper UI**.

> **Live Deployed App:** https://talent-market-scout-sigma.vercel.app
> **1-Page Architectural Write-Up:** [`WRITEUP.md`](WRITEUP.md)

---

## Core Capabilities at a Glance

| Requirement Area | Implementation Highlights |
|---|---|
| **Explicit LangGraph `StateGraph`** | 14 single-responsibility nodes with typed `ScoutState` & `BatchWorkerState` schemas ([`state.py`](src/scout/models/state.py), [`builder.py`](src/scout/graph/builder.py)). |
| **Dual Human-in-the-Loop Pauses** | Pause #1 (`clarify_with_user`) on ambiguous requests; optional Pause #2 (`approve_search_plan`) to edit titles/location/window/currency before API calls. Built with `interrupt()` + `Command(resume=...)` + `SqliteSaver`. LLM nodes sit strictly outside `interrupt()` nodes for replay idempotency. |
| **Conditional Edges & Retry Cap** | `route_after_intake` (clarify vs. skip); `route_after_dedupe` (broaden & retry **capped at 2x**, else parallel `Send()` fan-out or graceful empty-market brief). |
| **Real Jobs `@tool`s (`content_and_artifact`)** | 4 bound LangChain `@tool`s (`search_adzuna_jobs`, `search_jsearch_jobs`, `search_remotive_jobs`, `search_muse_jobs`). Compact ~300-token summaries return to the LLM (`content`) while full posting payloads flow via `artifact`. Approved `date_range_days` and `country_code` are enforced in `jobs_tool_node`. |
| **Parallel `Send()` Map-Reduce (`>200`)** | Batches of 30 postings run concurrently via `Send("analyze_batch", ...)`. Deterministic Python reduces across all postings to compute exact P25/Median/P75 (never averaging batch medians), exclude Adzuna's `salary_is_predicted=1` estimates from employer disclosure stats, normalize hourly/monthly/INR-LPA/FX pay, and count canonical skills **once per posting** (cycle-free). |
| **Layered Context Memory (`SqliteStore`)** | **Short-term:** node-by-node FIFO `context_chain` (24-frame cap + lossless `#0 context_digest` compression) passed into downstream prompts. **Long-term:** transactional `memory_queue` drained atomically in `save_memory` into LangGraph's official `langgraph.store.sqlite.SqliteStore` (Tier 1 user preferences, Tier 2 episodic briefs with cross-run deltas, Tier 3 confirmed term choices). |
| **Zero-Crash Failover Stack** | `LLMRouter` chains `gemini-2.5-flash` -> `gemini-3.8-flash` -> Anthropic Claude with structured-output retries and `429 Retry-After` pacing. If *every* model is unavailable, every reasoning node degrades gracefully to deterministic rule-based fallbacks ([`fallbacks.py`](src/scout/graph/fallbacks.py)). |
| **Joveo Split-Pane Paper UI + CLI** | Editorial zero-emoji Web UI with 4-step pipeline stepper, inline HITL chat & editable plan, live **Context Memory Flow** visualizer, SVG Salary Histogram, SVG Work Mode Donut chart, clickable `P001` Evidence Ledger, and `.md`/`.json` export — plus a full Rich/Typer CLI. |

---

## Graph Architecture

```mermaid
flowchart TD
    START((START)) --> load_memory["load_memory\nRead 3-Tier LangGraph SqliteStore"]
    load_memory --> intake["intake_and_assess\nClarityAssessment + Context Chain"]
    intake -->|"ambiguous"| pause1["clarify_with_user\nHITL Pause #1: interrupt()"]
    pause1 -->|"Command(resume=answers)"| apply_clar["apply_clarifications\nMerge answers / defaults + enqueue choices"]
    apply_clar --> plan["plan_search\nStructured SearchPlan"]
    intake -->|"clear"| plan

    plan -->|"require_plan_approval=True"| pause2["approve_search_plan\nHITL Pause #2: interrupt()"]
    pause2 -->|"Command(resume=approved/edited)"| fetch_llm
    plan -->|"auto-approve"| fetch_llm

    fetch_llm["fetch_planner_llm\nBound @tool Jobs APIs"] -->|"has tool_calls"| tools["jobs_tool_node\nEnforce plan + content_and_artifact"]
    tools --> fetch_llm
    fetch_llm -->|"done or budget reached"| dedupe["dedupe_and_filter\nURL + level-safe dedupe -> P001..PNNN"]

    dedupe -->|"too few & retry_count < 2"| broaden["broaden_search\nWiden titles / geo / date window"]
    broaden --> fetch_llm
    dedupe -->|"enough OR retries == 2\nLangGraph Send() API"| batch["analyze_batch × N\nParallel LLM extraction (30/batch)"]
    dedupe -->|"0 postings"| merge

    batch --> merge["merge_and_compute_metrics\nExact P25/P50/P75 + once-per-posting skills"]
    merge --> synth["synthesize_brief\nPydantic MarketBrief + JSON & Markdown"]
    synth --> save_mem["save_memory\nDrain memory_queue -> SqliteStore"]
    save_mem --> END((END))
```

---

## Typed State Schema (`ScoutState`)

Every field in [`src/scout/models/state.py`](src/scout/models/state.py) is strictly typed and JSON-serializable for `SqliteSaver` checkpointing:

| Field Group | Fields & Reducers | Purpose |
|---|---|---|
| **Identity & Control** | `run_id`, `user_id`, `raw_request`, `require_plan_approval` | Thread metadata, user namespace key, and Pause #2 toggle. |
| **Layered Context Memory** | `memory_context`, `context_chain: Annotated[list, context_chain_reducer]`, `memory_queue: Annotated[list, memory_queue_reducer]`, `memory_commits` | Hydrated 3-tier Store snapshot, node-by-node FIFO working context (24 frames + rolling `#0 context_digest`), and transactional long-term write buffer. |
| **Intake & HITL Pause #1** | `parsed_request`, `clarity_assessment`, `is_clear`, `pending_questions`, `clarification_answers`, `clarification_qa_log`, `clarification_handled` | Clarity routing decision, 1–3 targeted questions, and captured answers for Run Notes. |
| **Planning & Tool Calling** | `search_plan`, `plan_approved`, `fetch_messages: Annotated[list, add_messages]`, `tool_calls_in_attempt`, `total_tool_calls`, `raw_postings`, `deduped_postings`, `duplicates_removed`, `retry_count`, `broadening_history`, `api_warnings` | Editable plan, bounded tool-calling conversation (pruned via `RemoveMessage` on retry), deduplicated postings (`P001..PNNN`), and retry cap tracking (`<= 2`). |
| **Parallel Map-Reduce** | `batch_results: Annotated[list, operator.add]`, `computed_metrics` | Concurrent `Send("analyze_batch")` worker collector and deterministic `ComputedMarketMetrics`. |
| **Output & Audit** | `market_brief`, `brief_json`, `brief_markdown`, `assumptions`, `llm_fallbacks`, `node_trace` | Validated Pydantic `MarketBrief`, rendered outputs, and full failure/assumption audit trail. |

---

## Layered Context Memory Flow

The agent coordinates **short-term working memory** and **long-term SQLite persistence** using LangGraph's built-in primitives (`SqliteSaver` + `langgraph.store.sqlite.SqliteStore`):

```text
[1. READ: load_memory]  ──▶  [2. CHAIN: context_chain]  ──▶  [3. QUEUE: memory_queue]  ──▶  [4. COMMIT: save_memory]
 Hydrates user choices        Node-by-node FIFO frames        Buffers new user choices        Drains queue atomically
 from SqliteStore             fed to downstream prompts       (safe if paused/aborted)        into SqliteStore for Run 2+
```

- **Tier 1 · User Preferences (`users/{id}/preferences`):** Currency, pay period, and work mode — auto-applied on future runs when omitted.
- **Tier 2 · Episodic Brief History (`users/{id}/runs`):** Compact summaries of completed briefs, recalled via geo/role synonym matching (`SWE` <-> `Software Engineer`, `Dallas` <-> `Texas`, `Bengaluru` <-> `Bangalore`) to compute deterministic cross-run market deltas (`volume_delta`, `median_salary_delta_pct`) without ever mixing historical counts into current statistics.
- **Tier 3 · Confirmed Term Choices (`users/{id}/disambiguations`):** Only shorthand terms explicitly clarified by the user at Pause #1 (e.g., `"engineer" -> Software Engineer`), surfaced as the #1 option next time and removable anytime via the UI or `DELETE /api/memory/{user_id}/disambiguations/{term}`.

---

## Confidence Tags & Hiring Outlook Rubric

| Dimension | `High` | `Medium` | `Low` |
|---|---|---|---|
| **Demand & Volume** | `>= 30` relevant postings | `10–29` relevant postings | `< 10` relevant postings |
| **Skills** | `>= 25` relevant postings & top skill in `>= 5` | `8–24` relevant & top skill in `>= 2` | `< 8` relevant postings |
| **Compensation** | `>= 15` employer-disclosed salaries **and** `>= 20%` disclosure | `5–14` disclosed (or `>= 15` with `< 20%` disclosure) | `< 5` employer-disclosed salaries |

- **Pay Transparency Accuracy:** Adzuna's estimated salaries (`salary_is_predicted="1"`) are **strictly excluded** from employer disclosure rate and percentiles (e.g., excluding 165 predicted estimates from 214 Austin postings to report the true 22.9% employer disclosure rate). Hourly (`*2080`), daily (`*260`), monthly (`*12`), Indian **LPA** (`*100,000 INR`), and cross-currency salaries normalize cleanly into one target currency and period, while spam outliers are rejected.
- **Hiring Outlook:** Exactly one of `Favourable`, `Competitive`, or `Hard to fill` per brief with a one-line evidence-backed reason grounded in active volume, 7-day freshness, employer concentration, seniority mix, and pay disclosure.

---

## Committed Live Sample Runs (`samples/`)

Generated against live **Adzuna** + **Gemini 2.5 Flash** APIs via [`scripts/generate_samples.py`](scripts/generate_samples.py) (zero untraceable posting IDs):

| Scenario | Input Request | HITL Flow | Funnel & Parallel `Send()` | Verified Highlights | Artifacts |
|---|---|---|---|---|---|
| **Clear Request** | `Data Analyst, Bangalore` | Skipped Pause #1 | 50 fetched -> 1 deduped -> **49 analysed** across **2 batches** | Median **₹1,450,000/yr (14.5 LPA)**, P25–P75 ₹11.0–15.5 LPA, 14.3% disclosed, **Competitive** | [`brief.md`](samples/clear_data_analyst_bangalore/brief.md) · [`brief.json`](samples/clear_data_analyst_bangalore/brief.json) · [`run_metadata.json`](samples/clear_data_analyst_bangalore/run_metadata.json) |
| **Ambiguous (`>200`)** | `Engineer, Texas` | Pause #1 (2 Qs -> Software Engineer, Austin TX) + Pause #2 (target -> 250) | 250 fetched -> 36 deduped -> **214 analysed** across **8 batches** | Median **$162,500/yr** (P25 $135k–P75 $198k), 49 disclosed (22.9%), **165 Adzuna predicted excluded**, **Competitive** | [`brief.md`](samples/ambiguous_engineer_texas/brief.md) · [`brief.json`](samples/ambiguous_engineer_texas/brief.json) · [`run_metadata.json`](samples/ambiguous_engineer_texas/run_metadata.json) |

---

## Quick Start (60 Seconds)

### Prerequisites
- Python **3.11+** (tested on **3.12.2**) and [`uv`](https://docs.astral.sh/uv/) (or `pip`)
- `GEMINI_API_KEY` (Google AI Studio) and free Adzuna keys (`ADZUNA_APP_ID`, `ADZUNA_APP_KEY` from [developer.adzuna.com](https://developer.adzuna.com/))
  - *(Optional)* `ANTHROPIC_API_KEY` for tertiary cross-provider failover and `RAPIDAPI_KEY` for JSearch. Free no-key public tools (Remotive & The Muse) work out of the box.

### 1. Install & Configure
```bash
git clone https://github.com/vakrahul/talent-market-scout.git
cd talent-market-scout

# Recommended: fast reproducible install with uv
uv sync --python 3.12 --extra dev
# Or with pip: python -m venv .venv && pip install -e ".[dev]"

cp .env.example .env
# Edit .env with your keys (NEVER commit .env)
```

### 2. Run the Web UI & FastAPI Server
```bash
uv run scout serve --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000
```

**REST API Endpoints:**
- `POST /api/runs` — start a new thread (`status: "paused"` with interrupt payload or `"completed"` with brief)
- `POST /api/runs/{thread_id}/resume` — resume a paused run via `Command(resume=...)`
- `GET /api/runs/{thread_id}` — inspect checkpointed state, `context_chain`, `memory_queue`, and `memory_commits`
- `GET / PUT / DELETE /api/memory/{user_id}` — inspect, update preferences, or reset LangGraph `SqliteStore` memory
- `DELETE /api/memory/{user_id}/disambiguations/{term}` — remove an individual saved term choice
- `GET /api/graph/mermaid` · `GET /api/health`

### 3. Run via Interactive CLI
```bash
# Clear request (straight through)
uv run scout run "Data Analyst, Bangalore" --skip-plan-approval --out ./output/bangalore

# Ambiguous request (Pause #1 clarification + Pause #2 plan edit)
uv run scout run "Engineer, Texas" --user csm-demo --out ./output/texas

# Inspect / reset 3-tier SqliteStore memory or print live compiled Mermaid diagram
uv run scout memory --user csm-demo
uv run scout memory --user csm-demo --clear
uv run scout mermaid
```

### 4. Run Automated Tests & Linter (Offline, 0 API Calls)
```bash
uv run pytest -v
uv run ruff check src tests scripts
```

### 5. Deploy via Docker (CloudPe VPS or Google Cloud Run)
```bash
# CloudPe VPS / any Docker host (durable SQLite volume mounted at ./data)
docker compose up --build -d
# App listens on port 8080
```

---

## Project Layout

```text
src/scout/
├── config.py                  # Pydantic Settings (.env + env vars)
├── service.py                 # Shared thread runner, interrupt inspector & Memory facade
├── cli.py                     # Typer + Rich interactive CLI
├── models/
│   ├── schemas.py             # Pydantic v2 models (request, plan, batch, metrics, brief, memory)
│   └── state.py               # Typed ScoutState & BatchWorkerState with explicit reducers
├── memory/
│   ├── context_chain.py       # Short-term FIFO Context Chain (+ rolling digest) & Memory Write Queue
│   └── store.py               # Official LangGraph SqliteStore / InMemoryStore 3-tier service + deltas
├── llm/client.py              # Gemini primary -> Gemini secondary -> Claude failover + 429 pacing
├── tools/
│   ├── cache.py               # SQLite TTL HTTP cache & per-provider rate limiter
│   └── jobs_api.py            # @tool(response_format="content_and_artifact") jobs API wrappers
├── analytics/
│   ├── dedupe.py              # URL + level-safe deduplicator -> P001..PNNN IDs
│   ├── salary.py              # Multi-currency, hourly/monthly/LPA normalizer & predicted-pay guard
│   ├── skills.py              # Cycle-free canonicalizer counting each skill once per posting
│   └── metrics.py             # Exact percentiles, salary histogram buckets, employers & confidence tags
├── graph/
│   ├── prompts.py             # Grounded system prompts for each reasoning node
│   ├── fallbacks.py           # Deterministic rule-based fallbacks when every LLM is unavailable
│   ├── nodes.py               # Single-responsibility LangGraph nodes
│   ├── routing.py             # Conditional edges + LangGraph Send() parallel batch fan-out
│   └── builder.py             # StateGraph compilation with SqliteSaver + SqliteStore
├── renderers/markdown.py      # Executive Joveo CSM Markdown brief renderer
├── api/app.py                 # FastAPI backend (runs, resume, memory CRUD, health, mermaid)
└── web/index.html             # Joveo split-pane Paper UI + live Context Memory Flow panel
```

---

## Known Limitations

- **Truncated Adzuna descriptions (~500 chars):** Adzuna returns description previews rather than full job descriptions, so skills listed lower in a posting can be missed (~10% of postings yield zero extracted skills, and closely related phrases like *Cloud* vs. *Cloud Infrastructure* may stay separate).
- **Free-tier API & LLM quotas:** Gemini's free tier (15 RPM) triggers `429 Retry-After` pacing on 8+ parallel `Send()` batches (~30–50s latency); Adzuna's evaluation tier limits uncached calls (mitigated locally by `data/api_cache.sqlite`).
- **Static FX & base-pay approximations:** Currency conversions use static reference rates (`USD_PER_UNIT`) and a 2,080 hrs/yr factor, which approximate total compensation when postings include equity/bonuses or contractor rates.
- **Aggregator geography & agency listings:** Adzuna's location radius includes surrounding suburbs (e.g., Bee Cave / Travis County for Austin), and staffing agencies masking client names reduce employer-concentration precision.
