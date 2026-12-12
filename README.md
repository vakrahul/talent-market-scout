# Talent Market Scout Agent

A human-in-the-loop AI recruitment intelligence agent built with **LangGraph** and **LangChain**. Given a hiring request, it clarifies ambiguity when needed, plans and executes real jobs API searches via tool calling, analyzes large posting sets (`>200`) in parallel using LangGraph's `Send` API, computes deterministic traceable market metrics, and outputs a client-ready **Talent Market Brief** in both **JSON** and **Markdown**.

---

## Highlights & Assessment Coverage

- **Explicit LangGraph `StateGraph`** with typed `ScoutState` and `BatchWorkerState` schemas ([`src/scout/models/state.py`](src/scout/models/state.py), [`src/scout/graph/builder.py`](src/scout/graph/builder.py)).
- **Two Human-in-the-Loop Pauses** via `interrupt()` + `Command(resume=...)` backed by a persistent `SqliteSaver` checkpointer:
  1. **Pause #1 (`clarify_with_user`)**: pauses only on ambiguous requests (e.g., *"Engineer, Texas"*) with 1–3 targeted questions; clear requests (e.g., *"Data Analyst, Bangalore"*) skip directly to planning. Vague/blank answers never loop—sensible defaults are applied and documented in Run Notes.
  2. **Pause #2 (`approve_search_plan`, optional)**: lets the user review or edit title variants, location, date window, target postings, or currency before live API calls execute.
  - LLM reasoning nodes are strictly separated from `interrupt()` nodes so resuming never replays or duplicates LLM calls.
- **Conditional Routing & Retry Guardrail**:
  - `route_after_intake`: clarify vs. skip directly to planning.
  - `route_after_dedupe`: broaden search and retry (**strictly capped at 2 retries**) when unique postings fall below threshold, then proceed gracefully—even with 0 postings.
- **Autonomous Jobs API Tool Calling (`@tool` + `content_and_artifact`)**:
  - Four real public LangChain `@tool`s (`search_adzuna_jobs`, `search_jsearch_jobs`, `search_remotive_jobs`, `search_muse_jobs`) bound to the model.
  - Compact ~300-token summaries return to the LLM (`content`) while full posting payloads flow via `ToolMessage.artifact`, keeping tool-calling context lean even at 250+ postings.
  - Plan arguments (`date_range_days`, `country_code`) are enforced in `jobs_tool_node`, and a SQLite HTTP cache + rate-limit backoff protects free-tier quotas.
- **Parallel Batch Map-Reduce (`>200` Postings via LangGraph `Send` API)**:
  - Splits postings into batches of 30 dispatched concurrently with `Send("analyze_batch", ...)`.
  - **Map (LLM)**: per-posting relevance filtering, skill extraction, work mode, seniority, and unstructured pay quotes.
  - **Reduce (Deterministic Python)**: exact P25 / Median (P50) / P75 percentiles across the full distribution (avoiding the error of averaging batch medians), separation of Adzuna `salary_is_predicted=1` estimates from true employer-disclosed pay, multi-currency / hourly / monthly / Indian **LPA** normalization, and once-per-posting canonical skill counting (`Postgres` / `PostgreSQL` / `PSQL` -> `PostgreSQL`).
- **Layered Context Memory (Context Chain + Transactional Queue + Built-in LangGraph `SqliteStore`)**:
  - **Short-term Context Chain (`context_chain`)**: bounded FIFO queue (`MAX_CONTEXT_FRAMES = 24`) with lossless rolling compression (overflow folds into a pinned `#0 context_digest` frame so early preferences and clarifications are never lost) fed into downstream LLM prompts.
  - **Transactional Memory Write Queue (`memory_queue`)**: nodes enqueue user preference and confirmed term-choice events; only the terminal `save_memory` node drains the queue into LangGraph's built-in `langgraph.store.sqlite.SqliteStore` (`preferences`, `runs` with geo/role synonym recall & deterministic cross-run market deltas, and `disambiguations`), so paused or abandoned runs never pollute long-term memory.
- **Layered Resilience (Zero Crashes)**:
  - `LLMRouter` chains `gemini-2.5-flash` -> `gemini-3.8-flash` -> Anthropic Claude with retries and `429 Retry-After` pacing.
  - If *every* model is unavailable, every reasoning node degrades gracefully to deterministic rule-based fallbacks ([`src/scout/graph/fallbacks.py`](src/scout/graph/fallbacks.py)), logged transparently in `run_notes.llm_fallbacks`.
- **FastAPI Backend, Editorial Paper UI & CLI**: archival paper dossier interface (zero emojis) handling both HITL pauses, clickable evidence citations, JSON/Markdown export, and a sticky right-rail live Context Chain, Memory Write Queue, and 3-tier Store Inspector.

---

## Graph Architecture

```mermaid
flowchart TD
    START((START)) --> load_memory[load_memory\nHydrate 3-Tier LangGraph Store]
    load_memory --> intake[intake_and_assess\nClarityAssessment + Context Chain]
    intake -->|ambiguous| pause1[clarify_with_user\nHITL Pause #1: interrupt]
    pause1 -->|Command resume| apply_clar[apply_clarifications\nMerge answers + enqueue memory]
    apply_clar --> plan[plan_search\nStructured SearchPlan]
    intake -->|clear| plan

    plan -->|require_plan_approval=True| pause2[approve_search_plan\nHITL Pause #2: interrupt]
    pause2 -->|Command resume| fetch_llm
    plan -->|auto-approve| fetch_llm

    fetch_llm[fetch_planner_llm\nBound @tool jobs APIs] -->|tool_calls| tools[jobs_tool_node\nEnforce plan + content_and_artifact]
    tools --> fetch_llm
    fetch_llm -->|done or budget reached| dedupe[dedupe_and_filter\nURL + level-safe dedupe -> P001..PNNN]

    dedupe -->|too few & retry < 2| broaden[broaden_search\nWiden titles/geo/dates]
    broaden --> fetch_llm
    dedupe -->|enough or retries == 2\nLangGraph Send API| batch[analyze_batch × N\nParallel LLM extraction]
    dedupe -->|0 postings| merge

    batch --> merge[merge_and_compute_metrics\nExact P25/P50/P75 + once-per-posting skills]
    merge --> synth[synthesize_brief\nPydantic MarketBrief + JSON/Markdown]
    synth --> save_mem[save_memory\nDrain memory_queue -> LangGraph Store]
    save_mem --> END((END))
```

---

## Confidence Tag Thresholds & Hiring Outlook

| Dimension | `High` | `Medium` | `Low` |
|---|---|---|---|
| **Demand & Volume** | `>= 30` relevant postings | `10–29` relevant postings | `< 10` relevant postings |
| **Skills** | `>= 25` relevant postings & top skill in `>= 5` | `8–24` relevant & top skill in `>= 2` | `< 8` relevant postings |
| **Compensation** | `>= 15` employer-disclosed salaries **and** `>= 20%` disclosure rate | `5–14` disclosed (or `>= 15` with `< 20%` disclosure) | `< 5` employer-disclosed salaries |

- **Hiring Outlook** (`Favourable` / `Competitive` / `Hard to fill` — exactly one per brief with a one-line reason) combines posting volume, 7-day posting velocity, employer concentration, seniority mix, and pay transparency.
- **Traceability:** Every posting receives a stable ID (`P001`..`PNNN`), and every insight's count, confidence tag, and `sample_posting_ids` are programmatically verified against `ComputedMarketMetrics`.

---

## Quick Start (60 Seconds)

### Prerequisites
- Python **3.11+** (tested on **3.12.2**)
- [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`
- A Gemini API key (`GEMINI_API_KEY`) and free Adzuna API keys (`ADZUNA_APP_ID`, `ADZUNA_APP_KEY` from [developer.adzuna.com](https://developer.adzuna.com/))
  - *(Optional)* `ANTHROPIC_API_KEY` for cross-provider tertiary fallback and `RAPIDAPI_KEY` for JSearch. Free no-key public tools (Remotive & The Muse) work out of the box.

### 1. Install & Configure
```bash
git clone https://github.com/vakrahul/talent-market-scout.git
cd talent-market-scout

# Install with uv (or: python -m venv .venv && pip install -e ".[dev]")
uv sync --python 3.12 --extra dev

# Create local .env from template and add your keys (NEVER commit .env)
cp .env.example .env
```

### 2. Run via Interactive CLI
```bash
# Clear request (skips Pause #1, runs straight through)
uv run scout run "Data Analyst, Bangalore" --skip-plan-approval --out ./output/bangalore

# Ambiguous request (triggers Pause #1 clarification + Pause #2 plan review)
uv run scout run "Engineer, Texas" --user csm-demo --out ./output/texas

# Inspect or clear 3-tier LangGraph Store memory
uv run scout memory --user csm-demo
uv run scout memory --user csm-demo --clear

# Print live compiled LangGraph Mermaid diagram
uv run scout mermaid
```

### 3. Run the FastAPI Server & Minimal Web UI
```bash
uv run scout serve --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000
```

Key REST endpoints:
- `POST /api/runs` — start a new thread (returns `status: "paused"` with interrupt payload or `"completed"` with brief)
- `POST /api/runs/{thread_id}/resume` — resume a paused thread via `Command(resume=...)`
- `GET /api/runs/{thread_id}` — inspect checkpointed state, `context_chain`, and `memory_commits`
- `GET / PUT / DELETE /api/memory/{user_id}` — inspect, edit, or reset the 3-tier LangGraph `Store`
- `GET /api/graph/mermaid` — live compiled graph Mermaid definition

### 4. Run with Docker / Docker Compose (CloudPe VPS or Cloud Run)
```bash
docker compose up --build -d
# Runs on http://localhost:8080 with durable SQLite volume at ./data
```

### 5. Run the Automated Test Suite (Offline, 0 API calls)
```bash
uv run pytest -v
uv run ruff check src tests scripts
```

---

## Committed Sample Runs (`samples/`)

Generated against live **Adzuna** + **Gemini 2.5 Flash** APIs via [`scripts/generate_samples.py`](scripts/generate_samples.py):

| Sample Run | Request | HITL Pauses | Postings Funnel | Parallel `Send()` Batches | Key Result | Files |
|---|---|---|---|---|---|---|
| **Clear Request** | `Data Analyst, Bangalore` | Skipped Pause #1 | 50 fetched -> 1 deduped -> **49 analysed** | 2 batches | Median **₹1,450,000/yr (14.5 LPA)**, 14.3% disclosed, Competitive | [`brief.md`](samples/clear_data_analyst_bangalore/brief.md) · [`brief.json`](samples/clear_data_analyst_bangalore/brief.json) · [`run_metadata.json`](samples/clear_data_analyst_bangalore/run_metadata.json) |
| **Ambiguous Request (`>200`)** | `Engineer, Texas` | Pause #1 (2 Qs -> Software Engineer, Austin TX) + Pause #2 (target -> 250) | 250 fetched -> 36 deduped -> **214 analysed** | 8 batches | Median **$162,500/yr** (P25 $135k–P75 $198k), 49 disclosed (22.9%), 165 Adzuna predicted excluded | [`brief.md`](samples/ambiguous_engineer_texas/brief.md) · [`brief.json`](samples/ambiguous_engineer_texas/brief.json) · [`run_metadata.json`](samples/ambiguous_engineer_texas/run_metadata.json) |

See [`WRITEUP.md`](WRITEUP.md) for the concise 1-page architectural write-up.

---

## Project Layout

```text
src/scout/
├── config.py                  # Pydantic Settings (.env + env vars)
├── service.py                 # Shared thread runner, interrupt inspector & Memory facade
├── cli.py                     # Typer + Rich interactive CLI
├── models/
│   ├── schemas.py             # All Pydantic v2 schemas (request, plan, batch, metrics, brief, memory)
│   └── state.py               # Typed ScoutState & BatchWorkerState with explicit reducers
├── memory/
│   ├── context_chain.py       # Short-term FIFO Context Chain & transactional Memory Write Queue
│   └── store.py               # Durable SQLite-backed LangGraph BaseStore (3 namespaces)
├── llm/client.py              # Gemini primary -> Gemini secondary -> Claude failover + 429 pacing
├── tools/
│   ├── cache.py               # SQLite TTL HTTP cache & per-provider rate limiter
│   └── jobs_api.py            # @tool(response_format="content_and_artifact") jobs API wrappers
├── analytics/
│   ├── dedupe.py              # URL + level-safe deduplicator -> P001..PNNN IDs
│   ├── salary.py              # Multi-currency, hourly/monthly/LPA normalizer & predicted-pay guard
│   ├── skills.py              # Curated + Store-backed + LLM alias canonicalizer (once per posting)
│   └── metrics.py             # Deterministic percentiles, recency, employers & confidence tags
├── graph/
│   ├── prompts.py             # Grounded system prompts for each reasoning node
│   ├── fallbacks.py           # Rule-based fallbacks when every LLM is unavailable
│   ├── nodes.py               # Single-responsibility LangGraph nodes
│   ├── routing.py             # Conditional edges + LangGraph Send() parallel batch fan-out
│   └── builder.py             # StateGraph compilation with SqliteSaver + SqliteBackedStore
├── renderers/markdown.py      # Executive Joveo CSM Markdown brief renderer
├── api/app.py                 # FastAPI endpoints (runs, resume, memory CRUD, health, mermaid)
└── web/index.html             # Minimal interactive Web UI
```

---

## Known Limitations

- **Truncated Adzuna descriptions:** Adzuna returns ~500-character description snippets, so skills listed lower in a full JD are missed (roughly ~10% of postings yield zero extracted skills, and closely related terms like *Cloud* vs. *Cloud Infrastructure* can remain split until canonicalized).
- **Free-tier API & LLM quotas:** Gemini's free tier (15 RPM) adds pacing latency on 8+ parallel `Send()` batches; Adzuna's evaluation tier limits uncached requests (mitigated locally by `data/api_cache.sqlite`).
- **Static FX & base-pay normalization:** Currency conversions use static reference rates (`USD_PER_UNIT`) and a 2,080 hrs/yr factor, which approximate total compensation when postings include equity/bonuses or contractor rates.
- **Aggregator geography & agency listings:** Adzuna's location radius includes surrounding suburbs (e.g., Bee Cave / Travis County for Austin), and staffing-agency postings with masked employers reduce employer-concentration precision.
