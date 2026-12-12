# Talent Market Scout Agent — 1-Page Technical Write-Up

## 1. Architecture: Graph, State & Memory Design
The agent is built as an explicit **14-node LangGraph `StateGraph`** (`ScoutState` in `src/scout/models/state.py`) persisted with `SqliteSaver` and paired with a SQLite-backed **LangGraph `BaseStore`**.

```
START -> load_memory -> intake_and_assess ─(ambiguous)─> clarify_with_user [PAUSE #1] -> apply_clarifications ─┐
                                         └─(clear)──────────────────────────────────────────────────────────────┴─> plan_search
plan_search ─(approval on)─> approve_search_plan [PAUSE #2] ─┐
            └(auto-approve)──────────────────────────────────┴─> [fetch_planner_llm <-> jobs_tool_node] -> dedupe_and_filter
dedupe_and_filter ─(<threshold & retries < 2)─> broaden_search ──> fetch_planner_llm
                  └(enough OR retries == 2)───> Send("analyze_batch") × N -> merge_and_compute_metrics -> synthesize_brief -> save_memory -> END
```

**Why we structured it this way:**
- **Map-Reduce (`Send` API) + deterministic math instead of LLM summarization:** Averaging medians across batches is mathematically invalid, and LLMs miscount skills over 200+ postings. Parallel `Send("analyze_batch", ...)` workers use the LLM only for what LLMs excel at—relevance filtering, per-posting skill extraction, work-mode classification, and unstructured pay quotes. A deterministic reducer (`merge_and_compute_metrics`) then computes exact P25/Median/P75 percentiles, excludes Adzuna's `salary_is_predicted=1` estimates from employer disclosure rates, normalizes hourly/monthly/INR-LPA/FX pay into one currency/period, canonicalizes skill variants counted **at most once per `posting_id`**, and links every insight back to verifiable posting IDs.
- **Token-efficient tool calling (`content_and_artifact`):** Four real LangChain `@tool`s (`search_adzuna_jobs`, `search_jsearch_jobs`, `search_remotive_jobs`, `search_muse_jobs`) return compact ~300-token summaries to the LLM (`content`) while passing full posting objects in `ToolMessage.artifact`. This prevents 200+ postings from overflowing the tool-calling context window, while `jobs_tool_node` enforces the approved plan's `date_range_days` and `country_code` and caps tool calls per attempt.
- **Layered context memory (short-term chain + transactional long-term queue):**
  1. **Context Chain (`context_chain`):** A bounded FIFO queue (`MAX_CONTEXT_FRAMES = 24`) where every node appends a stamped decision frame (`seq`, `node`, `summary`, `facts`); downstream LLM prompts read the chain so reasoning builds node by node.
  2. **Memory Write Queue (`memory_queue`) + Built-in LangGraph `SqliteStore`:** Nodes enqueue user preference and confirmed disambiguation events rather than writing mid-run. Only the terminal `save_memory` node drains the queue into LangGraph's native `langgraph.store.sqlite.SqliteStore` across three user-choice namespaces (`preferences`, `runs`, `disambiguations`), so paused or abandoned runs never pollute long-term memory.
- **Resilience without crashes:** `LLMRouter` chains `gemini-2.5-flash` -> `gemini-3.8-flash` -> Claude with retries and `429 Retry-After` pacing. If *every* model is unavailable, every reasoning node degrades to a deterministic rule-based fallback (`src/scout/graph/fallbacks.py`) and logs the fallback in `run_notes`.

## 2. Human-in-the-Loop (HITL)
The graph supports **two explicit pauses**, both implemented with LangGraph's `interrupt()` and resumed on the same `thread_id` via `Command(resume=...)`:
1. **Pause #1 (`clarify_with_user`):** Triggered only when `intake_and_assess` flags the request as ambiguous (e.g., *"Engineer, Texas"*). Clear requests (e.g., *"Data Analyst, Bangalore"*) skip this node via conditional edge. If the user supplies vague or blank answers (`"idk"`, `"whatever"`), `apply_clarifications` never loops—it applies the question's documented default and records every assumption in `run_notes`.
2. **Pause #2 (`approve_search_plan`, toggleable):** Lets the CSM inspect or edit title variants, location, date window, target posting volume, or currency before live API calls execute.

**Replay-safety detail:** Because LangGraph replays an interrupted node from the top upon `Command(resume=...)`, all LLM calls live in `intake_and_assess` and `plan_search`, while `clarify_with_user` and `approve_search_plan` are pure interrupt nodes. Resuming never duplicates LLM calls or double-writes memory.

## 3. Failure Modes (Honest Assessment)
- **Truncated API snippets limit skill recall:** Adzuna returns ~500-character description previews rather than full job descriptions. As a result, technical tools listed lower in a posting are missed (~10% of analyzed postings yield zero extracted skills, and near-synonyms like *Cloud* vs. *Cloud Infrastructure* occasionally remain separate until canonicalized).
- **Free-tier API & LLM rate limits:** Under heavy `>200`-posting parallel `Send()` fan-out, Gemini's free-tier 15 RPM limit triggers `429` pacing, stretching latency to ~40–60s; Adzuna's evaluation tier caps uncached calls (mitigated via a persistent SQLite HTTP cache).
- **Static FX & base-pay approximations:** Cross-currency normalization uses static reference FX rates (`USD_PER_UNIT`) and a 2,080 hrs/yr factor, which cannot capture equity/bonus packages or contractor overhead.
- **Aggregator noise:** Adzuna's metro radius includes surrounding suburbs (e.g., Bee Cave for Austin), and staffing agencies that mask client names reduce employer-concentration accuracy.

## 4. What's Next
With more time, I would: (1) enrich postings from public employer ATS feeds (Greenhouse/Lever) to extract skills from full JDs rather than 500-char snippets; (2) add semantic vector indexing on the LangGraph `Store` for cross-run market-delta retrieval; (3) replace static FX tables with cached daily FX rates and separate total-comp equity mentions; (4) stream live node-by-node SSE progress to the Web UI; and (5) build a golden-set evaluation suite measuring relevance precision, skill F1, and salary-extraction accuracy across 10 diverse roles and geographies.
