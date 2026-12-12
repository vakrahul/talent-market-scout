"""Typed LangGraph StateGraph schemas with explicit reducers.

Every field in ScoutState is documented and JSON-serializable so SqliteSaver
checkpointing and interrupt()/Command(resume=...) work cleanly across requests.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from scout.memory.context_chain import context_chain_reducer, memory_queue_reducer


class ScoutState(TypedDict, total=False):
    """Primary typed graph state for the Talent Market Scout Agent."""

    # --- Identity & User Input ---
    run_id: str
    user_id: str
    raw_request: str
    require_plan_approval: bool

    # --- 3-Tier Context Memory (hydrated from LangGraph Store) ---
    memory_context: dict[str, Any]

    # --- Short-term Context Chain (node-by-node working memory, bounded FIFO queue) ---
    # Every node pushes one compact frame; downstream LLM prompts receive the rendered chain.
    context_chain: Annotated[list[dict[str, Any]], context_chain_reducer]

    # --- Long-term Memory Write Queue (committed once by save_memory) ---
    # Nodes enqueue preference/disambiguation/skill_alias events instead of writing the Store
    # mid-run, so paused/abandoned/crashed runs never pollute long-term memory.
    memory_queue: Annotated[list[dict[str, Any]], memory_queue_reducer]
    memory_commits: list[dict[str, Any]]

    # --- Step 1 & Step 2: Intake & HITL Pause #1 (Clarification) ---
    parsed_request: dict[str, Any]
    clarity_assessment: dict[str, Any]
    is_clear: bool
    pending_questions: list[dict[str, Any]]
    clarification_answers: dict[str, str]
    clarification_qa_log: list[dict[str, Any]]
    clarification_handled: bool

    # --- Step 3: Search Plan, HITL Pause #2 & Tool-Calling Fetch Loop ---
    search_plan: dict[str, Any]
    plan_approved: bool
    fetch_messages: Annotated[list[AnyMessage], add_messages]
    tool_calls_in_attempt: int
    total_tool_calls: int
    raw_postings: list[dict[str, Any]]
    deduped_postings: list[dict[str, Any]]
    duplicates_removed: int
    retry_count: int
    broadening_history: list[str]
    api_warnings: list[str]

    # --- Step 4: Parallel Batch Analysis via LangGraph Send() API ---
    # Annotated reducer collects concurrent BatchAnalysisResult dicts from all Send() workers.
    batch_results: Annotated[list[dict[str, Any]], operator.add]
    computed_metrics: dict[str, Any]

    # --- Step 5: Structured Brief Output & Run Audit Trail ---
    market_brief: dict[str, Any]
    brief_json: str
    brief_markdown: str
    assumptions: list[str]
    llm_fallbacks: list[str]
    node_trace: list[dict[str, Any]]


class BatchWorkerState(TypedDict):
    """Isolated payload passed to each parallel `analyze_batch` worker via LangGraph Send()."""

    batch_index: int
    total_batches: int
    target_role: str
    target_location: str
    seniority: str
    postings: list[dict[str, Any]]
