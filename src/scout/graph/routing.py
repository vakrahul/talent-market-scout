"""Explicit LangGraph conditional routing functions & parallel Send() fan-out."""

from __future__ import annotations

import math
from typing import Literal

from langgraph.types import Send

from scout.config import Settings, get_settings
from scout.models.state import ScoutState


def route_after_intake(state: ScoutState) -> Literal["clarify_with_user", "plan_search"]:
    """Decision #1: Pause for user clarification if ambiguous, else go straight to planning."""
    if not state.get("is_clear", True) and state.get("pending_questions"):
        return "clarify_with_user"
    return "plan_search"


def route_after_plan(state: ScoutState) -> Literal["approve_search_plan", "fetch_planner_llm"]:
    """Optional HITL Pause #2: Let the user inspect/edit the search plan before API calls."""
    if state.get("require_plan_approval", True):
        return "approve_search_plan"
    return "fetch_planner_llm"


def route_after_fetch_planner(
    state: ScoutState,
) -> Literal["jobs_tool_node", "dedupe_and_filter"]:
    """Tool-calling sub-loop edge: execute requested @tool calls or exit to deduplication."""
    messages = state.get("fetch_messages") or []
    if not messages:
        return "dedupe_and_filter"
    last_msg = messages[-1]
    tool_calls = getattr(last_msg, "tool_calls", None) or []
    if tool_calls:
        return "jobs_tool_node"
    return "dedupe_and_filter"


def make_route_after_dedupe(settings: Settings | None = None):
    """Factory for Decision #2 + Parallel Batch Fan-Out via LangGraph Send() API.

    - If unique postings < min_relevant_postings AND retry_count < max_search_retries (2):
        route to `broaden_search`.
    - Else if 0 postings remain:
        route directly to `merge_and_compute_metrics` (graceful empty-market brief).
    - Else:
        fan out postings into parallel `Send("analyze_batch", ...)` workers!
    """
    cfg = settings or get_settings()

    def route_after_dedupe(state: ScoutState) -> str | list[Send]:
        deduped = state.get("deduped_postings") or []
        plan = state.get("search_plan") or {}
        retry_count = int(state.get("retry_count") or 0)
        min_needed = int(plan.get("min_relevant_postings") or cfg.min_relevant_postings)
        target_cap = int(plan.get("target_postings") or 100)
        threshold = min(min_needed, target_cap)

        if len(deduped) < threshold and retry_count < cfg.max_search_retries:
            return "broaden_search"

        if not deduped:
            return "merge_and_compute_metrics"

        # Split postings into balanced batches and dispatch concurrently via Send()
        batch_size = max(5, cfg.batch_size)
        total_batches = math.ceil(len(deduped) / batch_size)
        parsed = state.get("parsed_request") or {}

        sends: list[Send] = []
        for idx in range(total_batches):
            chunk = deduped[idx * batch_size : (idx + 1) * batch_size]
            sends.append(
                Send(
                    "analyze_batch",
                    {
                        "batch_index": idx,
                        "total_batches": total_batches,
                        "target_role": plan.get("canonical_title") or parsed.get("role", ""),
                        "target_location": plan.get("location") or parsed.get("location", ""),
                        "seniority": parsed.get("seniority", "any"),
                        "postings": chunk,
                    },
                )
            )
        return sends

    return route_after_dedupe
