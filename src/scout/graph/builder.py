"""LangGraph StateGraph assembly with Checkpointer and persistent 3-Tier Store."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore

from scout.config import Settings, get_settings
from scout.graph.nodes import ScoutNodes
from scout.graph.routing import (
    make_route_after_dedupe,
    route_after_fetch_planner,
    route_after_intake,
    route_after_plan,
)
from scout.llm.client import LLMRouter
from scout.memory.store import create_memory_store
from scout.models.state import ScoutState


def build_scout_graph(
    llm_router: LLMRouter | None = None,
    settings: Settings | None = None,
    tools: list[Any] | None = None,
) -> StateGraph:
    """Build the uncompiled LangGraph StateGraph for the Talent Market Scout Agent."""
    cfg = settings or get_settings()
    nodes = ScoutNodes(llm_router=llm_router, settings=cfg, tools=tools)

    builder = StateGraph(ScoutState)

    # Register all nodes
    builder.add_node("load_memory", nodes.load_memory)
    builder.add_node("intake_and_assess", nodes.intake_and_assess)
    builder.add_node("clarify_with_user", nodes.clarify_with_user)
    builder.add_node("apply_clarifications", nodes.apply_clarifications)
    builder.add_node("plan_search", nodes.plan_search)
    builder.add_node("approve_search_plan", nodes.approve_search_plan)
    builder.add_node("fetch_planner_llm", nodes.fetch_planner_llm)
    builder.add_node("jobs_tool_node", nodes.jobs_tool_node)
    builder.add_node("dedupe_and_filter", nodes.dedupe_and_filter)
    builder.add_node("broaden_search", nodes.broaden_search)
    builder.add_node("analyze_batch", nodes.analyze_batch)
    builder.add_node("merge_and_compute_metrics", nodes.merge_and_compute_metrics)
    builder.add_node("synthesize_brief", nodes.synthesize_brief)
    builder.add_node("save_memory", nodes.save_memory)

    # Entry & Intake
    builder.add_edge(START, "load_memory")
    builder.add_edge("load_memory", "intake_and_assess")

    # Conditional Decision #1: Clarify (HITL Pause #1) vs. Skip directly to planning
    builder.add_conditional_edges(
        "intake_and_assess",
        route_after_intake,
        {
            "clarify_with_user": "clarify_with_user",
            "plan_search": "plan_search",
        },
    )
    builder.add_edge("clarify_with_user", "apply_clarifications")
    builder.add_edge("apply_clarifications", "plan_search")

    # Optional HITL Pause #2: Review/edit search plan before live jobs API calls
    builder.add_conditional_edges(
        "plan_search",
        route_after_plan,
        {
            "approve_search_plan": "approve_search_plan",
            "fetch_planner_llm": "fetch_planner_llm",
        },
    )
    builder.add_edge("approve_search_plan", "fetch_planner_llm")

    # Autonomous Tool-Calling Sub-loop (bounded budget)
    builder.add_conditional_edges(
        "fetch_planner_llm",
        route_after_fetch_planner,
        {
            "jobs_tool_node": "jobs_tool_node",
            "dedupe_and_filter": "dedupe_and_filter",
        },
    )
    builder.add_edge("jobs_tool_node", "fetch_planner_llm")

    # Conditional Decision #2 + Parallel Send() Fan-Out
    builder.add_conditional_edges(
        "dedupe_and_filter",
        make_route_after_dedupe(cfg),
        ["broaden_search", "analyze_batch", "merge_and_compute_metrics"],
    )
    builder.add_edge("broaden_search", "fetch_planner_llm")

    # Parallel Fan-In -> Deterministic Reduce -> Synthesis -> Persist Memory
    builder.add_edge("analyze_batch", "merge_and_compute_metrics")
    builder.add_edge("merge_and_compute_metrics", "synthesize_brief")
    builder.add_edge("synthesize_brief", "save_memory")
    builder.add_edge("save_memory", END)

    return builder


def create_sqlite_checkpointer(db_path: str | Path) -> SqliteSaver:
    """Create a thread-safe SQLite checkpointer persisted on disk."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")
    saver = SqliteSaver(conn)
    saver.setup()
    return saver


def compile_scout_graph(
    llm_router: LLMRouter | None = None,
    settings: Settings | None = None,
    tools: list[Any] | None = None,
    checkpointer: Any | None = None,
    store: BaseStore | None = None,
    use_memory_backends: bool = False,
):
    """Compile the Talent Market Scout StateGraph with checkpointer and 3-tier Store."""
    cfg = settings or get_settings()
    builder = build_scout_graph(llm_router=llm_router, settings=cfg, tools=tools)

    if checkpointer is None:
        checkpointer = (
            MemorySaver()
            if use_memory_backends
            else create_sqlite_checkpointer(cfg.checkpoint_db_path)
        )
    if store is None:
        store = (
            create_memory_store(":memory:")
            if use_memory_backends
            else create_memory_store(cfg.memory_db_path)
        )

    compiled = builder.compile(checkpointer=checkpointer, store=store)
    return compiled, checkpointer, store
