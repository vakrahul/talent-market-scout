"""Shared orchestration service used by both FastAPI and the CLI.

Wraps the compiled LangGraph StateGraph to provide clean thread management,
HITL interrupt inspection, Command(resume=...) continuation, and 3-tier Memory CRUD.
"""

from __future__ import annotations

import uuid
from typing import Any

from langgraph.store.base import BaseStore
from langgraph.types import Command

from scout.config import Settings, get_settings
from scout.graph.builder import compile_scout_graph
from scout.llm.client import LLMRouter
from scout.memory.store import ContextMemoryService


def _extract_interrupt_payload(graph: Any, config: dict[str, Any], invoke_result: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Reliably extract pending LangGraph interrupt() payload from invoke result or checkpoint state."""
    if isinstance(invoke_result, dict) and invoke_result.get("__interrupt__"):
        interrupts = invoke_result["__interrupt__"]
        if interrupts:
            first = interrupts[0]
            val = getattr(first, "value", first)
            return val if isinstance(val, dict) else {"value": val}

    snapshot = graph.get_state(config)
    if snapshot and getattr(snapshot, "tasks", None):
        for task in snapshot.tasks:
            task_interrupts = getattr(task, "interrupts", None) or []
            if task_interrupts:
                val = getattr(task_interrupts[0], "value", task_interrupts[0])
                return val if isinstance(val, dict) else {"value": val}
    return None


class ScoutService:
    """High-level facade around the compiled Talent Market Scout LangGraph."""

    def __init__(
        self,
        settings: Settings | None = None,
        llm_router: LLMRouter | None = None,
        tools: list[Any] | None = None,
        use_memory_backends: bool = False,
    ) -> None:
        self.settings = settings or get_settings()
        self.graph, self.checkpointer, self.store = compile_scout_graph(
            llm_router=llm_router,
            settings=self.settings,
            tools=tools,
            use_memory_backends=use_memory_backends,
        )
        self.memory = ContextMemoryService(self.store)

    def _format_response(
        self,
        thread_id: str,
        invoke_result: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = self.graph.get_state(config)
        values: dict[str, Any] = dict(snapshot.values) if (snapshot and snapshot.values) else dict(invoke_result or {})
        interrupt_payload = _extract_interrupt_payload(self.graph, config, invoke_result)

        status = "paused" if interrupt_payload is not None else "completed"
        return {
            "thread_id": thread_id,
            "run_id": values.get("run_id"),
            "user_id": values.get("user_id", "default"),
            "status": status,
            "interrupt": interrupt_payload,
            "parsed_request": values.get("parsed_request"),
            "search_plan": values.get("search_plan"),
            "node_trace": values.get("node_trace") or [],
            "context_chain": values.get("context_chain") or [],
            "memory_queue": values.get("memory_queue") or [],
            "memory_commits": values.get("memory_commits") or [],
            "market_brief": values.get("market_brief"),
            "brief_markdown": values.get("brief_markdown"),
            "brief_json": values.get("brief_json"),
            "memory_context": values.get("memory_context"),
        }

    def start_run(
        self,
        raw_request: str,
        user_id: str = "default",
        require_plan_approval: bool = True,
        thread_id: str | None = None,
    ) -> dict[str, Any]:
        tid = thread_id or f"thread_{uuid.uuid4().hex[:12]}"
        config = {"configurable": {"thread_id": tid}}
        initial_state = {
            "raw_request": raw_request.strip(),
            "user_id": (user_id or "default").strip() or "default",
            "require_plan_approval": require_plan_approval,
        }
        result = self.graph.invoke(initial_state, config=config)
        return self._format_response(tid, result)

    def resume_run(self, thread_id: str, resume_payload: Any) -> dict[str, Any]:
        config = {"configurable": {"thread_id": thread_id}}
        result = self.graph.invoke(Command(resume=resume_payload), config=config)
        return self._format_response(thread_id, result)

    def get_run(self, thread_id: str) -> dict[str, Any] | None:
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = self.graph.get_state(config)
        if not snapshot or not snapshot.values:
            return None
        return self._format_response(thread_id)

    def get_mermaid_diagram(self) -> str:
        return self.graph.get_graph().draw_mermaid()

    def get_store(self) -> BaseStore:
        return self.store
