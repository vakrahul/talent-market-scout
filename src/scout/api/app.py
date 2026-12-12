"""FastAPI server for Talent Market Scout Agent (HITL pauses + 3-Tier Memory + Web UI)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel, Field

from scout.config import get_settings
from scout.service import ScoutService
from scout.tools.jobs_api import get_available_jobs_tools

logger = logging.getLogger(__name__)

WEB_INDEX_PATH = Path(__file__).resolve().parent.parent / "web" / "index.html"


class StartRunRequest(BaseModel):
    request: str = Field(..., min_length=2, max_length=600)
    user_id: str = Field(default="default", min_length=1, max_length=64)
    require_plan_approval: bool = Field(default=True)


class ResumeRunRequest(BaseModel):
    resume: Any


class UpdatePreferencesRequest(BaseModel):
    preferred_currency: str | None = None
    preferred_pay_period: str | None = None
    preferred_work_mode: str | None = None
    default_date_window_days: int | None = None
    default_target_postings: int | None = None
    require_plan_approval: bool | None = None


def create_app(service: ScoutService | None = None) -> FastAPI:
    """Create configured FastAPI application (accepts injected service for testing)."""
    application = FastAPI(
        title="Talent Market Scout Agent",
        version="1.0.0",
        description="Human-in-the-loop Talent Market Scout built with LangGraph, LangChain, and 3-Tier Store Memory.",
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    _state: dict[str, ScoutService | None] = {"service": service}

    def _get_service() -> ScoutService:
        if _state["service"] is None:
            _state["service"] = ScoutService()
        return _state["service"]

    @application.get("/", response_class=HTMLResponse)
    async def serve_ui() -> HTMLResponse:
        if not WEB_INDEX_PATH.exists():
            return HTMLResponse("<h1>Talent Market Scout API is running</h1>")
        return HTMLResponse(WEB_INDEX_PATH.read_text(encoding="utf-8"))

    @application.get("/api/health")
    async def health() -> dict[str, Any]:
        settings = get_settings()
        return {
            "status": "ok",
            "primary_llm": settings.primary_llm_model if settings.resolved_gemini_key else None,
            "fallback_llm": settings.fallback_llm_model if settings.anthropic_api_key else None,
            "jobs_tools": [t.name for t in get_available_jobs_tools()],
            "batch_size": settings.batch_size,
            "max_search_retries": settings.max_search_retries,
        }

    @application.get("/api/graph/mermaid", response_class=PlainTextResponse)
    async def graph_mermaid() -> str:
        svc = _get_service()
        return svc.get_mermaid_diagram()

    @application.post("/api/runs")
    async def start_run(body: StartRunRequest) -> dict[str, Any]:
        svc = _get_service()
        try:
            return await run_in_threadpool(
                svc.start_run,
                body.request,
                body.user_id,
                body.require_plan_approval,
            )
        except Exception as exc:
            logger.exception("Error starting run")
            raise HTTPException(status_code=500, detail=f"Agent execution error: {exc}") from exc

    @application.post("/api/runs/{thread_id}/resume")
    async def resume_run(thread_id: str, body: ResumeRunRequest) -> dict[str, Any]:
        svc = _get_service()
        existing = await run_in_threadpool(svc.get_run, thread_id)
        if existing is None:
            raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found.")
        try:
            return await run_in_threadpool(svc.resume_run, thread_id, body.resume)
        except Exception as exc:
            logger.exception("Error resuming run %s", thread_id)
            raise HTTPException(status_code=500, detail=f"Resume execution error: {exc}") from exc

    @application.get("/api/runs/{thread_id}")
    async def get_run(thread_id: str) -> dict[str, Any]:
        svc = _get_service()
        data = await run_in_threadpool(svc.get_run, thread_id)
        if data is None:
            raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found.")
        return data

    # --- 3-Tier Context Memory Inspector Endpoints (LangGraph Store) ---

    @application.get("/api/memory/{user_id}")
    async def inspect_memory(user_id: str) -> dict[str, Any]:
        svc = _get_service()
        return await run_in_threadpool(svc.memory.inspect_memory, user_id)

    @application.put("/api/memory/{user_id}/preferences")
    async def update_preferences(user_id: str, body: UpdatePreferencesRequest) -> dict[str, Any]:
        svc = _get_service()
        updates = body.model_dump(exclude_unset=True)
        updated = await run_in_threadpool(svc.memory.update_preferences, user_id, updates)
        return {"user_id": user_id, "preferences": updated.model_dump()}

    @application.delete("/api/memory/{user_id}/disambiguations/{term}")
    async def delete_disambiguation(user_id: str, term: str) -> dict[str, Any]:
        svc = _get_service()
        await run_in_threadpool(svc.memory.delete_disambiguation, user_id, term)
        return {"status": "deleted", "user_id": user_id, "term": term}

    @application.delete("/api/memory/{user_id}")
    async def clear_memory(user_id: str) -> dict[str, Any]:
        svc = _get_service()
        await run_in_threadpool(svc.memory.clear_user_memory, user_id)
        return {"status": "cleared", "user_id": user_id}

    return application


app = create_app()
