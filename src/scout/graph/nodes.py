"""LangGraph node functions for the Talent Market Scout Agent.

Design principles:
  1. LLM reasoning nodes are separated from HITL `interrupt()` nodes, so resuming with
     `Command(resume=...)` never repeats an LLM call.
  2. Context Chain: every node pushes one compact frame into `context_chain` (a bounded
     FIFO queue). Each downstream LLM prompt receives the rendered chain, so reasoning is
     chained node by node.
  3. Memory Write Queue: nodes enqueue long-term memory events into `memory_queue`;
     only the terminal `save_memory` node commits them to the LangGraph Store.
  4. Layered fallbacks: LLMRouter fails over Gemini primary -> Gemini secondary -> Claude;
     if all models fail, each node uses a deterministic rule-based fallback, so the graph
     never crashes. Every fallback is logged in `llm_fallbacks` and the context chain.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import uuid
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.store.base import BaseStore
from langgraph.types import interrupt

from scout.analytics.dedupe import deduplicate_postings
from scout.analytics.metrics import compute_market_metrics
from scout.analytics.salary import format_money
from scout.analytics.skills import collect_unmapped_skills
from scout.config import Settings, get_settings
from scout.graph.fallbacks import (
    deterministic_brief,
    deterministic_tool_call,
    heuristic_intake,
    heuristic_resolution,
    template_broadening,
    template_search_plan,
)
from scout.graph.prompts import (
    BATCH_ANALYSIS_SYSTEM_PROMPT,
    BROADEN_SEARCH_SYSTEM_PROMPT,
    CLARIFICATION_RESOLVE_SYSTEM_PROMPT,
    FETCH_PLANNER_SYSTEM_PROMPT,
    INTAKE_SYSTEM_PROMPT,
    PLAN_SEARCH_SYSTEM_PROMPT,
    SKILL_CANONICALIZE_SYSTEM_PROMPT,
    SYNTHESIZE_BRIEF_SYSTEM_PROMPT,
)
from scout.llm.client import LLMRouter
from scout.memory.context_chain import (
    CLEAR_TOKEN,
    make_frame,
    make_memory_event,
    render_context_chain,
)
from scout.memory.store import ContextMemoryService, compute_historical_delta
from scout.models.schemas import (
    BatchAnalysisResult,
    BatchLLMOutput,
    BroadenedSearchPlan,
    ClarificationResolution,
    ClarityAssessment,
    ComputedMarketMetrics,
    EpisodicBriefRecord,
    HiringRequest,
    MarketBrief,
    MarketBriefLLM,
    MemoryContext,
    PostingExtraction,
    RunNotes,
    SearchPlan,
    SkillAliasMapping,
)
from scout.models.state import BatchWorkerState, ScoutState
from scout.renderers.markdown import render_market_brief_markdown
from scout.tools.jobs_api import get_available_jobs_tools

logger = logging.getLogger(__name__)

MAX_PLAN_DAYS = 120


def _trace_entry(node: str, summary: str) -> dict[str, Any]:
    return {"node": node, "summary": summary, "timestamp": datetime.now(timezone.utc).isoformat()}


def _append_trace(state: ScoutState, node: str, summary: str) -> list[dict[str, Any]]:
    trace = list(state.get("node_trace") or [])
    trace.append(_trace_entry(node, summary))
    return trace


def _emit(
    state: ScoutState,
    node: str,
    summary: str,
    facts: dict[str, Any] | None = None,
    kind: str = "decision",
    model_used: str | None = None,
) -> dict[str, Any]:
    """Return the audit-trace update plus one context-chain frame for this node."""
    return {
        "node_trace": _append_trace(state, node, summary),
        "context_chain": [make_frame(node, summary, facts=facts, kind=kind, model_used=model_used)],
    }


def _chain_block(state: ScoutState, max_frames: int = 10) -> str:
    return render_context_chain(state.get("context_chain"), max_frames=max_frames)


def _fallback_extract_skills_from_text(text: str) -> list[str]:
    """Deterministic safety-net skill extractor used ONLY if every LLM fails."""
    from scout.analytics.skills import BASE_SKILL_ALIASES

    lower = f" {(text or '').lower()} "
    found: list[str] = []
    seen: set[str] = set()
    for alias, canonical in BASE_SKILL_ALIASES.items():
        if len(alias) <= 2:
            continue
        if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", lower) and canonical not in seen:
            seen.add(canonical)
            found.append(canonical)
        if len(found) >= 10:
            break
    return found


def _first_mentioned(finding: str, names: list[str]) -> str | None:
    """Return the skill name mentioned earliest in `finding` (word-boundary safe)."""
    best: tuple[int, str] | None = None
    for name in names:
        m = re.search(rf"(?<![A-Za-z0-9]){re.escape(name)}(?![A-Za-z0-9])", finding, re.IGNORECASE)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), name)
    return best[1] if best else None


class ScoutNodes:
    """Binds configured LLMRouter, Settings, and Jobs Tools to graph node methods."""

    def __init__(
        self,
        llm_router: LLMRouter | None = None,
        settings: Settings | None = None,
        tools: list[Any] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.llm = llm_router or LLMRouter(settings=self.settings)
        self.tools = tools if tools is not None else get_available_jobs_tools()
        self.tools_by_name = {t.name: t for t in self.tools}
        self._batch_semaphore = threading.Semaphore(self.settings.max_concurrency)

    @staticmethod
    def _fallback_note(fallbacks: list[str], node: str, res: Any) -> None:
        if getattr(res, "fallback_triggered", False) and getattr(res, "fallback_reason", None):
            fallbacks.append(f"{node}: {res.fallback_reason} -> {res.model_used}")

    # ------------------------------------------------------------------
    # Node 0: Load long-term memory (LangGraph Store) -> first context frame
    # ------------------------------------------------------------------
    def load_memory(self, state: ScoutState, *, store: BaseStore) -> dict[str, Any]:
        user_id = state.get("user_id") or "default"
        raw_request = state.get("raw_request") or ""
        mem_ctx = ContextMemoryService(store).hydrate_context(user_id=user_id, raw_query=raw_request)

        run_id = state.get("run_id") or f"run_{uuid.uuid4().hex[:10]}"
        req_approval = state.get("require_plan_approval")
        if req_approval is None:
            pref_val = mem_ctx.preferences.require_plan_approval
            req_approval = True if pref_val is None else bool(pref_val)

        summary = (
            f"Loaded memory for '{user_id}': currency={mem_ctx.preferences.preferred_currency or 'auto'}, "
            f"{len(mem_ctx.relevant_past_runs)} past brief(s), "
            f"{len(mem_ctx.learned_skill_aliases)} learned skill alias(es)."
        )
        facts = {
            "user": user_id,
            "saved_currency": mem_ctx.preferences.preferred_currency,
            "saved_pay_period": mem_ctx.preferences.preferred_pay_period,
            "past_briefs": [f"{r.role} @ {r.location}" for r in mem_ctx.relevant_past_runs],
            "disambiguations": {k: v.resolved_value for k, v in mem_ctx.disambiguations.items()},
        }
        return {
            "run_id": run_id,
            "user_id": user_id,
            "require_plan_approval": req_approval,
            "memory_context": mem_ctx.model_dump(),
            "raw_postings": list(state.get("raw_postings") or []),
            "deduped_postings": list(state.get("deduped_postings") or []),
            "retry_count": int(state.get("retry_count") or 0),
            "broadening_history": list(state.get("broadening_history") or []),
            "api_warnings": list(state.get("api_warnings") or []),
            "assumptions": list(state.get("assumptions") or []),
            "llm_fallbacks": list(state.get("llm_fallbacks") or []),
            "clarification_qa_log": list(state.get("clarification_qa_log") or []),
            "tool_calls_in_attempt": 0,
            "total_tool_calls": 0,
            **_emit(state, "load_memory", summary, facts=facts, kind="memory"),
        }

    # ------------------------------------------------------------------
    # Node 1: Intake & clarity assessment (LLM, with rule-based fallback)
    # ------------------------------------------------------------------
    def intake_and_assess(self, state: ScoutState) -> dict[str, Any]:
        raw_request = (state.get("raw_request") or "").strip()
        mem_ctx = MemoryContext.model_validate(state.get("memory_context") or {})
        fallbacks = list(state.get("llm_fallbacks") or [])

        mem_payload = {
            "preferences": mem_ctx.preferences.model_dump(),
            "disambiguations": {k: v.model_dump() for k, v in mem_ctx.disambiguations.items()},
        }
        messages = [
            SystemMessage(content=INTAKE_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"USER HIRING REQUEST:\n{raw_request}\n\n"
                    f"SAVED LONG-TERM MEMORY:\n{json.dumps(mem_payload, indent=2)}\n\n"
                    f"{_chain_block(state)}"
                )
            ),
        ]
        kind, model_used = "decision", None
        try:
            res = self.llm.invoke_structured(ClarityAssessment, messages, tier="fast")
            assessment: ClarityAssessment = res.data
            model_used = res.model_used
            self._fallback_note(fallbacks, "intake_and_assess", res)
        except Exception as exc:
            logger.error("intake_and_assess: all LLMs failed, using rule-based intake: %s", exc)
            assessment = heuristic_intake(raw_request, mem_ctx)
            fallbacks.append(f"intake_and_assess: all LLMs failed -> rule-based intake ({str(exc)[:120]})")
            kind, model_used = "fallback", "rule-based"

        parsed = assessment.parsed_request
        parsed.raw_query = raw_request

        # Apply saved Tier-1 preferences when the request does not state them explicitly
        mem_applied = list(mem_ctx.applied_notes)
        prefs = mem_ctx.preferences
        raw_lower = raw_request.lower()
        explicit_currency = any(
            tok in raw_lower for tok in ("usd", "inr", "gbp", "eur", "cad", "aud", "lpa", "$", "₹", "£", "€")
        )
        if prefs.preferred_currency and not explicit_currency:
            parsed.currency = prefs.preferred_currency
            note = f"Applied saved currency preference ({prefs.preferred_currency}) from LangGraph Store."
            if note not in mem_applied:
                mem_applied.append(note)
        explicit_period = any(tok in raw_lower for tok in ("hourly", "/hr", "per hour", "annual", "yearly"))
        if prefs.preferred_pay_period and not explicit_period:
            parsed.pay_period = prefs.preferred_pay_period
        if prefs.preferred_work_mode and prefs.preferred_work_mode not in ("any", "unspecified"):
            if not any(tok in raw_lower for tok in ("remote", "hybrid", "onsite", "on-site")):
                parsed.work_mode = prefs.preferred_work_mode
        if prefs.default_target_postings and "postings" not in raw_lower:
            parsed.target_postings = prefs.default_target_postings

        questions = [q.model_dump() for q in assessment.questions[:3]]
        is_clear = bool(assessment.is_clear) or len(questions) == 0
        mem_ctx.applied_notes = mem_applied

        summary = (
            f"Request assessed as {'CLEAR' if is_clear else f'AMBIGUOUS ({len(questions)} questions)'} "
            f"for role='{parsed.role}', location='{parsed.location}' ({parsed.country_code.upper()}, {parsed.currency})."
        )
        facts = {
            "role": parsed.role,
            "location": parsed.location,
            "country": parsed.country_code,
            "currency": parsed.currency,
            "is_clear": is_clear,
            "questions": [q["id"] for q in questions],
        }
        return {
            "parsed_request": parsed.model_dump(),
            "clarity_assessment": assessment.model_dump(),
            "is_clear": is_clear,
            "pending_questions": questions,
            "memory_context": mem_ctx.model_dump(),
            "llm_fallbacks": fallbacks,
            **_emit(state, "intake_and_assess", summary, facts=facts, kind=kind, model_used=model_used),
        }

    # ------------------------------------------------------------------
    # Node 2: HITL Pause #1 — pure interrupt node (idempotent on resume)
    # ------------------------------------------------------------------
    def clarify_with_user(self, state: ScoutState) -> dict[str, Any]:
        questions = state.get("pending_questions") or []
        payload = {
            "pause_type": "clarification",
            "title": "Clarifying details needed before scouting live job postings",
            "reasoning": (state.get("clarity_assessment") or {}).get("reasoning", ""),
            "questions": questions,
            "parsed_so_far": state.get("parsed_request") or {},
        }
        resume_value = interrupt(payload)

        normalized_answers: dict[str, str] = {}
        if isinstance(resume_value, dict):
            raw_map = resume_value.get("answers") if isinstance(resume_value.get("answers"), dict) else resume_value
            for q in questions:
                val = raw_map.get(q["id"])
                if val is None:
                    val = raw_map.get(q.get("field", ""))
                normalized_answers[q["id"]] = str(val).strip() if val is not None else ""
        elif isinstance(resume_value, list):
            for idx, q in enumerate(questions):
                normalized_answers[q["id"]] = str(resume_value[idx]).strip() if idx < len(resume_value) else ""
        elif isinstance(resume_value, str):
            for idx, q in enumerate(questions):
                normalized_answers[q["id"]] = resume_value.strip() if idx == 0 else ""

        qa_log = [
            {
                "id": q["id"],
                "field": q.get("field", ""),
                "question": q["question"],
                "answer": normalized_answers.get(q["id"], "") or "(no specific answer provided)",
            }
            for q in questions
        ]
        summary = f"Resumed from HITL Pause #1 with {len(qa_log)} user answer(s)."
        facts = {qa["id"]: qa["answer"] for qa in qa_log}
        return {
            "clarification_answers": normalized_answers,
            "clarification_qa_log": qa_log,
            "clarification_handled": True,
            **_emit(state, "clarify_with_user", summary, facts=facts, kind="observation"),
        }

    # ------------------------------------------------------------------
    # Node 2b: Apply clarifications (LLM or rules) + ENQUEUE memory events
    # ------------------------------------------------------------------
    def apply_clarifications(self, state: ScoutState) -> dict[str, Any]:
        parsed = state.get("parsed_request") or {}
        questions = state.get("pending_questions") or []
        answers = state.get("clarification_answers") or {}
        fallbacks = list(state.get("llm_fallbacks") or [])

        qa_bundle = [
            {
                "id": q["id"],
                "field": q.get("field"),
                "question": q["question"],
                "default_if_skipped": q.get("default_if_skipped"),
                "user_answer": answers.get(q["id"], ""),
            }
            for q in questions
        ]
        messages = [
            SystemMessage(content=CLARIFICATION_RESOLVE_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"ORIGINAL REQUEST: {state.get('raw_request', '')}\n"
                    f"PARSED SO FAR: {json.dumps(parsed, indent=2)}\n"
                    f"CLARIFYING Q&A:\n{json.dumps(qa_bundle, indent=2)}\n\n"
                    f"{_chain_block(state)}"
                )
            ),
        ]
        kind, model_used = "decision", None
        try:
            res = self.llm.invoke_structured(ClarificationResolution, messages, tier="fast")
            resolution: ClarificationResolution = res.data
            model_used = res.model_used
            self._fallback_note(fallbacks, "apply_clarifications", res)
        except Exception as exc:
            logger.error("apply_clarifications: all LLMs failed, using rules: %s", exc)
            resolution = heuristic_resolution(parsed, questions, answers)
            fallbacks.append(f"apply_clarifications: all LLMs failed -> rule-based merge ({str(exc)[:120]})")
            kind, model_used = "fallback", "rule-based"

        updated = resolution.updated_request
        updated.raw_query = state.get("raw_request") or updated.raw_query
        mem_ctx = MemoryContext.model_validate(state.get("memory_context") or {})

        # Enqueue (do NOT write) long-term memory events; save_memory commits them at run end.
        events: list[dict[str, Any]] = []
        if resolution.detected_preferences:
            events.append(make_memory_event("preference", dict(resolution.detected_preferences), "apply_clarifications"))
            mem_ctx.applied_notes.append(
                f"Queued preference update for commit at run end: {resolution.detected_preferences}"
            )
        for term, value in (resolution.confirmed_disambiguation or {}).items():
            if term and value:
                field = "location" if term.lower() in (parsed.get("location") or "").lower() else "role"
                events.append(
                    make_memory_event(
                        "disambiguation", {"term": term, "value": value, "field": field}, "apply_clarifications"
                    )
                )
                mem_ctx.applied_notes.append(f"Queued disambiguation for commit: '{term}' -> '{value}'")

        assumptions = list(state.get("assumptions") or []) + list(resolution.assumptions)
        summary = (
            f"Resolved request to role='{updated.role}', location='{updated.location}' "
            f"({updated.country_code.upper()}, {updated.currency}); {len(resolution.assumptions)} assumption(s); "
            f"{len(events)} memory event(s) queued."
        )
        facts = {
            "role": updated.role,
            "location": updated.location,
            "currency": updated.currency,
            "assumptions": resolution.assumptions,
            "queued_memory": [e["kind"] for e in events],
        }
        return {
            "parsed_request": updated.model_dump(),
            "memory_context": mem_ctx.model_dump(),
            "assumptions": assumptions,
            "llm_fallbacks": fallbacks,
            "is_clear": True,
            "memory_queue": events,
            **_emit(state, "apply_clarifications", summary, facts=facts, kind=kind, model_used=model_used),
        }

    # ------------------------------------------------------------------
    # Node 3: Plan the search (LLM, with template fallback)
    # ------------------------------------------------------------------
    def plan_search(self, state: ScoutState) -> dict[str, Any]:
        parsed = HiringRequest.model_validate(state.get("parsed_request") or {})
        tool_names = [t.name for t in self.tools]
        fallbacks = list(state.get("llm_fallbacks") or [])
        messages = [
            SystemMessage(content=PLAN_SEARCH_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"HIRING REQUEST:\n{parsed.model_dump_json(indent=2)}\n\n"
                    f"ACTIVE JOBS API TOOLS: {tool_names}\n"
                    f"DEFAULT MIN RELEVANT POSTINGS: {self.settings.min_relevant_postings}\n\n"
                    f"{_chain_block(state)}"
                )
            ),
        ]
        kind, model_used = "decision", None
        try:
            res = self.llm.invoke_structured(SearchPlan, messages, tier="fast")
            plan: SearchPlan = res.data
            model_used = res.model_used
            self._fallback_note(fallbacks, "plan_search", res)
        except Exception as exc:
            logger.error("plan_search: all LLMs failed, using template plan: %s", exc)
            plan = template_search_plan(parsed, tool_names, self.settings.min_relevant_postings)
            fallbacks.append(f"plan_search: all LLMs failed -> template plan ({str(exc)[:120]})")
            kind, model_used = "fallback", "rule-based"

        plan.country_code = parsed.country_code
        plan.target_currency = parsed.currency
        plan.pay_period = parsed.pay_period
        if parsed.target_postings:
            plan.target_postings = parsed.target_postings
        plan.date_range_days = min(plan.date_range_days, MAX_PLAN_DAYS)

        summary = (
            f"Drafted plan: titles={plan.title_variants}, location='{plan.location}' "
            f"({plan.country_code}), window={plan.date_range_days}d, target={plan.target_postings}."
        )
        facts = {
            "titles": plan.title_variants,
            "location": plan.location,
            "window_days": plan.date_range_days,
            "target": plan.target_postings,
            "sources": plan.preferred_sources,
        }
        return {
            "search_plan": plan.model_dump(),
            "llm_fallbacks": fallbacks,
            **_emit(state, "plan_search", summary, facts=facts, kind=kind, model_used=model_used),
        }

    # ------------------------------------------------------------------
    # Node 3b: HITL Pause #2 — approve/edit plan (pure interrupt) + ENQUEUE prefs
    # ------------------------------------------------------------------
    def approve_search_plan(self, state: ScoutState) -> dict[str, Any]:
        current_plan = dict(state.get("search_plan") or {})
        decision = interrupt(
            {
                "pause_type": "plan_approval",
                "title": "Review or edit the search plan before querying live job APIs",
                "search_plan": current_plan,
            }
        )

        overrides: dict[str, Any] = {}
        if isinstance(decision, dict):
            if isinstance(decision.get("edited_plan"), dict):
                overrides = decision["edited_plan"]
            else:
                overrides = {k: v for k, v in decision.items() if k in SearchPlan.model_fields and v is not None}

        updated_plan = dict(current_plan)
        changed: dict[str, Any] = {}
        for k, v in overrides.items():
            if k in SearchPlan.model_fields and v is not None and v != "":
                if k == "title_variants" and isinstance(v, str):
                    v = [s.strip() for s in v.split(",") if s.strip()]
                if updated_plan.get(k) != v:
                    updated_plan[k] = v
                    changed[k] = v
        validated = SearchPlan.model_validate(updated_plan)
        validated.date_range_days = min(validated.date_range_days, MAX_PLAN_DAYS)

        mem_ctx = MemoryContext.model_validate(state.get("memory_context") or {})
        pref_updates: dict[str, Any] = {}
        if validated.target_currency != current_plan.get("target_currency"):
            pref_updates["preferred_currency"] = validated.target_currency
        if validated.pay_period != current_plan.get("pay_period"):
            pref_updates["preferred_pay_period"] = validated.pay_period
        events = []
        if pref_updates:
            events.append(make_memory_event("preference", pref_updates, "approve_search_plan"))
            mem_ctx.applied_notes.append(f"Queued preference update from plan edits: {pref_updates}")

        summary = (
            f"Search plan edited ({', '.join(changed)}) & approved at HITL Pause #2."
            if changed
            else "Search plan approved as-is at HITL Pause #2."
        )
        return {
            "search_plan": validated.model_dump(),
            "plan_approved": True,
            "memory_context": mem_ctx.model_dump(),
            "memory_queue": events,
            **_emit(state, "approve_search_plan", summary, facts={"edits": changed}, kind="observation"),
        }

    # ------------------------------------------------------------------
    # Node 4a: Tool-calling fetch planner (LLM chooses tools; deterministic fallback)
    # ------------------------------------------------------------------
    def fetch_planner_llm(self, state: ScoutState) -> dict[str, Any]:
        plan = SearchPlan.model_validate(state.get("search_plan") or {})
        raw_postings = list(state.get("raw_postings") or [])
        calls_used = int(state.get("tool_calls_in_attempt") or 0)
        budget = self.settings.max_tool_calls_per_attempt
        retry_count = int(state.get("retry_count") or 0)
        existing_msgs = list(state.get("fetch_messages") or [])
        fallbacks = list(state.get("llm_fallbacks") or [])

        if calls_used >= budget or len(raw_postings) >= plan.target_postings:
            summary = f"Completed fetch loop ({len(raw_postings)} raw postings, {calls_used}/{budget} tool calls)."
            return {
                "fetch_messages": [AIMessage(content=summary)],
                **_emit(state, "fetch_planner_llm", summary,
                        facts={"raw": len(raw_postings), "calls": calls_used}, kind="observation"),
            }

        new_messages: list[Any] = []
        if not existing_msgs:
            new_messages = [
                SystemMessage(content=FETCH_PLANNER_SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        f"SEARCH PLAN (attempt {retry_count + 1}/{self.settings.max_search_retries + 1}):\n"
                        f"{plan.model_dump_json(indent=2)}\n\n"
                        f"Raw postings already gathered: {len(raw_postings)} (target {plan.target_postings})\n"
                        f"Remaining tool-call budget: {budget - calls_used}\n"
                        f"Available tools: {[t.name for t in self.tools]}\n\n"
                        f"{_chain_block(state, max_frames=6)}\n\n"
                        "Issue the best tool call(s) now."
                    )
                ),
            ]
            prompt_messages = new_messages
        else:
            prompt_messages = existing_msgs

        kind, model_used = "decision", None
        try:
            res = self.llm.invoke_with_tools(self.tools, prompt_messages)
            ai_msg = res.message
            model_used = res.model_used
            self._fallback_note(fallbacks, "fetch_planner_llm", res)
        except Exception as exc:
            logger.error("fetch_planner_llm: all LLMs failed, using deterministic pagination: %s", exc)
            last_tool = next((m for m in reversed(existing_msgs) if isinstance(m, ToolMessage)), None)
            ai_msg = deterministic_tool_call(
                plan,
                [t.name for t in self.tools],
                raw_count=len(raw_postings),
                calls_used=calls_used,
                budget=budget,
                last_tool_content=str(last_tool.content) if last_tool else None,
            )
            fallbacks.append(f"fetch_planner_llm: all LLMs failed -> deterministic pagination ({str(exc)[:120]})")
            kind, model_used = "fallback", "rule-based"

        tool_calls = getattr(ai_msg, "tool_calls", None) or []
        summary = (
            f"Selected {len(tool_calls)} jobs API tool call(s) (budget {calls_used}/{budget})."
            if tool_calls
            else f"Finished fetch attempt with {len(raw_postings)} raw postings."
        )
        facts = {"tools": [tc.get("name") for tc in tool_calls], "raw_so_far": len(raw_postings)}
        return {
            "fetch_messages": new_messages + [ai_msg],
            "llm_fallbacks": fallbacks,
            **_emit(state, "fetch_planner_llm", summary, facts=facts, kind=kind, model_used=model_used),
        }

    def _enforce_plan_args(
        self, tool_fn: Any, args: dict[str, Any], plan: dict[str, Any]
    ) -> tuple[dict[str, Any], list[str]]:
        """Force the approved plan's date window / country into tool args and drop unknown args."""
        allowed = set(getattr(tool_fn, "args", {}) or {})
        enforced = dict(args)
        notes: list[str] = []
        days = plan.get("date_range_days")
        if days and "max_days_old" in allowed and enforced.get("max_days_old") != days:
            enforced["max_days_old"] = int(days)
            notes.append(f"max_days_old={days}")
        if days and "date_posted" in allowed:
            d = int(days)
            enforced["date_posted"] = "today" if d <= 1 else "3days" if d <= 3 else "week" if d <= 7 else "month" if d <= 31 else "all"
        cc = plan.get("country_code")
        if cc and "country_code" in allowed and enforced.get("country_code") != cc:
            enforced["country_code"] = cc
            notes.append(f"country_code={cc}")
        if allowed:
            enforced = {k: v for k, v in enforced.items() if k in allowed}
        return enforced, notes

    # ------------------------------------------------------------------
    # Node 4b: Execute jobs API @tools (plan-enforced args, content_and_artifact)
    # ------------------------------------------------------------------
    def jobs_tool_node(self, state: ScoutState) -> dict[str, Any]:
        messages = list(state.get("fetch_messages") or [])
        last_msg = messages[-1] if messages else None
        tool_calls = getattr(last_msg, "tool_calls", None) or []
        plan = state.get("search_plan") or {}

        raw_postings = list(state.get("raw_postings") or [])
        warnings = list(state.get("api_warnings") or [])
        calls_used = int(state.get("tool_calls_in_attempt") or 0)
        total_calls = int(state.get("total_tool_calls") or 0)
        budget = self.settings.max_tool_calls_per_attempt

        tool_messages: list[ToolMessage] = []
        added = 0
        enforced_notes: list[str] = []

        for tc in tool_calls:
            tc_id = tc.get("id") or f"tc_{uuid.uuid4().hex[:8]}"
            tc_name = tc.get("name", "")
            if calls_used >= budget:
                tool_messages.append(ToolMessage(
                    content=json.dumps({"status": "budget_reached",
                                        "warning": f"Tool-call budget ({budget}) reached; stop calling tools."}),
                    tool_call_id=tc_id, name=tc_name))
                continue
            tool_fn = self.tools_by_name.get(tc_name)
            if tool_fn is None:
                tool_messages.append(ToolMessage(
                    content=json.dumps({"status": "error", "warning": f"Unknown tool '{tc_name}'"}),
                    tool_call_id=tc_id, name=tc_name))
                continue

            tc_args, notes = self._enforce_plan_args(tool_fn, tc.get("args") or {}, plan)
            enforced_notes.extend(notes)
            calls_used += 1
            total_calls += 1
            try:
                result_msg = tool_fn.invoke({"name": tc_name, "args": tc_args, "id": tc_id, "type": "tool_call"})
                if isinstance(result_msg, ToolMessage):
                    content_str, artifact = str(result_msg.content), result_msg.artifact
                elif isinstance(result_msg, tuple) and len(result_msg) == 2:
                    content_str, artifact = str(result_msg[0]), result_msg[1]
                else:
                    content_str, artifact = str(result_msg), {}
                if isinstance(artifact, dict):
                    new_posts = artifact.get("postings") or []
                    raw_postings.extend(new_posts)
                    added += len(new_posts)
                    warn = artifact.get("warning")
                    if warn and warn not in warnings:
                        warnings.append(str(warn))
                tool_messages.append(ToolMessage(content=content_str, tool_call_id=tc_id, name=tc_name))
            except Exception as exc:
                err = f"{tc_name} execution error: {type(exc).__name__}: {str(exc)[:180]}"
                warnings.append(err)
                tool_messages.append(ToolMessage(content=json.dumps({"status": "error", "warning": err}),
                                                 tool_call_id=tc_id, name=tc_name))

        summary = (
            f"Executed {len(tool_calls)} tool call(s) -> +{added} postings (total raw={len(raw_postings)})"
            + (f"; enforced plan args: {sorted(set(enforced_notes))}" if enforced_notes else "")
            + "."
        )
        return {
            "fetch_messages": tool_messages,
            "raw_postings": raw_postings,
            "api_warnings": warnings,
            "tool_calls_in_attempt": calls_used,
            "total_tool_calls": total_calls,
            **_emit(state, "jobs_tool_node", summary,
                    facts={"added": added, "total_raw": len(raw_postings)}, kind="observation"),
        }

    # ------------------------------------------------------------------
    # Node 4c: Deduplicate & assign traceable posting IDs
    # ------------------------------------------------------------------
    def dedupe_and_filter(self, state: ScoutState) -> dict[str, Any]:
        raw = list(state.get("raw_postings") or [])
        deduped, removed = deduplicate_postings(raw)
        summary = f"Deduplicated {len(raw)} raw postings -> {len(deduped)} unique ({removed} duplicates removed)."
        return {
            "deduped_postings": deduped,
            "duplicates_removed": removed,
            **_emit(state, "dedupe_and_filter", summary,
                    facts={"unique": len(deduped), "removed": removed}, kind="observation"),
        }

    # ------------------------------------------------------------------
    # Node 4d: Broaden search (conditional retry, max 2x; template fallback)
    # ------------------------------------------------------------------
    def broaden_search(self, state: ScoutState) -> dict[str, Any]:
        plan = SearchPlan.model_validate(state.get("search_plan") or {})
        retry_num = int(state.get("retry_count") or 0) + 1
        deduped_count = len(state.get("deduped_postings") or [])
        history = list(state.get("broadening_history") or [])
        fallbacks = list(state.get("llm_fallbacks") or [])

        messages = [
            SystemMessage(content=BROADEN_SEARCH_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"RETRY NUMBER: {retry_num} of {self.settings.max_search_retries}\n"
                    f"UNIQUE POSTINGS FOUND SO FAR: {deduped_count} (minimum target: {plan.min_relevant_postings})\n"
                    f"CURRENT SEARCH PLAN:\n{plan.model_dump_json(indent=2)}\n"
                    f"PREVIOUS BROADENING STEPS: {history}\n"
                    f"AVAILABLE TOOLS: {[t.name for t in self.tools]}\n\n"
                    f"{_chain_block(state)}"
                )
            ),
        ]
        kind, model_used = "decision", None
        try:
            res = self.llm.invoke_structured(BroadenedSearchPlan, messages, tier="fast")
            broadened: BroadenedSearchPlan = res.data
            model_used = res.model_used
            self._fallback_note(fallbacks, "broaden_search", res)
        except Exception as exc:
            logger.error("broaden_search: all LLMs failed, using template broadening: %s", exc)
            broadened = template_broadening(plan, retry_num)
            fallbacks.append(f"broaden_search: all LLMs failed -> template broadening ({str(exc)[:120]})")
            kind, model_used = "fallback", "rule-based"

        plan.title_variants = broadened.new_title_variants
        plan.canonical_title = broadened.new_title_variants[0]
        plan.location = broadened.new_location
        plan.date_range_days = min(broadened.new_date_range_days, MAX_PLAN_DAYS)
        for src in broadened.extra_sources:
            if src not in plan.preferred_sources:
                plan.preferred_sources.append(src)

        step_note = f"Retry {retry_num}: {broadened.broadening_summary}"
        history.append(step_note)
        removals = [RemoveMessage(id=m.id) for m in (state.get("fetch_messages") or []) if getattr(m, "id", None)]
        facts = {"titles": plan.title_variants, "location": plan.location, "window_days": plan.date_range_days}
        return {
            "search_plan": plan.model_dump(),
            "retry_count": retry_num,
            "broadening_history": history,
            "tool_calls_in_attempt": 0,
            "fetch_messages": removals,
            "llm_fallbacks": fallbacks,
            **_emit(state, "broaden_search", step_note, facts=facts, kind=kind, model_used=model_used),
        }

    # ------------------------------------------------------------------
    # Node 5: Parallel batch analysis worker (invoked via LangGraph Send API)
    # ------------------------------------------------------------------
    def analyze_batch(self, state: BatchWorkerState) -> dict[str, Any]:
        batch_idx = state["batch_index"]
        total_batches = state["total_batches"]
        postings = state["postings"]

        compact_items = [
            {
                "posting_id": p["posting_id"],
                "title": p.get("title", ""),
                "company": p.get("company", ""),
                "location": p.get("location", ""),
                "raw_salary_text": p.get("raw_salary_text"),
                "description": (p.get("description") or "")[:650],
            }
            for p in postings
        ]
        messages = [
            SystemMessage(content=BATCH_ANALYSIS_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"TARGET ROLE: {state['target_role']} (seniority: {state.get('seniority', 'any')})\n"
                    f"TARGET LOCATION: {state['target_location']}\n"
                    f"BATCH {batch_idx + 1} OF {total_batches} ({len(postings)} postings):\n"
                    f"{json.dumps(compact_items, ensure_ascii=False)}"
                )
            ),
        ]
        with self._batch_semaphore:
            try:
                res = self.llm.invoke_structured(BatchLLMOutput, messages, tier="fast")
                out: BatchLLMOutput = res.data
                result = BatchAnalysisResult(
                    batch_index=batch_idx,
                    total_batches=total_batches,
                    extractions=out.extractions,
                    batch_observations=out.batch_observations,
                    model_used=res.model_used,
                    fallback_triggered=res.fallback_triggered,
                    error=res.fallback_reason if res.fallback_triggered else None,
                )
            except Exception as exc:
                logger.error("Batch %d failed on all LLM providers: %s", batch_idx, exc)
                result = BatchAnalysisResult(
                    batch_index=batch_idx,
                    total_batches=total_batches,
                    extractions=[
                        PostingExtraction(
                            posting_id=p["posting_id"],
                            is_relevant=True,
                            relevance_reason="Kept via deterministic fallback after batch LLM error.",
                            skills=_fallback_extract_skills_from_text(f"{p.get('title', '')} {p.get('description', '')}"),
                            work_mode="remote"
                            if "remote" in f"{p.get('location', '')} {(p.get('description') or '')[:300]}".lower()
                            else "unspecified",
                            seniority="unspecified",
                        )
                        for p in postings
                    ],
                    model_used="deterministic-fallback",
                    fallback_triggered=True,
                    error=f"Batch {batch_idx + 1} degraded to dictionary skill extraction: {str(exc)[:140]}",
                )
        # Only reducer-backed keys are returned, so parallel Send() workers never conflict.
        return {"batch_results": [result.model_dump()]}

    # ------------------------------------------------------------------
    # Node 6: Reduce — deterministic metrics + canonical skills + ENQUEUE aliases
    # ------------------------------------------------------------------
    def merge_and_compute_metrics(self, state: ScoutState) -> dict[str, Any]:
        deduped = list(state.get("deduped_postings") or [])
        batch_results = sorted(state.get("batch_results") or [], key=lambda b: b.get("batch_index", 0))
        plan = SearchPlan.model_validate(state.get("search_plan") or {})
        mem_ctx = MemoryContext.model_validate(state.get("memory_context") or {})

        fallbacks = list(state.get("llm_fallbacks") or [])
        for b in batch_results:
            if b.get("fallback_triggered") and b.get("error"):
                fallbacks.append(f"analyze_batch[{b.get('batch_index', 0) + 1}]: {b['error']}")

        raw_skills_by_pid: dict[str, list[str]] = {}
        for b in batch_results:
            for ext in b.get("extractions") or []:
                pid = ext.get("posting_id")
                if pid and ext.get("is_relevant", True):
                    raw_skills_by_pid[pid] = list(ext.get("skills") or [])

        unmapped = collect_unmapped_skills(raw_skills_by_pid, learned_aliases=mem_ctx.learned_skill_aliases)
        llm_aliases: dict[str, str] = {}
        if 4 <= len(unmapped) <= 120:
            try:
                res = self.llm.invoke_structured(
                    SkillAliasMapping,
                    [
                        SystemMessage(content=SKILL_CANONICALIZE_SYSTEM_PROMPT),
                        HumanMessage(content=f"UNIQUE UNMAPPED SKILLS:\n{json.dumps(unmapped[:80])}"),
                    ],
                    tier="fast",
                )
                llm_aliases = {
                    k.strip().lower(): v.strip()
                    for k, v in (res.data.aliases or {}).items()
                    if k.strip() and v.strip()
                }
                self._fallback_note(fallbacks, "skill_canonicalize", res)
            except Exception as exc:
                logger.warning("Optional LLM skill canonicalization skipped: %s", exc)

        metrics = compute_market_metrics(
            deduped_postings=deduped,
            batch_results=batch_results,
            total_fetched=len(state.get("raw_postings") or []),
            duplicates_removed=int(state.get("duplicates_removed") or 0),
            target_currency=plan.target_currency,
            target_period=plan.pay_period,
            learned_aliases=mem_ctx.learned_skill_aliases,
            llm_aliases=llm_aliases,
        )

        assumptions = list(state.get("assumptions") or [])
        retry_count = int(state.get("retry_count") or 0)
        if metrics.relevant_count < plan.min_relevant_postings and retry_count >= self.settings.max_search_retries:
            assumptions.append(
                f"Proceeded with {metrics.relevant_count} relevant posting(s) after exhausting the maximum "
                f"{self.settings.max_search_retries} search-broadening retries."
            )
        if metrics.relevant_count == 0:
            assumptions.append("Zero active postings matched after search retries; brief is an empty-market diagnostic.")

        events = []
        if metrics.newly_learned_aliases:
            events.append(make_memory_event("skill_alias", dict(metrics.newly_learned_aliases), "merge_and_compute_metrics"))

        comp = metrics.compensation
        summary = (
            f"Computed deterministic metrics across {metrics.relevant_count} relevant postings "
            f"({metrics.batches_processed} batch(es)); disclosed pay={comp.disclosed_count} "
            f"({comp.disclosed_share_pct:.1f}%); top skills={len(metrics.top_skills)}."
        )
        facts = {
            "relevant": metrics.relevant_count,
            "median": format_money(comp.median, plan.target_currency, plan.pay_period) if comp.median else None,
            "disclosed_pct": comp.disclosed_share_pct,
            "top_skills": [s.canonical_skill for s in metrics.top_skills[:5]],
            "top_employer": metrics.top_employers[0].company if metrics.top_employers else None,
            "confidence": f"demand={metrics.demand_confidence}, pay={metrics.compensation_confidence}, skills={metrics.skills_confidence}",
        }
        return {
            "computed_metrics": metrics.model_dump(),
            "assumptions": assumptions,
            "llm_fallbacks": fallbacks,
            "memory_queue": events,
            **_emit(state, "merge_and_compute_metrics", summary, facts=facts, kind="observation"),
        }

    # ------------------------------------------------------------------
    # Node 7: Synthesize structured MarketBrief (LLM; deterministic template fallback)
    # ------------------------------------------------------------------
    def _align_insights(self, llm_brief: MarketBriefLLM, metrics: ComputedMarketMetrics) -> None:
        """Programmatic guardrail: every insight's count/IDs/confidence must match computed metrics."""
        valid_ids = {ev.posting_id for ev in metrics.evidence_index}
        demand_ids = [ev.posting_id for ev in metrics.evidence_index[:5]]
        skill_names = [s.canonical_skill for s in metrics.top_skills]
        skills_by_name = {s.canonical_skill: s for s in metrics.top_skills}

        for ins in llm_brief.insights:
            ins.sample_posting_ids = [pid for pid in ins.sample_posting_ids if pid in valid_ids]
            if ins.dimension == "Demand & Volume":
                ins.confidence = metrics.demand_confidence
                ins.postings_count = metrics.relevant_count
                ins.confidence_reason = metrics.confidence_justification.get("Demand & Volume", ins.confidence_reason)
                ins.sample_posting_ids = ins.sample_posting_ids or demand_ids
            elif ins.dimension == "Compensation":
                ins.confidence = metrics.compensation_confidence
                ins.postings_count = metrics.compensation.disclosed_count
                ins.confidence_reason = metrics.confidence_justification.get("Compensation", ins.confidence_reason)
                ins.sample_posting_ids = ins.sample_posting_ids or metrics.compensation.sample_posting_ids[:5]
            elif ins.dimension == "Skills":
                ins.confidence = metrics.skills_confidence
                ins.confidence_reason = metrics.confidence_justification.get("Skills", ins.confidence_reason)
                lead_name = _first_mentioned(ins.finding, skill_names)
                if lead_name:
                    lead = skills_by_name[lead_name]
                    ins.postings_count = lead.count
                    ins.sample_posting_ids = lead.sample_posting_ids[:6]
                else:
                    ins.postings_count = metrics.postings_with_skills
                    ins.sample_posting_ids = ins.sample_posting_ids or demand_ids
            else:
                ins.postings_count = min(ins.postings_count, metrics.relevant_count)

    def synthesize_brief(self, state: ScoutState) -> dict[str, Any]:
        plan = SearchPlan.model_validate(state.get("search_plan") or {})
        metrics = ComputedMarketMetrics.model_validate(state.get("computed_metrics") or {})
        mem_ctx = MemoryContext.model_validate(state.get("memory_context") or {})
        batch_results = list(state.get("batch_results") or [])
        fallbacks = list(state.get("llm_fallbacks") or [])

        observations: list[str] = []
        for b in batch_results:
            observations.extend(b.get("batch_observations") or [])

        metrics_for_prompt = metrics.model_dump(exclude={"evidence_index"})
        metrics_for_prompt["sample_posting_ids_overall"] = [ev.posting_id for ev in metrics.evidence_index[:12]]
        cur, per = plan.target_currency, plan.pay_period
        comp = metrics.compensation
        metrics_for_prompt["formatted_compensation"] = {
            "median": format_money(comp.median, cur, per),
            "p25": format_money(comp.p25, cur, per),
            "p75": format_money(comp.p75, cur, per),
            "min": format_money(comp.min_val, cur, per),
            "max": format_money(comp.max_val, cur, per),
            "predicted_median": format_money(comp.predicted_median, cur, per),
        }
        historical_delta = compute_historical_delta(
            current_role=plan.canonical_title,
            current_location=plan.location,
            current_relevant=metrics.relevant_count,
            current_median=comp.median,
            current_currency=cur,
            current_skills=[s.canonical_skill for s in metrics.top_skills[:6]],
            past_runs=mem_ctx.relevant_past_runs,
        )
        messages = [
            SystemMessage(content=SYNTHESIZE_BRIEF_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"TARGET ROLE: {plan.canonical_title}\n"
                    f"TARGET LOCATION: {plan.location} ({plan.country_code.upper()})\n"
                    f"TARGET CURRENCY & PERIOD: {cur} ({per})\n\n"
                    f"COMPUTED_METRICS (100% verified — cite ONLY these numbers):\n"
                    f"{json.dumps(metrics_for_prompt, indent=2)}\n\n"
                    f"BATCH_OBSERVATIONS:\n{json.dumps(observations[:12], indent=2)}\n\n"
                    f"HISTORICAL_MEMORY (prior runs & deterministic cross-run delta — keep strictly separate from current counts):\n"
                    f"{json.dumps({'past_runs': [r.model_dump() for r in mem_ctx.relevant_past_runs], 'historical_delta': historical_delta}, indent=2)}\n\n"
                    f"ASSUMPTIONS & BROADENING:\n"
                    f"{json.dumps({'assumptions': state.get('assumptions', []), 'broadening': state.get('broadening_history', [])}, indent=2)}\n\n"
                    f"{_chain_block(state, max_frames=12)}"
                )
            ),
        ]
        kind = "decision"
        try:
            res = self.llm.invoke_structured(MarketBriefLLM, messages, tier="synthesis")
            llm_brief: MarketBriefLLM = res.data
            model_used = res.model_used
            self._fallback_note(fallbacks, "synthesize_brief", res)
        except Exception as exc:
            logger.error("synthesize_brief: all LLMs failed, using deterministic template brief: %s", exc)
            llm_brief = deterministic_brief(metrics, plan)
            fallbacks.append(f"synthesize_brief: all LLMs failed -> deterministic template brief ({str(exc)[:120]})")
            kind, model_used = "fallback", "rule-based"

        self._align_insights(llm_brief, metrics)

        run_notes = RunNotes(
            clarifying_questions=list(state.get("clarification_qa_log") or []),
            postings_fetched=metrics.total_fetched,
            duplicates_removed=metrics.duplicates_removed,
            irrelevant_filtered=metrics.irrelevant_filtered,
            postings_analyzed=metrics.relevant_count,
            batches_processed=metrics.batches_processed,
            search_retries=int(state.get("retry_count") or 0),
            broadening_steps=list(state.get("broadening_history") or []),
            sources_used=sorted(metrics.source_breakdown.keys()),
            assumptions=list(state.get("assumptions") or []),
            memory_applied=list(mem_ctx.applied_notes),
            api_warnings=list(state.get("api_warnings") or []),
            llm_fallbacks=fallbacks,
        )
        brief = MarketBrief(
            role=plan.canonical_title,
            location=plan.location,
            country_code=plan.country_code,
            target_currency=cur,
            pay_period=per,
            summary=llm_brief.summary,
            insights=llm_brief.insights,
            recommendations=llm_brief.recommendations,
            hiring_outlook=llm_brief.hiring_outlook,
            run_notes=run_notes,
            metrics=metrics,
        )
        summary = (
            f"Generated structured MarketBrief (outlook={brief.hiring_outlook.rating}, "
            f"{len(brief.insights)} insights, model={model_used})."
        )
        return {
            "market_brief": brief.model_dump(),
            "brief_json": brief.model_dump_json(indent=2),
            "brief_markdown": render_market_brief_markdown(brief),
            "llm_fallbacks": fallbacks,
            **_emit(state, "synthesize_brief", summary,
                    facts={"outlook": brief.hiring_outlook.rating, "insights": len(brief.insights)},
                    kind=kind, model_used=model_used),
        }

    # ------------------------------------------------------------------
    # Node 8: Drain the memory write queue -> single commit to LangGraph Store
    # ------------------------------------------------------------------
    def save_memory(self, state: ScoutState, *, store: BaseStore) -> dict[str, Any]:
        user_id = state.get("user_id") or "default"
        run_id = state.get("run_id") or f"run_{uuid.uuid4().hex[:10]}"
        brief = MarketBrief.model_validate(state.get("market_brief") or {})
        mem_svc = ContextMemoryService(store)

        queue = list(state.get("memory_queue") or [])
        # The final brief's currency/period is the last (strongest) preference signal.
        queue.append(
            make_memory_event(
                "preference",
                {"preferred_currency": brief.target_currency, "preferred_pay_period": brief.pay_period},
                "save_memory",
            )
        )

        commits: list[dict[str, Any]] = []
        merged_prefs: dict[str, Any] = {}
        for event in queue:  # FIFO: later events override earlier ones
            kind, payload = event.get("kind"), event.get("payload") or {}
            if kind == "preference":
                merged_prefs.update({k: v for k, v in payload.items() if v is not None})
            elif kind == "disambiguation":
                rec = mem_svc.save_disambiguation(
                    user_id, payload.get("term", ""), payload.get("value", ""), field=payload.get("field", "role")
                )
                commits.append({"tier": 3, "kind": "disambiguation", "key": rec.ambiguous_term,
                                "value": rec.resolved_value, "source": event.get("source_node")})
            elif kind == "skill_alias":
                n = mem_svc.save_skill_aliases(payload)
                commits.append({"tier": 3, "kind": "skill_alias", "count": n, "source": event.get("source_node")})

        if merged_prefs:
            mem_svc.update_preferences(user_id=user_id, updates=merged_prefs)
            commits.append({"tier": 1, "kind": "preference", "value": merged_prefs})

        mem_svc.save_episodic_run(
            user_id=user_id,
            record=EpisodicBriefRecord(
                run_id=run_id,
                role=brief.role,
                location=brief.location,
                country_code=brief.country_code,
                currency=brief.target_currency,
                pay_period=brief.pay_period,
                relevant_postings=brief.metrics.relevant_count,
                median_salary=brief.metrics.compensation.median,
                disclosed_share_pct=brief.metrics.compensation.disclosed_share_pct,
                top_skills=[s.canonical_skill for s in brief.metrics.top_skills[:6]],
                hiring_outlook=brief.hiring_outlook.rating,
            ),
        )
        commits.append({"tier": 2, "kind": "episodic_brief", "key": run_id})

        summary = (
            f"Drained memory queue ({len(queue)} event(s)) and committed {len(commits)} write(s) "
            f"to LangGraph Store for run '{run_id}'."
        )
        return {
            "memory_queue": [CLEAR_TOKEN],
            "memory_commits": commits,
            **_emit(state, "save_memory", summary,
                    facts={"committed": [c["kind"] for c in commits]}, kind="memory"),
        }
