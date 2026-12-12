"""3-Tier Context Memory Layer built directly on LangGraph's official SqliteStore / BaseStore.

Uses LangGraph's native persistence primitives (zero custom storage wrappers):
  - `langgraph.store.sqlite.SqliteStore` for durable cross-restart SQLite storage
  - `langgraph.store.memory.InMemoryStore` for isolated in-memory unit tests

3 clean, user-choice-driven namespaces:
  Tier 1 — User Preferences:       ("users", user_id, "preferences")
      Currency, pay period, work mode, and HITL settings explicitly chosen by the user.
  Tier 2 — Episodic Brief History: ("users", user_id, "runs")
      Compact summaries of the user's completed briefs, recalled via role/geo matching
      to compute deterministic cross-run market deltas without polluting current metrics.
  Tier 3 — Confirmed User Choices: ("users", user_id, "disambiguations")
      Shorthand terms the user explicitly clarified at Pause #1 (e.g. "engineer" ->
      "Software Engineer"), surfaced as top suggestions on future runs and removable anytime.
"""

from __future__ import annotations

import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langgraph.store.sqlite import SqliteStore

from scout.models.schemas import (
    DisambiguationRecord,
    EpisodicBriefRecord,
    MemoryContext,
    UserPreferences,
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Lightweight domain & geographic synonym clusters for Tier-2 episodic brief recall
_SYNONYM_GROUPS: tuple[set[str], ...] = (
    {"bangalore", "bengaluru", "karnataka", "india"},
    {"mumbai", "bombay", "maharashtra", "india"},
    {"hyderabad", "telangana", "india"},
    {"delhi", "ncr", "gurgaon", "gurugram", "noida", "india"},
    {"austin", "dallas", "houston", "san", "antonio", "texas", "tx", "usa", "us"},
    {"sf", "francisco", "bay", "los", "angeles", "california", "ca", "usa", "us"},
    {"nyc", "manhattan", "brooklyn", "york", "ny", "usa", "us"},
    {"london", "manchester", "uk", "britain", "gb"},
    {"swe", "sde", "software", "backend", "fullstack", "frontend", "developer", "engineer"},
    {"data", "analytics", "analyst", "bi", "intelligence", "sql"},
    {"ml", "ai", "machine", "learning", "scientist", "llm", "genai"},
    {"devops", "sre", "platform", "infrastructure", "cloud", "kubernetes", "k8s"},
    {"pm", "product", "manager", "owner"},
)

_TOKEN_EXPANSION: dict[str, set[str]] = {}
for _grp in _SYNONYM_GROUPS:
    for _tok in _grp:
        _TOKEN_EXPANSION.setdefault(_tok, set()).update(_grp)


def _tokenize(text: str) -> set[str]:
    stop = {"in", "at", "for", "the", "a", "an", "of", "and", "or", "role", "job", "jobs"}
    return {t for t in _TOKEN_RE.findall((text or "").lower()) if len(t) > 1 and t not in stop}


def _expand_tokens(tokens: set[str]) -> set[str]:
    expanded = set(tokens)
    for t in tokens:
        expanded.update(_TOKEN_EXPANSION.get(t, ()))
    return expanded


def create_memory_store(db_path: str | Path = ":memory:") -> BaseStore:
    """Create a built-in LangGraph Store (`SqliteStore` on disk, `InMemoryStore` in RAM)."""
    path_str = str(db_path)
    if path_str == ":memory:":
        return InMemoryStore()
    path = Path(path_str)
    path.parent.mkdir(parents=True, exist_ok=True)
    # isolation_level=None lets LangGraph's SqliteStore manage explicit BEGIN/COMMIT transactions
    conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
    conn.execute("PRAGMA journal_mode=WAL;")
    store = SqliteStore(conn)
    store.setup()
    return store


def close_memory_store(store: BaseStore) -> None:
    """Safely close the underlying SQLite connection if backed by SqliteStore."""
    conn = getattr(store, "conn", None)
    if conn is not None:
        conn.close()


def compute_historical_delta(
    current_role: str,
    current_location: str,
    current_relevant: int,
    current_median: float | None,
    current_currency: str,
    current_skills: list[str],
    past_runs: list[EpisodicBriefRecord],
) -> dict[str, Any] | None:
    """Compute a deterministic cross-run market delta against the most relevant prior brief."""
    if not past_runs:
        return None
    baseline = past_runs[0]
    delta: dict[str, Any] = {
        "baseline_run_id": baseline.run_id,
        "baseline_role": baseline.role,
        "baseline_location": baseline.location,
        "baseline_created_at": baseline.created_at,
        "volume_delta": current_relevant - baseline.relevant_postings,
        "baseline_volume": baseline.relevant_postings,
    }
    if (
        current_median is not None
        and baseline.median_salary is not None
        and baseline.median_salary > 0
        and baseline.currency.upper() == current_currency.upper()
    ):
        pct = round(((current_median - baseline.median_salary) / baseline.median_salary) * 100.0, 1)
        delta["median_salary_delta_pct"] = pct
        delta["baseline_median"] = baseline.median_salary
        delta["currency"] = current_currency
    prev_set = set(baseline.top_skills)
    curr_set = set(current_skills[:6])
    delta["shared_top_skills"] = sorted(curr_set & prev_set)
    delta["new_top_skills"] = sorted(curr_set - prev_set)
    return delta


class ContextMemoryService:
    """High-level 3-tier user-choice memory service built on LangGraph's BaseStore API."""

    PREFS_KEY = "profile"

    def __init__(self, store: BaseStore) -> None:
        self.store = store

    @staticmethod
    def _prefs_ns(user_id: str) -> tuple[str, ...]:
        return ("users", user_id or "default", "preferences")

    @staticmethod
    def _runs_ns(user_id: str) -> tuple[str, ...]:
        return ("users", user_id or "default", "runs")

    @staticmethod
    def _disambig_ns(user_id: str) -> tuple[str, ...]:
        return ("users", user_id or "default", "disambiguations")

    # --- Tier 1: User Preferences ---

    def get_preferences(self, user_id: str = "default") -> UserPreferences:
        item = self.store.get(self._prefs_ns(user_id), self.PREFS_KEY)
        if item and isinstance(item.value, dict):
            return UserPreferences.model_validate(item.value)
        return UserPreferences()

    def update_preferences(
        self,
        user_id: str = "default",
        updates: dict[str, Any] | None = None,
    ) -> UserPreferences:
        current = self.get_preferences(user_id)
        data = current.model_dump()
        for key, value in (updates or {}).items():
            if key in data:
                if value is None or value == "":
                    data[key] = None
                elif key == "preferred_currency":
                    data[key] = str(value).strip().upper()[:3]
                else:
                    data[key] = value
        data["updated_at"] = datetime.now(timezone.utc).isoformat()
        updated = UserPreferences.model_validate(data)
        self.store.put(self._prefs_ns(user_id), self.PREFS_KEY, updated.model_dump())
        return updated

    # --- Tier 2: Episodic Brief History ---

    def save_episodic_run(self, user_id: str, record: EpisodicBriefRecord) -> None:
        self.store.put(self._runs_ns(user_id), record.run_id, record.model_dump())

    def list_runs(self, user_id: str = "default", limit: int = 20) -> list[EpisodicBriefRecord]:
        items = self.store.search(self._runs_ns(user_id), limit=limit)
        records: list[EpisodicBriefRecord] = []
        for item in items:
            if isinstance(item.value, dict):
                try:
                    records.append(EpisodicBriefRecord.model_validate(item.value))
                except Exception:
                    continue
        records.sort(key=lambda r: r.created_at, reverse=True)
        return records

    def recall_relevant_runs(
        self,
        user_id: str,
        raw_query: str,
        limit: int = 3,
    ) -> list[EpisodicBriefRecord]:
        """Recall past briefs using exact + domain/geo synonym expansion and recency decay."""
        all_runs = self.list_runs(user_id=user_id, limit=50)
        if not all_runs:
            return []
        query_exact = _tokenize(raw_query)
        if not query_exact:
            return all_runs[:limit]
        query_expanded = _expand_tokens(query_exact)

        scored: list[tuple[float, EpisodicBriefRecord]] = []
        for idx, rec in enumerate(all_runs):
            rec_exact = _tokenize(f"{rec.role} {rec.location} {' '.join(rec.top_skills)}")
            rec_expanded = _expand_tokens(rec_exact)
            exact_hits = len(query_exact & rec_exact)
            semantic_hits = len(query_expanded & rec_expanded) - exact_hits
            if exact_hits == 0 and semantic_hits == 0:
                continue
            score = (
                (2.0 * exact_hits + 0.75 * max(0, semantic_hits)) / max(1, len(query_exact))
                + max(0.0, 0.25 - idx * 0.02)
            )
            scored.append((score, rec))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [rec for _, rec in scored[:limit]]

    # --- Tier 3: User-Confirmed Term Disambiguations ---

    def save_disambiguation(
        self,
        user_id: str,
        ambiguous_term: str,
        resolved_value: str,
        field: str = "role",
    ) -> DisambiguationRecord:
        norm_key = ambiguous_term.strip().lower()
        existing_item = self.store.get(self._disambig_ns(user_id), norm_key)
        count = 1
        if existing_item and isinstance(existing_item.value, dict):
            prev = existing_item.value
            if str(prev.get("resolved_value", "")).lower() == resolved_value.strip().lower():
                count = int(prev.get("confirmed_count", 1)) + 1

        record = DisambiguationRecord(
            ambiguous_term=norm_key,
            resolved_value=resolved_value.strip(),
            field="location" if field == "location" else "role",
            confirmed_count=count,
            updated_at=datetime.now(timezone.utc).isoformat(),
        )
        self.store.put(self._disambig_ns(user_id), norm_key, record.model_dump())
        return record

    def delete_disambiguation(self, user_id: str, ambiguous_term: str) -> None:
        self.store.delete(self._disambig_ns(user_id), ambiguous_term.strip().lower())

    def get_disambiguations(self, user_id: str = "default") -> dict[str, DisambiguationRecord]:
        items = self.store.search(self._disambig_ns(user_id), limit=100)
        out: dict[str, DisambiguationRecord] = {}
        for item in items:
            if isinstance(item.value, dict):
                try:
                    rec = DisambiguationRecord.model_validate(item.value)
                    out[rec.ambiguous_term] = rec
                except Exception:
                    continue
        return out

    # --- Unified Hydration & Inspection ---

    def hydrate_context(self, user_id: str, raw_query: str) -> MemoryContext:
        """Load all 3 user-choice memory tiers from LangGraph Store at run start."""
        prefs = self.get_preferences(user_id)
        past_runs = self.recall_relevant_runs(user_id, raw_query, limit=3)
        disambigs = self.get_disambiguations(user_id)

        notes: list[str] = []
        if prefs.preferred_currency:
            notes.append(f"Saved currency preference: {prefs.preferred_currency}")
        if prefs.preferred_pay_period:
            notes.append(f"Saved pay period preference: {prefs.preferred_pay_period}")
        if prefs.preferred_work_mode and prefs.preferred_work_mode not in ("any", "unspecified"):
            notes.append(f"Saved work mode preference: {prefs.preferred_work_mode}")
        if past_runs:
            notes.append(
                f"Recalled {len(past_runs)} relevant prior market brief(s) for historical comparison"
            )
        if disambigs:
            notes.append(f"Loaded {len(disambigs)} confirmed term choice(s)")

        return MemoryContext(
            user_id=user_id or "default",
            preferences=prefs,
            relevant_past_runs=past_runs,
            disambiguations=disambigs,
            applied_notes=notes,
        )

    def inspect_memory(self, user_id: str = "default") -> dict[str, Any]:
        """Return a clean JSON snapshot of all 3 user memory tiers for UI/CLI inspection."""
        return {
            "user_id": user_id or "default",
            "store_backend": type(self.store).__name__,
            "tier1_preferences": self.get_preferences(user_id).model_dump(),
            "tier2_episodic_runs": [r.model_dump() for r in self.list_runs(user_id, limit=25)],
            "tier3_disambiguations": {
                k: v.model_dump() for k, v in self.get_disambiguations(user_id).items()
            },
        }

    def clear_user_memory(self, user_id: str = "default") -> None:
        """Delete all stored memory items for a user."""
        for ns in (self._prefs_ns(user_id), self._runs_ns(user_id), self._disambig_ns(user_id)):
            for item in self.store.search(ns, limit=500):
                self.store.delete(ns, item.key)
