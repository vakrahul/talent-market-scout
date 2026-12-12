"""Persistent 3-Tier Context Memory Layer backed by LangGraph's BaseStore.

Architecture (3 purposeful LangGraph Store namespaces):
  Tier 1 — User Preference Memory:     ("users", user_id, "preferences")
      Remembers currency, pay period, work mode, freshness window, and HITL settings across runs.
  Tier 2 — Episodic Brief Memory:      ("users", user_id, "runs")
      Stores compact historical brief summaries so related/repeat runs gain cross-run context
      (e.g., comparing Dallas against a prior Austin brief) without polluting current run math.
  Tier 3 — Domain & Disambiguation:    ("users", user_id, "disambiguations")
                                     + ("global", "skill_aliases")
      Remembers confirmed role/location disambiguations and canonical skill mappings across runs.

Implementation detail:
  `SqliteBackedStore` subclasses LangGraph's `InMemoryStore` (`BaseStore`) and persists every
  `PutOp` atomically to SQLite (WAL mode) while hydrating on startup. This guarantees 100%
  compatibility with LangGraph's sync/async `BaseStore` contract, thread safety during parallel
  `Send()` branches, and durable cross-restart persistence without external database setup.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from langgraph.store.base import BaseStore, Op, PutOp, Result
from langgraph.store.memory import InMemoryStore

from scout.models.schemas import (
    DisambiguationRecord,
    EpisodicBriefRecord,
    MemoryContext,
    UserPreferences,
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Lightweight domain & geographic synonym clusters for semantic Tier-2 episodic recall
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


class SqliteBackedStore(InMemoryStore):
    """Durable SQLite-persisted LangGraph BaseStore (sync + async compatible)."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        super().__init__()
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS langgraph_store_items (
                namespace TEXT NOT NULL,
                item_key TEXT NOT NULL,
                value_json TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (namespace, item_key)
            )
            """
        )
        self._conn.commit()
        self._hydrate_from_sqlite()

    def _hydrate_from_sqlite(self) -> None:
        """Load persisted items back into the InMemoryStore index on startup."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT namespace, item_key, value_json FROM langgraph_store_items"
            ).fetchall()
            if not rows:
                return
            ops: list[Op] = []
            for ns_json, key, val_json in rows:
                ns = tuple(json.loads(ns_json))
                val = json.loads(val_json)
                ops.append(PutOp(namespace=ns, key=key, value=val))
            super().batch(ops)

    def _persist_ops(self, ops: Iterable[Op]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            changed = False
            for op in ops:
                if isinstance(op, PutOp):
                    ns_json = json.dumps(list(op.namespace))
                    if op.value is None:
                        self._conn.execute(
                            "DELETE FROM langgraph_store_items WHERE namespace = ? AND item_key = ?",
                            (ns_json, op.key),
                        )
                    else:
                        self._conn.execute(
                            """
                            INSERT INTO langgraph_store_items (namespace, item_key, value_json, updated_at)
                            VALUES (?, ?, ?, ?)
                            ON CONFLICT(namespace, item_key)
                            DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                            """,
                            (ns_json, op.key, json.dumps(op.value, default=str), now),
                        )
                    changed = True
            if changed:
                self._conn.commit()

    def batch(self, ops: Iterable[Op]) -> list[Result]:
        op_list = list(ops)
        with self._lock:
            results = super().batch(op_list)
            self._persist_ops(op_list)
            return results

    async def abatch(self, ops: Iterable[Op]) -> list[Result]:
        op_list = list(ops)
        results = await super().abatch(op_list)
        self._persist_ops(op_list)
        return results

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def create_memory_store(db_path: str | Path = ":memory:") -> SqliteBackedStore:
    """Factory for creating a durable LangGraph Store instance."""
    return SqliteBackedStore(db_path=db_path)


class ContextMemoryService:
    """High-level 3-tier memory helper operating strictly through LangGraph's BaseStore API."""

    PREFS_KEY = "profile"
    SKILL_ALIASES_NS = ("global", "skill_aliases")

    def __init__(self, store: BaseStore) -> None:
        self.store = store

    # --- Namespaces ---

    @staticmethod
    def _prefs_ns(user_id: str) -> tuple[str, ...]:
        return ("users", user_id or "default", "preferences")

    @staticmethod
    def _runs_ns(user_id: str) -> tuple[str, ...]:
        return ("users", user_id or "default", "runs")

    @staticmethod
    def _disambig_ns(user_id: str) -> tuple[str, ...]:
        return ("users", user_id or "default", "disambiguations")

    # --- Tier 1: User Preference Memory ---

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
            if key in data and value is not None:
                if key == "preferred_currency":
                    value = str(value).strip().upper()[:3]
                data[key] = value
        data["updated_at"] = datetime.now(timezone.utc).isoformat()
        updated = UserPreferences.model_validate(data)
        self.store.put(self._prefs_ns(user_id), self.PREFS_KEY, updated.model_dump())
        return updated

    # --- Tier 2: Episodic Brief Memory ---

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
            # Weight exact matches 2x over synonym/regional matches + mild recency decay
            score = (
                (2.0 * exact_hits + 0.75 * max(0, semantic_hits)) / max(1, len(query_exact))
                + max(0.0, 0.25 - idx * 0.02)
            )
            scored.append((score, rec))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [rec for _, rec in scored[:limit]]

    # --- Tier 3: Disambiguations & Learned Skill Aliases ---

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

    def get_skill_aliases(self) -> dict[str, str]:
        items = self.store.search(self.SKILL_ALIASES_NS, limit=500)
        aliases: dict[str, str] = {}
        for item in items:
            if isinstance(item.value, dict) and "canonical" in item.value:
                aliases[item.key] = str(item.value["canonical"])
        return aliases

    def save_skill_aliases(self, new_aliases: dict[str, str]) -> int:
        saved = 0
        now = datetime.now(timezone.utc).isoformat()
        for raw, canonical in (new_aliases or {}).items():
            key = raw.strip().lower()
            canon = canonical.strip()
            if not key or not canon or key == canon.lower():
                continue
            self.store.put(
                self.SKILL_ALIASES_NS,
                key,
                {"raw": key, "canonical": canon, "updated_at": now},
            )
            saved += 1
        return saved

    # --- Unified Hydration & Inspection ---

    def hydrate_context(self, user_id: str, raw_query: str) -> MemoryContext:
        """Load all 3 tiers of context memory for the start of a graph run."""
        prefs = self.get_preferences(user_id)
        past_runs = self.recall_relevant_runs(user_id, raw_query, limit=3)
        disambigs = self.get_disambiguations(user_id)
        aliases = self.get_skill_aliases()

        notes: list[str] = []
        if prefs.preferred_currency:
            notes.append(f"Saved currency preference: {prefs.preferred_currency}")
        if prefs.preferred_pay_period:
            notes.append(f"Saved pay period preference: {prefs.preferred_pay_period}")
        if prefs.preferred_work_mode and prefs.preferred_work_mode not in ("any", "unspecified"):
            notes.append(f"Saved work mode preference: {prefs.preferred_work_mode}")
        if past_runs:
            notes.append(
                f"Recalled {len(past_runs)} relevant prior market brief(s) for historical context"
            )
        if disambigs:
            notes.append(f"Loaded {len(disambigs)} saved term disambiguation(s)")
        if aliases:
            notes.append(f"Loaded {len(aliases)} learned canonical skill alias(es)")

        return MemoryContext(
            user_id=user_id or "default",
            preferences=prefs,
            relevant_past_runs=past_runs,
            disambiguations=disambigs,
            learned_skill_aliases=aliases,
            applied_notes=notes,
        )

    def inspect_memory(self, user_id: str = "default") -> dict[str, Any]:
        """Return a complete JSON snapshot of all 3 memory tiers for UI/CLI inspection."""
        return {
            "user_id": user_id or "default",
            "tier1_preferences": self.get_preferences(user_id).model_dump(),
            "tier2_episodic_runs": [r.model_dump() for r in self.list_runs(user_id, limit=25)],
            "tier3_disambiguations": {
                k: v.model_dump() for k, v in self.get_disambiguations(user_id).items()
            },
            "tier3_learned_skill_aliases": self.get_skill_aliases(),
        }

    def clear_user_memory(self, user_id: str = "default", include_global_aliases: bool = False) -> None:
        """Delete stored memory items for a user (useful for demos and testing)."""
        for ns in (self._prefs_ns(user_id), self._runs_ns(user_id), self._disambig_ns(user_id)):
            for item in self.store.search(ns, limit=500):
                self.store.delete(ns, item.key)
        if include_global_aliases:
            for item in self.store.search(self.SKILL_ALIASES_NS, limit=500):
                self.store.delete(self.SKILL_ALIASES_NS, item.key)
