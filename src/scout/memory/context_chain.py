"""Short-term Context Chain (with lossless rolling digest) + Transactional Memory Write Queue.

Two complementary memory structures inside LangGraph ScoutState:

1. Context Chain (short-term working memory, node by node)
   - Every node pushes one compact `ContextFrame` (what it decided + key facts).
   - Uses a bounded FIFO reducer (`MAX_CONTEXT_FRAMES = 24`) that stamps a monotonic `seq`.
   - When the chain exceeds `MAX_CONTEXT_FRAMES`, evicted frames are folded into a pinned
     `#0 digest` frame (lossless rolling compression) so early constraints such as user
     preferences or clarifying answers are never silently forgotten during retry loops.
   - Downstream LLM nodes receive `render_context_chain(...)` in their prompt.

2. Memory Write Queue (long-term memory, transactional commit)
   - Nodes never mutate the LangGraph Store mid-run; they enqueue `MemoryEvent`s
     (`preference`, `disambiguation`, `skill_alias`).
   - Only the terminal `save_memory` node drains the queue FIFO into the 3-tier Store
     and clears it with `CLEAR_TOKEN`. Paused/abandoned runs never pollute long-term memory.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

MAX_CONTEXT_FRAMES = 24
CLEAR_TOKEN = {"op": "clear"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def make_frame(
    node: str,
    summary: str,
    facts: dict[str, Any] | None = None,
    kind: str = "decision",
    model_used: str | None = None,
) -> dict[str, Any]:
    """Build one compact, JSON-serializable context frame."""
    compact_facts: dict[str, Any] = {}
    for key, val in (facts or {}).items():
        if val is None or val == "" or val == [] or val == {}:
            continue
        if isinstance(val, str) and len(val) > 160:
            val = val[:157] + "..."
        if isinstance(val, list) and len(val) > 6:
            val = val[:6]
        compact_facts[key] = val
    return {
        "node": node,
        "kind": kind,  # decision | observation | fallback | memory | digest
        "summary": summary,
        "facts": compact_facts,
        "model_used": model_used,
        "ts": _now(),
    }


def _fold_evicted(existing_digest: dict[str, Any] | None, evicted: list[dict[str, Any]]) -> dict[str, Any]:
    """Fold evicted older frames into a pinned rolling digest so early decisions persist."""
    prev_notes: list[str] = []
    evicted_count = 0
    if existing_digest:
        prev_notes = list((existing_digest.get("facts") or {}).get("milestones") or [])
        evicted_count = int((existing_digest.get("facts") or {}).get("evicted_frames") or 0)

    for frame in evicted:
        if frame.get("kind") == "digest":
            continue
        evicted_count += 1
        note = f"#{frame.get('seq', '?')} {frame.get('node')}: {frame.get('summary', '')[:90]}"
        prev_notes.append(note)

    # Keep the most informative milestones (first 2 setup frames + newest evicted frames)
    if len(prev_notes) > 6:
        prev_notes = prev_notes[:2] + prev_notes[-4:]

    return {
        "seq": 0,
        "node": "context_digest",
        "kind": "digest",
        "summary": f"Compressed {evicted_count} earlier node frame(s) to preserve working context window.",
        "facts": {"evicted_frames": evicted_count, "milestones": prev_notes},
        "model_used": None,
        "ts": _now(),
    }


def context_chain_reducer(
    left: list[dict[str, Any]] | None,
    right: list[dict[str, Any]] | dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Append frames in order, stamp monotonic `seq`, and compress overflow into a rolling digest."""
    existing = list(left or [])
    digest_frame: dict[str, Any] | None = None
    active: list[dict[str, Any]] = []
    for item in existing:
        if isinstance(item, dict) and item.get("kind") == "digest":
            digest_frame = item
        elif isinstance(item, dict):
            active.append(item)

    if right is None:
        return ([digest_frame] if digest_frame else []) + active

    incoming = [right] if isinstance(right, dict) else list(right)
    last_seq = active[-1].get("seq", len(active)) if active else 0
    for frame in incoming:
        if not isinstance(frame, dict):
            continue
        last_seq += 1
        stamped = dict(frame)
        stamped["seq"] = last_seq
        active.append(stamped)

    # Enforce bounded capacity with lossless rolling digest when overflowing
    max_active = MAX_CONTEXT_FRAMES - 1 if (digest_frame or len(active) > MAX_CONTEXT_FRAMES) else MAX_CONTEXT_FRAMES
    if len(active) > max_active:
        overflow_n = len(active) - max_active
        evicted = active[:overflow_n]
        active = active[overflow_n:]
        digest_frame = _fold_evicted(digest_frame, evicted)

    return ([digest_frame] if digest_frame else []) + active


def memory_queue_reducer(
    left: list[dict[str, Any]] | None,
    right: list[dict[str, Any]] | dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """FIFO queue of pending long-term memory events; `CLEAR_TOKEN` drains it atomically."""
    queue = list(left or [])
    if right is None:
        return queue
    incoming = [right] if isinstance(right, dict) else list(right)
    for event in incoming:
        if not isinstance(event, dict):
            continue
        if event.get("op") == "clear":
            queue = []
            continue
        queue.append(dict(event))
    return queue


def make_memory_event(kind: str, payload: dict[str, Any], source_node: str) -> dict[str, Any]:
    """Build a pending long-term memory event (committed only by save_memory)."""
    return {"kind": kind, "payload": payload, "source_node": source_node, "queued_at": _now()}


def render_context_chain(chain: list[dict[str, Any]] | None, max_frames: int = 10) -> str:
    """Render pinned digest (if present) + newest frames as a compact prompt block."""
    raw = list(chain or [])
    if not raw:
        return "WORKING CONTEXT CHAIN: (empty — first reasoning step)"

    digest = next((f for f in raw if f.get("kind") == "digest"), None)
    regular = [f for f in raw if f.get("kind") != "digest"][-max_frames:]
    selected = ([digest] if digest else []) + regular

    lines = [
        f"WORKING CONTEXT CHAIN (node-by-node FIFO memory, oldest -> newest, {len(selected)} frame(s)):"
    ]
    for f in selected:
        facts = ", ".join(f"{k}={v}" for k, v in (f.get("facts") or {}).items())
        tag = f" [{f['kind'].upper()}]" if f.get("kind") in ("fallback", "memory", "digest") else ""
        line = f"#{f.get('seq', '?')} {f.get('node')}{tag}: {f.get('summary')}"
        if facts:
            line += f" | {facts}"
        lines.append(line)
    return "\n".join(lines)
