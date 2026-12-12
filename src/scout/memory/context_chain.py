"""Short-term Context Chain + long-term Memory Write Queue.

Two complementary memory structures that live inside the LangGraph state:

1. Context Chain (short-term working memory, node by node)
   - Every node pushes one compact `ContextFrame` (what it decided + key facts).
   - The channel uses a custom reducer that behaves like a bounded FIFO queue
     (oldest frames are evicted beyond `MAX_CONTEXT_FRAMES`) and stamps a
     monotonically increasing `seq`, so the chain stays ordered and replay-safe.
   - Downstream LLM nodes receive `render_context_chain(...)` in their prompt, so
     each reasoning step sees the decisions made before it (chain of context).

2. Memory Write Queue (long-term memory, committed once)
   - Nodes never write to the LangGraph Store mid-run. They *enqueue*
     `MemoryEvent`s (preference / disambiguation / skill_alias).
   - The terminal `save_memory` node drains the queue FIFO, commits to the Store,
     and clears the queue with a `{"op": "clear"}` token.
   - Result: a paused/abandoned or crashed run never pollutes long-term memory,
     and `interrupt()` replays can never double-write.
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
        "kind": kind,  # decision | observation | fallback | memory
        "summary": summary,
        "facts": compact_facts,
        "model_used": model_used,
        "ts": _now(),
    }


def context_chain_reducer(
    left: list[dict[str, Any]] | None,
    right: list[dict[str, Any]] | dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Append frames in order, stamp `seq`, and keep only the newest MAX_CONTEXT_FRAMES (FIFO)."""
    chain = list(left or [])
    if right is None:
        return chain
    incoming = [right] if isinstance(right, dict) else list(right)
    last_seq = chain[-1].get("seq", len(chain)) if chain else 0
    for frame in incoming:
        if not isinstance(frame, dict):
            continue
        last_seq += 1
        stamped = dict(frame)
        stamped["seq"] = last_seq
        chain.append(stamped)
    if len(chain) > MAX_CONTEXT_FRAMES:
        chain = chain[-MAX_CONTEXT_FRAMES:]
    return chain


def memory_queue_reducer(
    left: list[dict[str, Any]] | None,
    right: list[dict[str, Any]] | dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """FIFO queue of pending long-term memory events; `{"op": "clear"}` empties it."""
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
    """Render the newest frames as a compact prompt block (oldest -> newest)."""
    frames = list(chain or [])[-max_frames:]
    if not frames:
        return "WORKING CONTEXT CHAIN: (empty — this is the first reasoning step)"
    lines = [
        f"WORKING CONTEXT CHAIN (short-term memory, oldest -> newest, last {len(frames)} frame(s)):"
    ]
    for f in frames:
        facts = ", ".join(f"{k}={v}" for k, v in (f.get("facts") or {}).items())
        tag = f" [{f['kind'].upper()}]" if f.get("kind") in ("fallback", "memory") else ""
        line = f"#{f.get('seq', '?')} {f.get('node')}{tag}: {f.get('summary')}"
        if facts:
            line += f" | {facts}"
        lines.append(line)
    return "\n".join(lines)
