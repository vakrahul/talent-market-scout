"""Generate reproducible live sample runs committed in samples/.

Run 1 (Clear):     'Data Analyst, Bangalore' -> skips Pause #1, fetches real Adzuna India postings.
Run 2 (Ambiguous): 'Engineer, Texas' -> triggers Pause #1 (clarification) AND Pause #2 (plan review),
                   then fetches >200 real Adzuna US postings analyzed via parallel Send() batches.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from scout.config import Settings
from scout.service import ScoutService


def _answer_for_question(q: dict[str, Any]) -> str:
    field = (q.get("field") or "").lower()
    qtext = (q.get("question") or "").lower()
    if "role" in field or "discipline" in qtext or "type of engineer" in qtext or "specializ" in qtext:
        return "Software Engineer (Backend / Full-Stack)"
    if "location" in field or "city" in qtext or "metro" in qtext or "texas" in qtext:
        return "Austin, TX"
    if "senior" in field or "level" in qtext or "experience" in qtext:
        return "Mid to Senior level"
    if "work" in field or "remote" in qtext or "hybrid" in qtext:
        return "Hybrid or Remote"
    if "currency" in field or "pay" in qtext or "salary" in qtext:
        return "USD annual"
    opts = q.get("suggested_options") or []
    return opts[0] if opts else str(q.get("default_if_skipped") or "Software Engineer")


def run_clear_sample() -> None:
    print("\n=== SAMPLE 1: CLEAR REQUEST ('Data Analyst, Bangalore') ===")
    t0 = time.time()
    settings = Settings(max_tool_calls_per_attempt=2, batch_size=30)
    svc = ScoutService(settings=settings)
    svc.memory.clear_user_memory("sample_clear_user")

    res = svc.start_run(
        raw_request="Data Analyst, Bangalore",
        user_id="sample_clear_user",
        require_plan_approval=False,
    )
    elapsed = round(time.time() - t0, 2)
    print(f"Status: {res['status']} ({elapsed}s)")
    for step in res["node_trace"]:
        print(f"  [{step['node']}] {step['summary']}")

    if res["status"] != "completed":
        raise RuntimeError(f"Expected clear request to complete directly, but got pause: {res['interrupt']}")

    out = Path("samples/clear_data_analyst_bangalore")
    out.mkdir(parents=True, exist_ok=True)
    (out / "brief.json").write_text(res["brief_json"], encoding="utf-8")
    (out / "brief.md").write_text(res["brief_markdown"], encoding="utf-8")
    meta = {
        "scenario": "clear_request",
        "request": "Data Analyst, Bangalore",
        "thread_id": res["thread_id"],
        "clarifying_questions_asked": res["market_brief"]["run_notes"]["clarifying_questions"],
        "search_plan": res["search_plan"],
        "node_trace": res["node_trace"],
        "context_chain": res["context_chain"],
        "memory_commits": res["memory_commits"],
        "elapsed_seconds": elapsed,
    }
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    m = res["market_brief"]["metrics"]
    print(
        f"SAVED {out}: relevant={m['relevant_count']}, fetched={m['total_fetched']}, "
        f"batches={m['batches_processed']}, disclosed_pay={m['compensation']['disclosed_count']} "
        f"({m['compensation']['disclosed_share_pct']}%), median={m['compensation']['median']} {m['compensation']['currency']}"
    )


def run_ambiguous_sample() -> None:
    print("\n=== SAMPLE 2: AMBIGUOUS REQUEST ('Engineer, Texas') ===")
    t0 = time.time()
    settings = Settings(max_tool_calls_per_attempt=6, batch_size=30)
    svc = ScoutService(settings=settings)
    svc.memory.clear_user_memory("sample_ambiguous_user")

    # Turn 1: Expect HITL Pause #1 (clarification)
    res1 = svc.start_run(
        raw_request="Engineer, Texas",
        user_id="sample_ambiguous_user",
        require_plan_approval=True,
    )
    print(f"Turn 1 status: {res1['status']} | pause={res1.get('interrupt', {}).get('pause_type')}")
    if res1["status"] != "paused" or res1["interrupt"]["pause_type"] != "clarification":
        raise RuntimeError(f"Expected clarification pause, got: {res1['status']} / {res1.get('interrupt')}")

    questions = res1["interrupt"]["questions"]
    answers: dict[str, str] = {}
    print("Clarifying questions asked by agent:")
    for q in questions:
        ans = _answer_for_question(q)
        answers[q["id"]] = ans
        print(f"  Q ({q['id']}): {q['question']}")
        print(f"  A: {ans}")

    # Turn 2: Resume with answers -> Expect HITL Pause #2 (plan_approval)
    res2 = svc.resume_run(res1["thread_id"], {"answers": answers})
    print(f"Turn 2 status: {res2['status']} | pause={res2.get('interrupt', {}).get('pause_type')}")
    if res2["status"] != "paused" or res2["interrupt"]["pause_type"] != "plan_approval":
        raise RuntimeError(f"Expected plan_approval pause, got: {res2['status']} / {res2.get('interrupt')}")

    # Turn 3: Approve plan with target_postings=250 to demonstrate >200 real postings via parallel Send()!
    res3 = svc.resume_run(
        res1["thread_id"],
        {"approved": True, "edited_plan": {"target_postings": 250}},
    )
    elapsed = round(time.time() - t0, 2)
    print(f"Turn 3 status: {res3['status']} ({elapsed}s)")
    for step in res3["node_trace"]:
        print(f"  [{step['node']}] {step['summary']}")

    if res3["status"] != "completed":
        raise RuntimeError(f"Expected completion, got: {res3['status']} / {res3.get('interrupt')}")

    out = Path("samples/ambiguous_engineer_texas")
    out.mkdir(parents=True, exist_ok=True)
    (out / "brief.json").write_text(res3["brief_json"], encoding="utf-8")
    (out / "brief.md").write_text(res3["brief_markdown"], encoding="utf-8")
    meta = {
        "scenario": "ambiguous_request_with_hitl_pauses",
        "request": "Engineer, Texas",
        "thread_id": res3["thread_id"],
        "clarifying_questions_asked": res3["market_brief"]["run_notes"]["clarifying_questions"],
        "plan_edits_applied": {"target_postings": 250},
        "approved_search_plan": res3["search_plan"],
        "node_trace": res3["node_trace"],
        "context_chain": res3["context_chain"],
        "memory_commits": res3["memory_commits"],
        "elapsed_seconds": elapsed,
    }
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    m = res3["market_brief"]["metrics"]
    print(
        f"SAVED {out}: relevant={m['relevant_count']}, fetched={m['total_fetched']}, "
        f"batches={m['batches_processed']}, disclosed_pay={m['compensation']['disclosed_count']} "
        f"({m['compensation']['disclosed_share_pct']}%), median={m['compensation']['median']} {m['compensation']['currency']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["clear", "ambiguous", "both"], default="both")
    args = parser.parse_args()
    if args.only in ("clear", "both"):
        run_clear_sample()
    if args.only in ("ambiguous", "both"):
        run_ambiguous_sample()


if __name__ == "__main__":
    main()
