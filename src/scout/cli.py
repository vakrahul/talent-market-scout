"""Interactive CLI for running Talent Market Scout Agent from the terminal."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
import uvicorn
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Confirm, Prompt

from scout.service import ScoutService

app = typer.Typer(help="Talent Market Scout Agent — LangGraph HITL Market Intelligence CLI.")
console = Console()


@app.command()
def run(
    request: str = typer.Argument(..., help="Hiring request, e.g. 'Data Analyst, Bangalore' or 'Engineer, Texas'"),
    user_id: str = typer.Option("default", "--user", "-u", help="User profile ID for 3-tier LangGraph Store memory."),
    skip_plan_approval: bool = typer.Option(
        False, "--skip-plan-approval", help="Skip optional HITL Pause #2 (search plan review)."
    ),
    output_dir: Optional[Path] = typer.Option(
        None, "--out", "-o", help="Optional directory to save brief.json, brief.md, and run_metadata.json."
    ),
) -> None:
    """Run an interactive end-to-end Talent Market Scout session (supports both HITL pauses)."""
    svc = ScoutService()
    console.print(Panel(f"[bold cyan]Scouting:[/bold cyan] {request}\n[dim]User memory profile: {user_id}[/dim]"))

    res = svc.start_run(
        raw_request=request,
        user_id=user_id,
        require_plan_approval=not skip_plan_approval,
    )

    while res["status"] == "paused" and res.get("interrupt"):
        intr = res["interrupt"]
        ptype = intr.get("pause_type")

        if ptype == "clarification":
            console.print(
                Panel(
                    f"[bold yellow]HITL Pause #1 — Clarification Required[/bold yellow]\n{intr.get('reasoning', '')}",
                    border_style="yellow",
                )
            )
            answers: dict[str, str] = {}
            for q in intr.get("questions", []):
                opts = ", ".join(q.get("suggested_options") or [])
                console.print(f"\n[bold]{q['question']}[/bold]")
                if opts:
                    console.print(f"[dim]Options: {opts} | Default if blank: {q.get('default_if_skipped')}[/dim]")
                ans = Prompt.ask("Your answer", default="")
                answers[q["id"]] = ans.strip()
            res = svc.resume_run(res["thread_id"], {"answers": answers})

        elif ptype == "plan_approval":
            plan = intr.get("search_plan") or {}
            console.print(
                Panel(
                    f"[bold yellow]HITL Pause #2 — Search Plan Review[/bold yellow]\n"
                    f"Canonical Title: [bold]{plan.get('canonical_title')}[/bold]\n"
                    f"Title Variants:  {', '.join(plan.get('title_variants') or [])}\n"
                    f"Location:        {plan.get('location')} ({plan.get('country_code')})\n"
                    f"Window / Target: {plan.get('date_range_days')} days / {plan.get('target_postings')} postings\n"
                    f"Currency/Period: {plan.get('target_currency')} ({plan.get('pay_period')})\n"
                    f"[dim]{plan.get('rationale', '')}[/dim]",
                    border_style="yellow",
                )
            )
            edit = Confirm.ask("Would you like to edit this search plan before fetching?", default=False)
            edited_plan: dict = {}
            if edit:
                new_variants = Prompt.ask(
                    "Title variants (comma-separated)",
                    default=", ".join(plan.get("title_variants") or []),
                )
                new_loc = Prompt.ask("Location", default=str(plan.get("location") or ""))
                new_cur = Prompt.ask("Currency", default=str(plan.get("target_currency") or "USD"))
                new_target = int(Prompt.ask("Target postings", default=str(plan.get("target_postings") or 100)))
                edited_plan = {
                    "title_variants": [s.strip() for s in new_variants.split(",") if s.strip()],
                    "location": new_loc.strip(),
                    "target_currency": new_cur.strip().upper(),
                    "target_postings": new_target,
                }
            res = svc.resume_run(res["thread_id"], {"approved": True, "edited_plan": edited_plan})
        else:
            break

    if res.get("brief_markdown"):
        console.print(Markdown(res["brief_markdown"]))

    if output_dir and res.get("market_brief"):
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "brief.json").write_text(res["brief_json"], encoding="utf-8")
        (output_dir / "brief.md").write_text(res["brief_markdown"], encoding="utf-8")
        meta = {
            "request": request,
            "user_id": user_id,
            "thread_id": res["thread_id"],
            "clarifying_questions": res["market_brief"]["run_notes"]["clarifying_questions"],
            "search_plan": res.get("search_plan"),
            "node_trace": res.get("node_trace"),
        }
        (output_dir / "run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        console.print(f"\n[bold green]Saved brief.json, brief.md, and run_metadata.json to {output_dir}[/bold green]")


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Host address to bind."),
    port: int = typer.Option(8000, help="Port to serve FastAPI + Web UI on."),
    reload: bool = typer.Option(False, help="Enable auto-reload for development."),
) -> None:
    """Launch the FastAPI + Minimal Web UI server."""
    uvicorn.run("scout.api.app:app", host=host, port=port, reload=reload)


@app.command()
def memory(
    user_id: str = typer.Option("default", "--user", "-u"),
    clear: bool = typer.Option(False, "--clear", help="Clear stored memory for this user."),
) -> None:
    """Inspect or reset the 3-tier LangGraph Store context memory for a user."""
    svc = ScoutService()
    if clear:
        svc.memory.clear_user_memory(user_id)
        console.print(f"[yellow]Cleared context memory for user '{user_id}'.[/yellow]")
        return
    snapshot = svc.memory.inspect_memory(user_id)
    console.print_json(json.dumps(snapshot, indent=2))


@app.command()
def mermaid() -> None:
    """Print the compiled LangGraph StateGraph Mermaid diagram."""
    svc = ScoutService(use_memory_backends=True)
    console.print(svc.get_mermaid_diagram())


if __name__ == "__main__":
    app()
