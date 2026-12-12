"""Client-ready Markdown renderer for Joveo Talent Market Briefs."""

from __future__ import annotations

from scout.analytics.salary import format_money
from scout.models.schemas import MarketBrief

_CONF_BADGE = {
    "High": "**[High Confidence]**",
    "Medium": "**[Medium Confidence]**",
    "Low": "**[Low Confidence]**",
}

_OUTLOOK_BADGE = {
    "Favourable": "Favourable",
    "Competitive": "Competitive",
    "Hard to fill": "Hard to fill",
}


def render_market_brief_markdown(brief: MarketBrief) -> str:
    """Render a validated MarketBrief into a polished, traceable CSM Markdown document."""
    m = brief.metrics
    comp = m.compensation
    rec = m.recency
    rn = brief.run_notes
    cur = brief.target_currency
    per = brief.pay_period

    lines: list[str] = [
        f"# Talent Market Brief: {brief.role} — {brief.location}",
        "",
        f"> **Generated:** {brief.generated_at[:19].replace('T', ' ')} UTC | "
        f"**Relevant Postings Analysed:** {m.relevant_count} | "
        f"**Currency & Period:** {cur} ({per})",
        "",
        "## Executive Summary",
        brief.summary,
        "",
        "## Hiring Outlook",
        f"**{_OUTLOOK_BADGE.get(brief.hiring_outlook.rating, brief.hiring_outlook.rating)}** — {brief.hiring_outlook.reason}",
        "",
    ]

    if brief.hiring_outlook.signals:
        for sig in brief.hiring_outlook.signals:
            lines.append(f"- {sig}")
        lines.append("")

    # --- Key Insights ---
    lines.extend(["## Evidence-Backed Insights", ""])
    for ins in brief.insights:
        badge = _CONF_BADGE.get(ins.confidence, f"**[{ins.confidence}]**")
        ids_note = (
            f" · Evidence IDs: `{', '.join(ins.sample_posting_ids[:6])}`"
            if ins.sample_posting_ids
            else ""
        )
        lines.append(
            f"- **{ins.dimension}** {badge} *(based on {ins.postings_count} postings{ids_note})*: "
            f"{ins.finding}"
        )
        if ins.confidence_reason:
            lines.append(f"  - *Confidence basis:* {ins.confidence_reason}")
    lines.append("")

    # --- Recommendations ---
    recs = brief.recommendations
    lines.extend(
        [
            "## Recommendations for Job Campaign",
            f"- **Suggested Job Title:** {recs.suggested_job_title}",
            f"- **Recommended Salary Band:** {recs.salary_band}",
            f"- **Top Skills to Lead the JD With:** {', '.join(recs.top_skills_to_lead_with)}",
        ]
    )
    if recs.ad_positioning_tips:
        lines.append("- **Campaign & Ad Positioning Notes:**")
        for tip in recs.ad_positioning_tips:
            lines.append(f"  - {tip}")
    lines.append("")

    # --- Quantitative Market Snapshot (100% Deterministic) ---
    lines.extend(
        [
            "## Quantitative Market Snapshot",
            "",
            "### 1. Demand & Volume",
            f"- **Relevant Active Postings:** {m.relevant_count} "
            f"(from {m.total_fetched} fetched, {m.duplicates_removed} duplicates removed, "
            f"{m.irrelevant_filtered} off-target filtered) — {_CONF_BADGE[m.demand_confidence]}",
            f"- **Posting Freshness:** <=7 days: **{rec.last_7_days}** | "
            f"8–14 days: **{rec.days_8_to_14}** | 15–30 days: **{rec.days_15_to_30}** | "
            f">30 days: **{rec.older_than_30_days}** | Unknown date: **{rec.unknown_date}**",
        ]
    )
    if m.top_employers:
        lines.extend(["", "| Top Hiring Employer | Open Postings | Share | Sample IDs |", "|---|---:|---:|---|"])
        for emp in m.top_employers[:8]:
            ids = ", ".join(emp.sample_posting_ids[:4])
            lines.append(f"| {emp.company} | {emp.count} | {emp.share_pct:.1f}% | `{ids}` |")
    lines.append("")

    # --- Compensation ---
    lines.extend(
        [
            f"### 2. Compensation ({cur}, {per})",
            f"- **Pay Disclosure Rate:** {comp.disclosed_count}/{m.relevant_count} postings "
            f"(**{comp.disclosed_share_pct:.1f}%**) — {_CONF_BADGE[m.compensation_confidence]}",
        ]
    )
    if comp.median is not None:
        lines.extend(
            [
                f"- **Median (P50):** **{format_money(comp.median, cur, per)}**",
                f"- **Middle 50% (P25 – P75):** {format_money(comp.p25, cur, per)} – {format_money(comp.p75, cur, per)}",
                f"- **Observed Range (Min – Max):** {format_money(comp.min_val, cur, per)} – {format_money(comp.max_val, cur, per)}",
            ]
        )
    else:
        lines.append("- **Employer-Disclosed Pay Range:** Insufficient employer-disclosed pay data.")
        if comp.predicted_median is not None:
            lines.append(
                f"- **Directional API-Predicted Median *(not employer-disclosed)*:** "
                f"{format_money(comp.predicted_median, cur, per)} (from {comp.predicted_only_count} estimates)"
            )
    for note in comp.notes:
        lines.append(f"- *Note:* {note}")
    lines.append("")

    # --- Skills ---
    lines.extend(
        [
            f"### 3. Top Requested Skills (Counted Once Per Posting) — {_CONF_BADGE[m.skills_confidence]}",
            "",
        ]
    )
    if m.top_skills:
        lines.extend(["| Skill (Canonical) | Postings | Share | Merged Variants |", "|---|---:|---:|---|"])
        for sk in m.top_skills[:12]:
            variants = ", ".join(sk.merged_variants[:4]) if len(sk.merged_variants) > 1 else "—"
            lines.append(
                f"| {sk.canonical_skill} | {sk.count} | {sk.share_pct:.1f}% | {variants} |"
            )
    else:
        lines.append("_No recurring skills extracted from the available postings._")
    lines.append("")

    # --- Run Notes & Audit Trail ---
    lines.extend(
        [
            "## Run Notes & Methodology",
            f"- **Pipeline Funnel:** {rn.postings_fetched} fetched -> {rn.duplicates_removed} deduped -> "
            f"{rn.irrelevant_filtered} filtered -> **{rn.postings_analyzed} analysed** across **{rn.batches_processed}** parallel batch(es).",
            f"- **Sources Used:** {', '.join(rn.sources_used) if rn.sources_used else 'None'}",
            f"- **Search Broadening Retries:** {rn.search_retries}/2",
        ]
    )
    if rn.broadening_steps:
        lines.append("- **Broadening Steps Taken:**")
        for step in rn.broadening_steps:
            lines.append(f"  - {step}")
    if rn.clarifying_questions:
        lines.append("- **Clarifying Questions & User Answers:**")
        for qa in rn.clarifying_questions:
            lines.append(f"  - **Q:** {qa.get('question', '')} -> **A:** {qa.get('answer', '(skipped)')}")
    else:
        lines.append("- **Clarifying Questions:** None (request was clear; skipped Step 2 pause).")
    if rn.memory_applied:
        lines.append("- **Context Memory Applied (`LangGraph Store`):**")
        for mem in rn.memory_applied:
            lines.append(f"  - {mem}")
    if rn.assumptions:
        lines.append("- **Assumptions Made:**")
        for a in rn.assumptions:
            lines.append(f"  - {a}")
    if rn.api_warnings:
        lines.append("- **API Warnings / Partial Failures:**")
        for w in rn.api_warnings:
            lines.append(f"  - {w}")
    if rn.llm_fallbacks:
        lines.append("- **LLM Fallback Events:**")
        for fb in rn.llm_fallbacks:
            lines.append(f"  - {fb}")

    # --- Sample Traceable Postings ---
    if m.evidence_index:
        lines.extend(
            [
                "",
                "## Sample Source Postings (Traceability Appendix)",
                "",
                "| ID | Role Title | Employer | Location | Salary | Source |",
                "|---|---|---|---|---|---|",
            ]
        )
        for ev in m.evidence_index[:15]:
            title_cell = f"[{ev.title}]({ev.url})" if ev.url else ev.title
            sal_cell = ev.normalized_salary_display or "Undisclosed"
            lines.append(
                f"| `{ev.posting_id}` | {title_cell} | {ev.company} | {ev.location} | {sal_cell} | {ev.source} |"
            )

    return "\n".join(lines).strip() + "\n"
