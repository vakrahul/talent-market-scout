"""Deterministic aggregation engine: exact percentiles, recency, employers, skills & confidence."""

from __future__ import annotations

from collections import Counter
from typing import Any

from scout.analytics.salary import format_money, normalize_posting_salary
from scout.analytics.skills import canonicalize_and_count_skills
from scout.models.schemas import (
    CompensationStats,
    ComputedMarketMetrics,
    ConfidenceLevel,
    EmployerCount,
    PostingEvidence,
    RecencyBreakdown,
)


def exact_percentile(sorted_vals: list[float], q: float) -> float | None:
    """Linear-interpolated percentile (0.0 <= q <= 1.0) over exact sorted values."""
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 2)
    pos = (len(sorted_vals) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return round(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]), 2)


def _format_bucket_bound(val: float, currency: str, period: str) -> str:
    cur = (currency or "USD").upper()
    if period == "hourly":
        return f"{val:.0f}/h"
    if cur == "INR" and val >= 100_000:
        return f"{val / 100_000:.0f}L"
    if val >= 1000:
        return f"{val / 1000:.0f}k"
    return f"{val:.0f}"


def compute_salary_buckets(
    sorted_vals: list[float], currency: str, period: str, num_bins: int = 6
) -> list[dict[str, Any]]:
    """Build deterministic equal-width histogram buckets over employer-disclosed salaries."""
    if not sorted_vals:
        return []
    lo, hi = sorted_vals[0], sorted_vals[-1]
    if lo == hi or len(sorted_vals) == 1:
        label = _format_bucket_bound(lo, currency, period)
        return [{"label": label, "min": lo, "max": hi, "count": len(sorted_vals)}]

    bins = min(num_bins, max(3, len(set(sorted_vals))))
    step = (hi - lo) / bins
    buckets: list[dict[str, Any]] = []
    for i in range(bins):
        b_lo = lo + i * step
        b_hi = hi if i == bins - 1 else lo + (i + 1) * step
        cnt = sum(
            1
            for v in sorted_vals
            if (b_lo <= v <= b_hi if i == bins - 1 else b_lo <= v < b_hi)
        )
        label = f"{_format_bucket_bound(b_lo, currency, period)}–{_format_bucket_bound(b_hi, currency, period)}"
        buckets.append({"label": label, "min": round(b_lo, 2), "max": round(b_hi, 2), "count": cnt})
    return buckets


def _confidence_for_demand(relevant_count: int) -> tuple[ConfidenceLevel, str]:
    if relevant_count >= 30:
        return "High", f"{relevant_count} relevant active postings (>=30 threshold)."
    if relevant_count >= 10:
        return "Medium", f"{relevant_count} relevant postings (10–29 range; moderate sample)."
    return "Low", f"Only {relevant_count} relevant postings (<10 threshold; directional only)."


def _confidence_for_skills(relevant_count: int, top_skill_count: int) -> tuple[ConfidenceLevel, str]:
    if relevant_count >= 25 and top_skill_count >= 5:
        return (
            "High",
            f"Consistent skill patterns extracted across {relevant_count} relevant postings.",
        )
    if relevant_count >= 8 and top_skill_count >= 2:
        return (
            "Medium",
            f"Skill frequencies computed from {relevant_count} postings (moderate sample).",
        )
    return "Low", f"Thin posting sample ({relevant_count}); treat skill rankings as directional."


def _confidence_for_comp(
    disclosed_count: int, disclosed_share_pct: float
) -> tuple[ConfidenceLevel, str]:
    if disclosed_count >= 15 and disclosed_share_pct >= 20.0:
        return (
            "High",
            f"{disclosed_count} employer-disclosed salaries ({disclosed_share_pct:.1f}% disclosure; >=15 & >=20%).",
        )
    if disclosed_count >= 5:
        return (
            "Medium",
            f"{disclosed_count} employer-disclosed salaries ({disclosed_share_pct:.1f}% disclosure; share with caveat).",
        )
    return (
        "Low",
        f"Only {disclosed_count} employer-disclosed salaries (<5 threshold; insufficient for firm bands).",
    )


def compute_market_metrics(
    deduped_postings: list[dict[str, Any]],
    batch_results: list[dict[str, Any]],
    total_fetched: int,
    duplicates_removed: int,
    target_currency: str = "USD",
    target_period: str = "annual",
    learned_aliases: dict[str, str] | None = None,
    llm_aliases: dict[str, str] | None = None,
) -> ComputedMarketMetrics:
    """Deterministically reduce all parallel batch extractions into 100%-traceable metrics.

    Every single count, percentile, employer tally, and skill frequency traces directly to
    real `posting_id` records — avoiding the mathematical error of averaging batch medians.
    """
    extractions_by_id: dict[str, dict[str, Any]] = {}
    for batch in batch_results:
        for ext in batch.get("extractions") or []:
            pid = str(ext.get("posting_id") or "")
            if pid:
                extractions_by_id[pid] = ext

    relevant_postings: list[dict[str, Any]] = []
    irrelevant_filtered = 0

    for posting in deduped_postings:
        pid = posting.get("posting_id", "")
        ext = extractions_by_id.get(pid)
        # If a posting was not in extractions (e.g. partial batch fallback), keep it as relevant
        if ext is not None and ext.get("is_relevant") is False:
            irrelevant_filtered += 1
            continue
        relevant_postings.append(posting)

    relevant_count = len(relevant_postings)

    # --- 1. Recency, Employers, Work Mode, Seniority, Sources ---
    recency = RecencyBreakdown()
    employer_pids: dict[str, list[str]] = {}
    work_mode_counter: Counter[str] = Counter()
    seniority_counter: Counter[str] = Counter()
    source_counter: Counter[str] = Counter()
    raw_skills_by_pid: dict[str, list[str]] = {}

    disclosed_midpoints: list[float] = []
    disclosed_pids: list[str] = []
    predicted_midpoints: list[float] = []
    fx_converted_any = False
    period_converted_any = False
    salary_by_pid: dict[str, tuple[str | None, bool]] = {}

    for posting in relevant_postings:
        pid = posting["posting_id"]
        ext = extractions_by_id.get(pid) or {}

        # Recency
        age = posting.get("age_days")
        if age is None:
            recency.unknown_date += 1
        elif age <= 7:
            recency.last_7_days += 1
        elif age <= 14:
            recency.days_8_to_14 += 1
        elif age <= 30:
            recency.days_15_to_30 += 1
        else:
            recency.older_than_30_days += 1

        # Employer
        comp = (posting.get("company") or "Undisclosed Employer").strip()
        if comp.lower() not in ("", "unknown", "undisclosed", "undisclosed employer", "n/a"):
            employer_pids.setdefault(comp, []).append(pid)

        # Work mode & seniority
        wm = ext.get("work_mode") or posting.get("work_mode_hint") or "unspecified"
        if wm not in ("remote", "hybrid", "onsite", "unspecified"):
            wm = "unspecified"
        work_mode_counter[wm] += 1

        sen = ext.get("seniority") or "unspecified"
        if sen not in ("intern", "junior", "mid", "senior", "lead", "unspecified"):
            sen = "unspecified"
        seniority_counter[sen] += 1

        source_counter[str(posting.get("source") or "unknown")] += 1

        # Raw skills per posting
        raw_skills_by_pid[pid] = list(ext.get("skills") or [])

        # Compensation normalization
        norm_sal = normalize_posting_salary(
            posting,
            target_currency=target_currency,
            target_period=target_period,
            llm_extracted_salary_text=ext.get("extracted_salary_text"),
        )
        if norm_sal is not None:
            if norm_sal.fx_converted:
                fx_converted_any = True
            if norm_sal.period_converted:
                period_converted_any = True

            if norm_sal.min_val == norm_sal.max_val:
                disp = format_money(norm_sal.midpoint, target_currency, target_period)
            else:
                disp = (
                    f"{format_money(norm_sal.min_val, target_currency, target_period)} – "
                    f"{format_money(norm_sal.max_val, target_currency, target_period)}"
                )
            if not norm_sal.is_disclosed:
                disp = f"{disp} (API-predicted)"
            salary_by_pid[pid] = (disp, norm_sal.is_disclosed)

            if norm_sal.is_disclosed:
                disclosed_midpoints.append(norm_sal.midpoint)
                disclosed_pids.append(pid)
            else:
                predicted_midpoints.append(norm_sal.midpoint)
        else:
            salary_by_pid[pid] = (None, False)

    # --- 2. Top Employers ---
    denom = max(1, relevant_count)
    top_employers = [
        EmployerCount(
            company=company,
            count=len(pids),
            share_pct=round((len(pids) / denom) * 100.0, 1),
            sample_posting_ids=pids[:8],
        )
        for company, pids in sorted(
            employer_pids.items(), key=lambda kv: (-len(kv[1]), kv[0].lower())
        )[:10]
    ]

    # --- 3. Exact Compensation Statistics ---
    disclosed_midpoints.sort()
    predicted_midpoints.sort()
    disclosed_count = len(disclosed_midpoints)
    disclosed_share_pct = round((disclosed_count / denom) * 100.0, 1) if relevant_count > 0 else 0.0
    comp_conf, comp_conf_reason = _confidence_for_comp(disclosed_count, disclosed_share_pct)

    comp_notes: list[str] = []
    if fx_converted_any:
        comp_notes.append(
            f"Cross-currency salaries were converted to {target_currency} using static reference FX rates."
        )
    if period_converted_any:
        comp_notes.append(
            f"Hourly/monthly/daily figures were normalized to {target_period} (2,080 hrs/yr, 12 mos/yr)."
        )
    if predicted_midpoints:
        comp_notes.append(
            f"Excluded {len(predicted_midpoints)} API-predicted salary estimates (salary_is_predicted=1) from employer pay-disclosure metrics."
        )
    if disclosed_count == 0:
        comp_notes.append(
            "No employer-disclosed salaries were found in the analyzed postings; compensation bands are unavailable."
        )

    compensation = CompensationStats(
        currency=target_currency,
        period="hourly" if target_period == "hourly" else "annual",
        disclosed_count=disclosed_count,
        disclosed_share_pct=disclosed_share_pct,
        predicted_only_count=len(predicted_midpoints),
        min_val=round(disclosed_midpoints[0], 2) if disclosed_midpoints else None,
        p25=exact_percentile(disclosed_midpoints, 0.25),
        median=exact_percentile(disclosed_midpoints, 0.50),
        p75=exact_percentile(disclosed_midpoints, 0.75),
        max_val=round(disclosed_midpoints[-1], 2) if disclosed_midpoints else None,
        predicted_median=exact_percentile(predicted_midpoints, 0.50),
        salary_buckets=compute_salary_buckets(disclosed_midpoints, target_currency, target_period),
        sample_posting_ids=disclosed_pids[:12],
        notes=comp_notes,
        confidence_tag=comp_conf,
    )

    # --- 4. Canonical Once-Per-Posting Skills ---
    top_skills, per_posting_skills = canonicalize_and_count_skills(
        posting_skills=raw_skills_by_pid,
        total_relevant_postings=relevant_count,
        learned_aliases=learned_aliases,
        llm_aliases=llm_aliases,
        top_n=20,
    )

    # --- 5. Confidence Tags ---
    demand_conf, demand_reason = _confidence_for_demand(relevant_count)
    top_skill_cnt = top_skills[0].count if top_skills else 0
    skills_conf, skills_reason = _confidence_for_skills(relevant_count, top_skill_cnt)

    # --- 6. Traceable Evidence Index ---
    evidence_index: list[PostingEvidence] = []
    for posting in relevant_postings:
        pid = posting["posting_id"]
        ext = extractions_by_id.get(pid) or {}
        sal_disp, is_disc = salary_by_pid.get(pid, (None, False))
        evidence_index.append(
            PostingEvidence(
                posting_id=pid,
                title=posting.get("title") or "Untitled",
                company=posting.get("company") or "Undisclosed Employer",
                location=posting.get("location") or "Unspecified",
                url=posting.get("url") or "",
                source=posting.get("source") or "unknown",
                posted_at=posting.get("posted_at"),
                normalized_salary_display=sal_disp,
                is_disclosed_salary=is_disc,
                work_mode=str(ext.get("work_mode") or "unspecified"),
                skills=per_posting_skills.get(pid, [])[:10],
            )
        )

    return ComputedMarketMetrics(
        total_fetched=total_fetched,
        duplicates_removed=duplicates_removed,
        irrelevant_filtered=irrelevant_filtered,
        relevant_count=relevant_count,
        postings_with_skills=sum(1 for skills in per_posting_skills.values() if skills),
        batches_processed=len(batch_results),
        recency=recency,
        unique_employers_count=len(employer_pids),
        top_employers=top_employers,
        compensation=compensation,
        top_skills=top_skills,
        work_mode_breakdown=dict(work_mode_counter),
        seniority_breakdown=dict(seniority_counter),
        source_breakdown=dict(source_counter),
        demand_confidence=demand_conf,
        skills_confidence=skills_conf,
        compensation_confidence=comp_conf,
        confidence_justification={
            "Demand & Volume": demand_reason,
            "Compensation": comp_conf_reason,
            "Skills": skills_reason,
        },
        newly_learned_aliases=dict(llm_aliases or {}),
        evidence_index=evidence_index,
    )
