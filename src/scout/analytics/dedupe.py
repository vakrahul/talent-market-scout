"""Multi-stage deterministic deduplication with stable posting_id assignment."""

from __future__ import annotations

import difflib
import re
from typing import Any
from urllib.parse import urlparse

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_COMPANY_SUFFIX_RE = re.compile(
    r"\b(inc|llc|ltd|pvt|private|limited|corp|corporation|co|technologies|technology|solutions|services|group|llp|plc)\b",
    re.IGNORECASE,
)


def _norm_text(text: str | None) -> str:
    return _NON_ALNUM_RE.sub(" ", (text or "").lower()).strip()


def _norm_company(company: str | None) -> str:
    cleaned = _COMPANY_SUFFIX_RE.sub(" ", company or "")
    return _norm_text(cleaned)


def _norm_url(url: str | None) -> str:
    if not url:
        return ""
    try:
        parsed = urlparse(url.strip())
        # Keep scheme + host + path (drop tracking/pagination query parameters)
        return f"{parsed.netloc.lower()}{parsed.path.rstrip('/').lower()}"
    except Exception:
        return url.strip().lower()


def _richness_score(posting: dict[str, Any]) -> int:
    score = 0
    if (posting.get("salary_min") or posting.get("salary_max")) and not posting.get("salary_is_predicted"):
        score += 50
    elif posting.get("raw_salary_text"):
        score += 25
    elif posting.get("salary_min") or posting.get("salary_max"):
        score += 10
    score += min(30, len(posting.get("description") or "") // 50)
    if posting.get("posted_at"):
        score += 5
    if posting.get("url"):
        score += 5
    return score


_NUM_OR_LEVEL_RE = re.compile(r"\b(\d+|i|ii|iii|iv|v|sr|jr|lead|staff|principal)\b", re.IGNORECASE)


def _level_signature(title: str) -> tuple[str, ...]:
    return tuple(sorted(_NUM_OR_LEVEL_RE.findall(title.lower())))


def deduplicate_postings(
    raw_postings: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Remove exact, URL, fingerprint, and safe cross-source near-duplicate postings; assign P001..PNNN.

    Preserves distinct leveled openings at the same employer (e.g., "Software Engineer I" vs
    "Software Engineer II") while removing exact reposts and cross-board duplicates.
    When duplicates collide, retains the richer record (e.g., employer-disclosed pay or longer text).
    """
    if not raw_postings:
        return [], 0

    kept: list[dict[str, Any]] = []
    seen_source_ids: dict[tuple[str, str], int] = {}
    seen_urls: dict[str, int] = {}
    seen_fingerprints: dict[tuple[str, str, str], int] = {}
    by_company: dict[str, list[int]] = {}
    duplicates = 0

    for item in raw_postings:
        posting = dict(item)
        src = str(posting.get("source") or "").lower()
        src_id = str(posting.get("source_id") or "").strip()
        url_key = _norm_url(posting.get("url"))
        norm_title = _norm_text(posting.get("title"))
        norm_comp = _norm_company(posting.get("company"))
        norm_loc = _norm_text((posting.get("location") or "").split(",")[0])
        fp = (norm_title, norm_comp, norm_loc)
        lvl_sig = _level_signature(norm_title)

        match_idx: int | None = None
        if src and src_id and (src, src_id) in seen_source_ids:
            match_idx = seen_source_ids[(src, src_id)]
        elif url_key and url_key in seen_urls:
            match_idx = seen_urls[url_key]
        elif norm_title and norm_comp and fp in seen_fingerprints:
            match_idx = seen_fingerprints[fp]
        elif norm_title and norm_comp and norm_comp in by_company:
            for idx in by_company[norm_comp]:
                existing = kept[idx]
                # Only fuzzy-merge across different sources (or when level/number tokens match)
                ex_src = str(existing.get("source") or "").lower()
                ex_loc = _norm_text((existing.get("location") or "").split(",")[0])
                if ex_loc and norm_loc and ex_loc != norm_loc:
                    continue
                ex_title = _norm_text(existing.get("title"))
                if _level_signature(ex_title) != lvl_sig:
                    continue
                threshold = 0.90 if ex_src != src else 0.96
                if difflib.SequenceMatcher(None, norm_title, ex_title).ratio() >= threshold:
                    match_idx = idx
                    break

        if match_idx is not None:
            duplicates += 1
            if _richness_score(posting) > _richness_score(kept[match_idx]):
                kept[match_idx] = posting
            continue

        new_idx = len(kept)
        kept.append(posting)
        if src and src_id:
            seen_source_ids[(src, src_id)] = new_idx
        if url_key:
            seen_urls[url_key] = new_idx
        if norm_title and norm_comp:
            seen_fingerprints[fp] = new_idx
            by_company.setdefault(norm_comp, []).append(new_idx)

    # Assign deterministic, traceable posting IDs (P001, P002, ...)
    width = max(3, len(str(len(kept))))
    for i, posting in enumerate(kept, start=1):
        posting["posting_id"] = f"P{i:0{width}d}"

    return kept, duplicates
