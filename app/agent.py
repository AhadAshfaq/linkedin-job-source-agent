"""Orchestrates Stages 1–3 to resolve single or batched LinkedIn job URLs."""

from __future__ import annotations
import asyncio
import re
from typing import Iterable
from urllib.parse import urlparse
import httpx
from app.config import settings
from app.models import (
    BatchResolveResponse,
    JobSourceResult,
    Stage1CompanyInfo,
)
from app.stage1 import (
    normalize_company_website,
    parse_linkedin_job_url,
    resolve_company_from_linkedin_url,
)
from app.stage2 import _is_ats_domain, discover_career_candidates
from app.stage3 import verify_job_listings_candidates


def _infer_website_from_candidates(candidate_urls: list[str]) -> str | None:
    """Infer a company website from a non-ATS candidate URL if Stage 1 missed it."""
    for url in candidate_urls:
        if _is_ats_domain(url):
            continue
        parsed = urlparse(url)
        if parsed.netloc:
            normalized = normalize_company_website(f"https://{parsed.netloc}")
            if normalized:
                return normalized
    return None

def resolve_single_linkedin_url(
    raw_url: str, http_client: httpx.Client | None = None
) -> JobSourceResult:
    """Run Stages 1 -> 2 -> 3 for a single LinkedIn job posting URL."""
    cleaned_input = raw_url.strip()
    normalized_url, job_id = parse_linkedin_job_url(cleaned_input)
    notes_log: list[str] = []

    owns_client = http_client is None
    client = http_client or httpx.Client(timeout=settings.request_timeout)

    try:
        # Stage 1: Resolve company name and official website
        try:
            s1: Stage1CompanyInfo = resolve_company_from_linkedin_url(
                cleaned_input, http_client=client
            )
            if s1.notes:
                notes_log.append(f"stage1: {s1.notes}")
        except Exception as exc:
            return JobSourceResult(
                input_url=cleaned_input,
                normalized_linkedin_url=normalized_url,
                job_id=job_id,
                status="failed",
                notes=f"stage1_exception: {exc.__class__.__name__}: {exc}",
            )

        if not s1.company_name and not s1.company_website:
            return JobSourceResult(
                input_url=cleaned_input,
                normalized_linkedin_url=normalized_url,
                job_id=job_id,
                company_name=None,
                company_website=None,
                status="failed",
                notes="; ".join(notes_log) or "Could not resolve company name or website.",
            )

        # Stage 2: Discover and rank candidate career / ATS URLs
        try:
            candidates, s2_notes = discover_career_candidates(
                company_name=s1.company_name,
                company_website=s1.company_website,
                job_title=s1.job_title,
                http_client=client,
            )
            if s2_notes:
                notes_log.append(f"stage2: {s2_notes}")
        except Exception as exc:
            return JobSourceResult(
                input_url=cleaned_input,
                normalized_linkedin_url=normalized_url,
                job_id=job_id,
                company_name=s1.company_name,
                company_website=s1.company_website,
                status="partial" if s1.company_website else "failed",
                notes="; ".join(notes_log + [f"stage2_exception: {exc.__class__.__name__}"]),
            )

        resolved_website = s1.company_website or _infer_website_from_candidates(
            [c.url for c in candidates]
        )

        if not candidates:
            return JobSourceResult(
                input_url=cleaned_input,
                normalized_linkedin_url=normalized_url,
                job_id=job_id,
                company_name=s1.company_name,
                company_website=resolved_website,
                status="partial" if resolved_website else "failed",
                notes="; ".join(
                    notes_log + ["No career or ATS candidate URLs found in Stage 2."]
                ),
            )

        # Stage 3: Verify job listings / ATS board vs. general career page
        try:
            job_listings_url, career_page_url, ats_provider, s3_notes = (
                verify_job_listings_candidates(
                    candidates=candidates,
                    company_name=s1.company_name,
                    job_title=s1.job_title,
                    http_client=client,
                )
            )
            if s3_notes:
                notes_log.append(f"stage3: {s3_notes}")
        except Exception as exc:
            top_url = candidates[0].url
            return JobSourceResult(
                input_url=cleaned_input,
                normalized_linkedin_url=normalized_url,
                job_id=job_id,
                company_name=s1.company_name,
                company_website=resolved_website,
                career_page_url=top_url,
                status="partial",
                notes="; ".join(
                    notes_log
                    + [f"stage3_exception: {exc.__class__.__name__}; fallback_career={top_url}"]
                ),
            )

        if not job_listings_url:
            comp_tokens = [
                t.lower()
                for t in re.findall(r"[A-Za-z0-9]{3,}", s1.company_name or "")
                if t.lower() not in {"gmbh", "inc", "ltd", "corp", "group", "und", "and", "the", "ag", "se"}
            ]
            for c in candidates:
                if _is_ats_domain(c.url) and (
                    not comp_tokens or any(tok in c.url.lower() for tok in comp_tokens)
                ):
                    job_listings_url = c.url
                    if not career_page_url:
                        career_page_url = c.url
                    notes_log.append(f"promoted_ats_candidate={c.url}")
                    break

        if job_listings_url:
            status = "success"
        elif career_page_url or resolved_website:
            status = "partial"
        else:
            status = "failed"

        return JobSourceResult(
            input_url=cleaned_input,
            normalized_linkedin_url=normalized_url,
            job_id=job_id,
            company_name=s1.company_name,
            company_website=resolved_website,
            career_page_url=career_page_url,
            job_listings_url=job_listings_url,
            ats_provider=ats_provider,
            status=status,  # type: ignore[arg-type]
            notes=" | ".join(notes_log),
        )
    finally:
        if owns_client:
            client.close()

async def resolve_batch_async(urls: Iterable[str]) -> BatchResolveResponse:
    """Resolve up to a batch of LinkedIn URLs with bounded concurrency."""
    cleaned_urls = [u.strip() for u in urls if u and u.strip()]
    semaphore = asyncio.Semaphore(settings.max_concurrency)

    async def _run_one(url: str) -> JobSourceResult:
        async with semaphore:
            return await asyncio.to_thread(resolve_single_linkedin_url, url)

    results = await asyncio.gather(*(_run_one(u) for u in cleaned_urls))
    succeeded = sum(1 for r in results if r.status == "success")
    partial = sum(1 for r in results if r.status == "partial")
    failed = sum(1 for r in results if r.status == "failed")

    return BatchResolveResponse(
        total=len(results),
        succeeded=succeeded,
        partial=partial,
        failed=failed,
        results=list(results),
    )

def resolve_batch(urls: Iterable[str]) -> BatchResolveResponse:
    """Synchronous wrapper around `resolve_batch_async` for scripts/CLI."""
    return asyncio.run(resolve_batch_async(urls))