"""Pydantic schemas for pipeline stages and API request/response payloads."""

from typing import Literal
from pydantic import BaseModel, Field, field_validator


class Stage1CompanyInfo(BaseModel):
    """Output of Stage 1: resolving a LinkedIn job URL to a company and domain."""

    company_name: str | None = Field(
        default=None, description="Extracted hiring company name"
    )
    company_website: str | None = Field(
        default=None, description="Normalized company root website URL (https://...)"
    )
    job_title: str | None = Field(
        default=None, description="Job title if extracted from the listing"
    )
    source_used: str = Field(
        default="none",
        description="Method that resolved company info (e.g., direct_html, tavily_search, none)",
    )
    notes: str = Field(
        default="", description="Diagnostic details, fallbacks used, or failure reason"
    )

class RankedCareerCandidate(BaseModel):
    """Single candidate career or job-board URL scored during Stage 2."""

    url: str = Field(description="Absolute candidate career or job-listings URL")
    score: float = Field(
        ge=0.0,
        le=1.0,
        description="Relevance score (0.0 to 1.0) for leading to open job listings",
    )
    reason: str = Field(
        default="", description="Brief explanation for why this URL was ranked here"
    )

class CareerRankingResult(BaseModel):
    """Structured LLM response ranking candidate career/ATS URLs."""
    candidates: list[RankedCareerCandidate] = Field(default_factory=list)

class JobListingsVerification(BaseModel):
    """Output of Stage 3: verifying whether a URL is an active job listings page."""

    is_job_listings_page: bool = Field(
        description="True if the page lists open roles or is a company/ATS job board"
    )
    page_kind: Literal[
        "job_listings_or_ats",
        "general_careers_landing",
        "non_careers_page",
        "blocked_or_empty",
    ] = Field(
        default="blocked_or_empty",
        description="Classification of what the target page actually represents",
    )
    ats_provider: str | None = Field(
        default=None,
        description="Detected ATS platform (e.g., Ashby, Greenhouse, Lever, Workday, SmartRecruiters, Personio, Workable)",
    )
    confidence: float = Field(
        default=0.0, ge=0.0, le=1.0, description="Verification confidence (0.0 to 1.0)"
    )
    reason: str = Field(
        default="", description="Concise justification for the classification"
    )

class JobSourceResult(BaseModel):
    """Final per-URL result returned by the agent pipeline and API."""

    input_url: str = Field(description="Original LinkedIn job URL")
    normalized_linkedin_url: str = Field(
        description="Cleaned LinkedIn job URL"
    )
    job_id: str | None = Field(
        default=None, description="Numeric LinkedIn job ID if parsed from URL"
    )
    company_name: str | None = Field(
        default=None, description="Resolved hiring company name"
    )
    company_website: str | None = Field(
        default=None, description="Resolved official company website URL"
    )
    career_page_url: str | None = Field(
        default=None, description="Discovered career or ATS landing URL"
    )
    job_listings_url: str | None = Field(
        default=None, description="Verified job listings / open roles URL when found"
    )
    ats_provider: str | None = Field(
        default=None, description="Detected ATS platform name if applicable"
    )
    status: Literal["success", "partial", "failed"] = Field(
        default="failed",
        description="success = verified job listings/ATS URL; partial = company/career page only; failed = unresolved",
    )
    notes: str = Field(
        default="", description="Summary of resolution steps, fallbacks, or errors"
    )

class BatchResolveRequest(BaseModel):
    """Request body for batch URL resolution (supports 1-10 URLs)."""

    urls: list[str] = Field(
        ...,
        min_length=1,
        max_length=10,
        description="List of 1 to 10 LinkedIn job posting URLs",
    )

    @field_validator("urls")
    @classmethod
    def validate_non_empty_urls(cls, value: list[str]) -> list[str]:
        """Stripping whitespace and ensuring at least one non-empty URL is provided."""
        cleaned = [u.strip() for u in value if u and u.strip()]
        if not cleaned:
            raise ValueError("At least one non-empty LinkedIn URL is required.")
        return cleaned

class BatchResolveResponse(BaseModel):
    """Summary counts and detailed results for a batch resolution request."""

    total: int
    succeeded: int
    partial: int
    failed: int
    results: list[JobSourceResult]