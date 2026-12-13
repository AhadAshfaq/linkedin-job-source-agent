"""Stage 3: Fetch top candidate URLs and verify whether they list active job openings."""

from __future__ import annotations
import json
import re
import sys
import time
from urllib.parse import urlparse
from bs4 import BeautifulSoup
from google import genai
from google.genai import types
import httpx
from app.config import settings
from app.models import JobListingsVerification, RankedCareerCandidate


_BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9,de;q=0.8",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

_ATS_SIGNATURES: list[tuple[str, tuple[str, ...]]] = [
    ("Ashby", ("ashbyhq.com", "jobs.ashbyhq.com")),
    ("Greenhouse", ("greenhouse.io", "boards.greenhouse.io", "job-boards.greenhouse.io")),
    ("Lever", ("lever.co", "jobs.lever.co")),
    ("Workday", ("myworkdayjobs.com", "wd3.myworkdayjobs.com", "wd5.myworkdayjobs.com")),
    ("SmartRecruiters", ("smartrecruiters.com", "jobs.smartrecruiters.com")),
    ("Workable", ("workable.com", "apply.workable.com")),
    ("BambooHR", ("bamboohr.com",)),
    ("Recruitee", ("recruitee.com",)),
    ("Personio", ("personio.de", "personio.com", "jobs.personio.de", "jobs.personio.com")),
    ("Teamtailor", ("teamtailor.com",)),
]

_BLOCKED_AGGREGATOR_HOSTS = (
    "haystackapp.io",
    "expado.app",
    "randstad.de",
    "kleinanzeigen.de",
    "jobstore.com",
    "indeed.com",
    "indeed.de",
    "glassdoor.com",
    "glassdoor.de",
    "stepstone.de",
    "linkedin.com",
    "roletrackr.com",
    "wellfound.com",
    "getclera.com",
    "welcometothejungle.com",
    "otta.com",
    "levels.fyi",
    "remjobs.works", 
    "usnews.com",
    "builtin.com",
    "kununu.com",
)

_JOB_SIGNAL_WORDS = (
    "apply",
    "open positions",
    "open roles",
    "job openings",
    "vacancies",
    "positions",
    "engineer",
    "analyst",
    "manager",
    "developer",
    "scientist",
    "intern",
    "stellenangebote",
    "offene stellen",
    "bewerben",
)


def _is_error_or_aggregator_url(url: str) -> bool:
    """Return True if URL is an error page, documentation page, or third-party job aggregator."""
    parsed = urlparse(url)
    host = parsed.netloc.lower()
    path_lower = parsed.path.lower()
    query_lower = parsed.query.lower()

    if host.startswith(("docs.", "help.", "support.", "status.", "blog.")):
        return True
    if any(
        seg in path_lower
        for seg in ("/docs/", "/docs", "/help/", "/api/", "/blog/", "/privacy", "/terms", "/legal")
    ):
        return True
    if "error=true" in query_lower or re.search(
        r"(?:^|&)error=(?:1|true|yes)(?:&|$)", query_lower
    ):
        return True
    if any(host == dom or host.endswith(f".{dom}") for dom in _BLOCKED_AGGREGATOR_HOSTS):
        return True
    return False

def detect_ats_provider(url: str, html_snippet: str = "") -> str | None:
    """Detect known ATS provider from URL host or page/embed clues."""
    host = urlparse(url).netloc.lower()
    for name, domains in _ATS_SIGNATURES:
        if any(d in host for d in domains):
            return name

    lowered = f"{url} {html_snippet}".lower()
    for name, domains in _ATS_SIGNATURES:
        if any(d in lowered for d in domains):
            return name
    return None

def _build_compact_page_summary(url: str, html: str) -> dict:
    """Extract compact page signals (title, headings, job-like links, text excerpt)."""
    soup = BeautifulSoup(html, "lxml")

    title = soup.title.get_text(" ", strip=True)[:140] if soup.title else ""
    meta_desc_tag = soup.find("meta", attrs={"name": re.compile("^description$", re.I)})
    meta_desc = (
        (meta_desc_tag.get("content") or "").strip()[:220]
        if meta_desc_tag
        else ""
    )
    headings: list[str] = []
    for tag in soup.find_all(["h1", "h2", "h3"]):
        txt = " ".join(tag.get_text(" ", strip=True).split())
        if txt and len(txt) > 2:
            headings.append(txt[:100])
        if len(headings) >= 12:
            break

    job_like_links: list[str] = []
    seen_labels: set[str] = set()
    for anchor in soup.find_all("a", href=True):
        href = (anchor.get("href") or "").strip()
        txt = " ".join(anchor.get_text(" ", strip=True).split())
        combined = f"{txt} {href}".lower()
        if any(
            w in combined
            for w in ("/jobs/", "/job/", "/careers/", "apply", "position", "role", "vacancy", "stelle")
        ):
            label = f"{txt[:70]} -> {href[:100]}".strip(" ->")
            if label and label not in seen_labels:
                seen_labels.add(label)
                job_like_links.append(label)
        if len(job_like_links) >= 15:
            break

    body_text = " ".join(soup.get_text(" ", strip=True).split())
    excerpt = body_text[:700]
    ats_hint = detect_ats_provider(url, html[:2000])

    path_and_query = url.lower()
    has_job_search_ui = any(
        token in path_and_query
        for token in (
            "/search-jobs",
            "/jobs/search",
            "/job-search",
            "/stellenmarkt",
            "/stellenangebote",
            "/open-positions",
            "/vacancies",
            "search=",
        )
    ) or any(
        any(k in item.lower() for k in ("search", "filter", "all jobs", "alle stellen", "open roles"))
        for item in job_like_links
    )

    return {
        "final_url": url,
        "title": title,
        "meta_description": meta_desc,
        "ats_hint": ats_hint,
        "has_job_search_ui": has_job_search_ui,
        "headings": headings,
        "job_like_links_count": len(job_like_links),
        "sample_job_links": job_like_links[:8],
        "text_excerpt": excerpt,
    }

def _heuristic_verify(url: str, summary: dict) -> JobListingsVerification:
    """Fallback verifier when Gemini is unavailable or fails."""
    ats = summary.get("ats_hint") or detect_ats_provider(url)
    path = urlparse(url).path.lower()
    excerpt_lower = (summary.get("text_excerpt") or "").lower()
    links_count = summary.get("job_like_links_count") or 0

    if not excerpt_lower and not ats:
        return JobListingsVerification(
            is_job_listings_page=False,
            page_kind="blocked_or_empty",
            ats_provider=None,
            confidence=0.6,
            reason="Empty or non-text page content.",
        )

    has_job_board_pattern = bool(ats) or links_count >= 3 or any(
        k in path for k in ("/jobs", "/openings", "/positions", "/vacancies", "/stellenangebote")
    )
    has_job_words = sum(1 for w in _JOB_SIGNAL_WORDS if w in excerpt_lower) >= 2

    if has_job_board_pattern and has_job_words:
        return JobListingsVerification(
            is_job_listings_page=True,
            page_kind="job_listings_or_ats",
            ats_provider=ats,
            confidence=0.72,
            reason=f"Detected job/ATS signals (ats={ats}, job_links={links_count}).",
        )

    if any(k in f"{path} {excerpt_lower}" for k in ("career", "careers", "karriere", "jobs")):
        return JobListingsVerification(
            is_job_listings_page=False,
            page_kind="general_careers_landing",
            ats_provider=ats,
            confidence=0.65,
            reason="Appears to be a general career/overview page rather than a direct job listings board.",
        )

    return JobListingsVerification(
        is_job_listings_page=False,
        page_kind="non_careers_page",
        ats_provider=ats,
        confidence=0.6,
        reason="No clear job listings or career signals found.",
    )

_last_gemini_call_ts: float = 0.0

def _generate_with_quota_retry(
    client: genai.Client,
    model: str,
    prompt: str,
    schema: type,
):
    """Call Gemini with pacing and progressive backoff retries on 429 / RESOURCE_EXHAUSTED."""
    global _last_gemini_call_ts
    backoffs = (3.0, 8.0)
    last_exc: Exception | None = None

    for attempt in range(len(backoffs) + 1):
        elapsed = time.monotonic() - _last_gemini_call_ts
        wait_for = settings.gemini_min_interval - elapsed
        if wait_for > 0:
            time.sleep(wait_for)

        try:
            _last_gemini_call_ts = time.monotonic()
            return client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=schema,
                    temperature=0.0,
                ),
            )
        except Exception as exc:
            last_exc = exc
            msg = str(exc)
            is_transient = any(
                code in msg for code in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE"))
            if attempt < len(backoffs) and is_transient:
                time.sleep(backoffs[attempt])
                continue
            raise

    if last_exc:
        raise last_exc

def _verify_with_gemini(
    company_name: str | None,
    job_title: str | None,
    summary: dict,
) -> tuple[JobListingsVerification | None, str | None]:
    """Classify page type and verify job listings using Gemini structured output."""
    if not settings.gemini_api_key:
        return None, None

    client = genai.Client(api_key=settings.gemini_api_key)
    prompt = (
        "Classify whether this page is an active job listings page or ATS board "
        "where candidates can browse or apply to open roles (is_job_listings_page=true), "
        "a general careers overview page (general_careers_landing), a non-careers page, "
        "or blocked/empty.\n\n"
        f"Company Name: {company_name or 'unknown'}\n"
        f"Reference Job Title: {job_title or 'unknown'}\n"
        f"Page Summary JSON: {json.dumps(summary, ensure_ascii=False)}"
    )

    try:
        response = _generate_with_quota_retry(
            client=client,
            model=settings.gemini_model,
            prompt=prompt,
            schema=JobListingsVerification,
        )

        if response.text:
            parsed = JobListingsVerification.model_validate_json(response.text)
            if not parsed.ats_provider and summary.get("ats_hint"):
                parsed.ats_provider = summary["ats_hint"]
            return parsed, None
    except Exception as exc:
        err_detail = f"{exc.__class__.__name__}: {str(exc)[:220]}"
        print(
            f"[Stage3 Gemini Error] model={settings.gemini_model} -> {err_detail}",
            file=sys.stderr,
        )
        return None, err_detail

    return None, None

def verify_job_listings_candidates(
    candidates: list[RankedCareerCandidate],
    company_name: str | None = None,
    job_title: str | None = None,
    http_client: httpx.Client | None = None,
    max_to_check: int = 6,
) -> tuple[str | None, str | None, str | None, str]:
    """Inspect top candidate URLs and return:
    (job_listings_url, career_page_url, ats_provider, verification_notes)
    """
    valid_candidates = [
        c for c in candidates if not _is_error_or_aggregator_url(c.url)
    ]
    if not valid_candidates:
        return None, None, None, "no_valid_candidates_after_filtering"

    job_listings_url: str | None = None
    career_page_url: str | None = None
    ats_provider: str | None = None
    notes: list[str] = []

    owns_client = http_client is None
    client = http_client or httpx.Client(timeout=settings.request_timeout)

    try:
        for cand in valid_candidates[:max_to_check]:
            url = cand.url
            ats_from_url = detect_ats_provider(url)
            if ats_from_url and not ats_provider:
                ats_provider = ats_from_url

            try:
                resp = client.get(url, headers=_BROWSER_HEADERS, follow_redirects=True)
            except httpx.HTTPError as exc:
                notes.append(f"{url}:error={exc.__class__.__name__}")
                continue

            final_url = str(resp.url)
            if _is_error_or_aggregator_url(final_url):
                notes.append(f"{final_url}:skipped_error_or_aggregator")
                continue
            if resp.status_code != 200 or not resp.text:
                notes.append(f"{url}:http_{resp.status_code}")
                continue

            summary = _build_compact_page_summary(final_url, resp.text)
            company_tokens = [
                t.lower()
                for t in re.findall(r"[A-Za-z0-9]{3,}", company_name or "")
                if t.lower()
                not in {"gmbh", "inc", "ltd", "corp", "group", "und", "and", "the", "ag", "se"}
            ]
            ats_owner_ok = (
                not company_tokens
                or any(
                    tok in f"{final_url} {summary.get('title', '')}".lower()
                    for tok in company_tokens
                )
            )
            if (
                ats_from_url
                and ats_owner_ok
                and len((summary.get("text_excerpt") or "").strip()) >= 40
            ):
                job_listings_url = final_url
                if not career_page_url:
                    career_page_url = final_url
                notes.append(
                    f"{final_url}:kind=job_listings_or_ats,listings=True,fast_path_ats={ats_from_url}"
                )
                break
            if ats_from_url and len((summary.get("text_excerpt") or "").strip()) >= 40:
                job_listings_url = final_url
                if not career_page_url:
                    career_page_url = final_url
                notes.append(
                    f"{final_url}:kind=job_listings_or_ats,listings=True,fast_path_ats={ats_from_url}"
                )
                break

            excerpt_lower = (summary.get("text_excerpt") or "").lower()
            job_word_hits = sum(1 for w in _JOB_SIGNAL_WORDS if w in excerpt_lower)
            if summary.get("job_like_links_count", 0) >= 5 and job_word_hits >= 2:
                job_listings_url = final_url
                if not career_page_url:
                    career_page_url = final_url
                notes.append(
                    f"{final_url}:kind=job_listings_or_ats,listings=True,fast_path_structural=True"
                )
                break

            verdict, llm_err = _verify_with_gemini(company_name, job_title, summary)
            if llm_err:
                notes.append(f"gemini_err={llm_err}")
            if verdict is None:
                verdict = _heuristic_verify(final_url, summary)

            if verdict.ats_provider and not ats_provider:
                ats_provider = verdict.ats_provider

            notes.append(
                f"{final_url}:kind={verdict.page_kind},listings={verdict.is_job_listings_page}"
            )

            if verdict.is_job_listings_page or verdict.page_kind == "job_listings_or_ats":
                job_listings_url = final_url
                if not career_page_url:
                    career_page_url = final_url
                break

            if verdict.page_kind == "general_careers_landing" and not career_page_url:
                career_page_url = final_url
    finally:
        if owns_client:
            client.close()

    if not career_page_url and valid_candidates:
        career_page_url = valid_candidates[0].url

    return job_listings_url, career_page_url, ats_provider, "; ".join(notes)