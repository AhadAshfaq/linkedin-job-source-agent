"""Stage 1: Extract the hiring company name and official website from a LinkedIn job URL."""

from __future__ import annotations
import json
import re
import sys
import time
from urllib.parse import urljoin, urlparse, urlunparse
from bs4 import BeautifulSoup
from google import genai
from google.genai import types
import httpx
from tavily import TavilyClient
from app.config import settings
from app.models import Stage1CompanyInfo

_BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

_EXCLUDED_DOMAINS = {
    "linkedin.com",
    "www.linkedin.com",
    "lnkd.in",
    "getclera.com",
    "remjobs.works",
    "usnews.com",
    "glassdoor.com",
    "glassdoor.de",
    "indeed.com",
    "indeed.de",
    "ziprecruiter.com",
    "monster.com",
    "stepstone.de",
    "roletrackr.com",
    "wellfound.com",
    "haystackapp.io",
    "expado.app",
    "jobstore.com",
    "adzuna.com",
    "adzuna.de",
    "jooble.org",
    "talent.com",
    "facebook.com",
    "instagram.com",
    "twitter.com",
    "x.com",
    "youtube.com",
    "levels.fyi",
    "builtin.com",
    "otta.com",
    "welcometothejungle.com",
    "kununu.com",
    "wikipedia.org",
}

_LOCATION_ONLY_PATTERN = re.compile(
    r"^[A-Za-zÀ-ÖØ-öø-ÿ\s\-\.]+,\s*[A-Za-zÀ-ÖØ-öø-ÿ\s\-\.]+(?:,\s*[A-Za-zÀ-ÖØ-öø-ÿ\s\-\.]+)?$"
)

_LAST_GEMINI_CALL_TS: float = 0.0

def _looks_like_location_only(name: str | None) -> bool:
    """Detect strings that look purely like 'City, State/Region' or 'City, Region, Country'."""
    if not name:
        return False
    cleaned = " ".join(name.strip().split())
    if len(cleaned) > 80:
        return False
    # Avoid misclassifying corporate suffixes like "Acme, Inc."
    if re.search(r"\b(inc|llc|ltd|gmbh|ag|corp|co|plc|s\.a\.|s\.r\.l\.)\.?$", cleaned, re.I):
        return False
    return bool(_LOCATION_ONLY_PATTERN.match(cleaned))

def parse_linkedin_job_url(raw_url: str) -> tuple[str, str | None]:
    """Normalize a LinkedIn job URL and extract its numeric job ID if present."""
    cleaned = raw_url.strip()
    if not cleaned.startswith(("http://", "https://")):
        cleaned = f"https://{cleaned}"

    parsed = urlparse(cleaned)
    host = parsed.netloc.lower()
    if host.startswith("www."):
        host = host[4:]

    job_id: str | None = None
    view_match = re.search(r"/jobs/view/(?:[^/]+-)?(\d+)", parsed.path)
    if view_match:
        job_id = view_match.group(1)
    else:
        query_match = re.search(r"(?:^|[?&])currentJobId=(\d+)", parsed.query)
        if query_match:
            job_id = query_match.group(1)

    if job_id and "linkedin.com" in host:
        normalized = f"https://www.linkedin.com/jobs/view/{job_id}/"
    else:
        normalized = urlunparse(
            (parsed.scheme or "https", parsed.netloc, parsed.path, "", "", "")
        )

    return normalized, job_id

def normalize_company_website(raw_url: str | None) -> str | None:
    """Normalize a company URL to a clean https root/base URL, excluding job/social boards."""
    if not raw_url:
        return None

    candidate = raw_url.strip()
    if not candidate.startswith(("http://", "https://")):
        candidate = f"https://{candidate}"

    parsed = urlparse(candidate)
    host = parsed.netloc.lower()
    host_no_www = host[4:] if host.startswith("www.") else host

    if not host_no_www or "." not in host_no_www:
        return None
    if any(
        host_no_www == excl or host_no_www.endswith(f".{excl}")
        for excl in _EXCLUDED_DOMAINS
    ):
        return None

    return f"https://{parsed.netloc}"

def _score_website_for_company(url: str | None, company_name: str | None) -> int:
    """Heuristic score for how likely `url` is the hiring company's own domain."""
    if not url:
        return -100
    host = urlparse(url).netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    sld = host.split(".")[0] if host else ""
    score = 0
    if company_name:
        stop = {"gmbh", "inc", "ltd", "corp", "group", "und", "and", "the", "ag", "se", "llc"}
        tokens = [
            t.lower()
            for t in re.findall(r"[A-Za-z0-9]{3,}", company_name)
            if t.lower() not in stop
        ]
        if any(tok in sld for tok in tokens):
            score += 50
    if len(host.split(".")) == 2:
        score += 10
    return score

def _extract_from_public_html(
    client: httpx.Client, url: str
) -> tuple[str | None, str | None, str | None, str]:
    """Try lightweight public HTML parsing (JSON-LD JobPosting & meta/title tags)."""
    time.sleep(0.8)
    try:
        resp = client.get(url, headers=_BROWSER_HEADERS, follow_redirects=True)
    except httpx.HTTPError as exc:
        return None, None, None, f"direct_http_error:{exc.__class__.__name__}"

    if resp.status_code != 200 or not resp.text:
        return None, None, None, f"direct_http_{resp.status_code}"

    soup = BeautifulSoup(resp.text, "lxml")
    company_name: str | None = None
    company_website: str | None = None
    job_title: str | None = None

    for script in soup.find_all("script", type="application/ld+json"):
        raw_json = script.string or script.get_text()
        if not raw_json:
            continue
        try:
            data = json.loads(raw_json)
        except json.JSONDecodeError:
            continue

        items = data if isinstance(data, list) else [data]
        for item in items:
            if not isinstance(item, dict):
                continue
            if item.get("@type") == "JobPosting":
                if not job_title and isinstance(item.get("title"), str):
                    job_title = item["title"].strip()
                org = item.get("hiringOrganization")
                if isinstance(org, dict):
                    if not company_name and isinstance(org.get("name"), str):
                        candidate_org = org["name"].strip()
                        if not _looks_like_location_only(candidate_org):
                            company_name = candidate_org
                    same_as = org.get("sameAs") or org.get("url")
                    if isinstance(same_as, str):
                        company_website = normalize_company_website(same_as)

    og_title = soup.find("meta", property="og:title")
    title_text = (
        og_title.get("content", "").strip()
        if og_title and og_title.get("content")
        else (soup.title.get_text(strip=True) if soup.title else "")
    )
    if title_text and not company_name:
        cleaned_title = re.sub(r"\s*\|\s*LinkedIn.*$", "", title_text, flags=re.I)
        parts = re.split(r"\s+[-–—]\s+", cleaned_title)
        if len(parts) >= 2:
            if not job_title:
                job_title = parts[0].strip()
            candidate_company = parts[1].strip()
            if (
                candidate_company
                and candidate_company.lower() not in {"linkedin", "sign up", "log in"}
                and not _looks_like_location_only(candidate_company)
            ):
                company_name = candidate_company

    if not company_website:
        for anchor in soup.find_all("a", href=True):
            abs_url = urljoin(str(resp.url), anchor["href"])
            normalized = normalize_company_website(abs_url)
            if normalized:
                company_website = normalized
                break

    if company_name or company_website:
        return company_name, company_website, job_title, "direct_html_ok"

    return None, None, job_title, "direct_html_no_company"

def _extract_company_from_snippets(snippets: list[dict]) -> tuple[str | None, str | None]:
    """Deterministically extract (company_name, job_title) from LinkedIn search titles."""
    for item in snippets:
        title = re.sub(r"\s*\|\s*LinkedIn.*$", "", (item.get("title") or "").strip(), flags=re.I)
        if not title:
            continue
        m_hiring = re.match(r"^(.+?)\s+hiring\s+(.+?)(?:\s+in\s+.+)?$", title, flags=re.I)
        if m_hiring:
            comp = m_hiring.group(1).strip(" -–—|")
            role = m_hiring.group(2).strip(" -–—|")
            if comp and comp.lower() != "linkedin" and not _looks_like_location_only(comp):
                return comp, role or None

        m_at = re.search(r"^(.+?)\s+at\s+([^|–—-]+)$", title, flags=re.I)
        if m_at:
            role = m_at.group(1).strip()
            comp = m_at.group(2).strip()
            if comp and comp.lower() != "linkedin" and not _looks_like_location_only(comp):
                return comp, role or None
    return None, None

def _tavily_search_snippets(
    job_id: str | None,
    normalized_url: str,
    company_hint: str | None,
    title_hint: str | None = None,
) -> list[dict]:
    """Run Tavily search queries to gather LinkedIn job context and company domain clues."""
    if not settings.tavily_api_key:
        return []

    tavily = TavilyClient(api_key=settings.tavily_api_key)
    queries: list[str] = []
    if job_id:
        queries.append(f'site:linkedin.com/jobs/view/{job_id}')
        queries.append(f'"{job_id}" "linkedin.com/jobs"')
        queries.append(f'"{job_id}" linkedin hiring OR jobs')
    else:
        queries.append(normalized_url)
    if company_hint:
        queries.append(f"{company_hint} official website")
    elif title_hint:
        queries.append(f'"{title_hint}" site:linkedin.com/jobs')

    results: list[dict] = []
    seen_urls: set[str] = set()
    for q in queries[:3]:
        try:
            resp = tavily.search(query=q, max_results=5, search_depth="basic")
            for item in resp.get("results", []):
                item_url = item.get("url", "")
                if item_url and item_url not in seen_urls:
                    seen_urls.add(item_url)
                    results.append(
                        {
                            "title": item.get("title", ""),
                            "url": item_url,
                            "content": (item.get("content") or "")[:400],
                        }
                    )
        except Exception:
            continue

    return results

def _generate_with_quota_retry(
    client: genai.Client,
    model: str,
    prompt: str,
    schema: type,
):
    """Call Gemini with pacing and progressive backoff retries on 429 / 503 transient errors."""
    global _LAST_GEMINI_CALL_TS
    backoffs = (3.0, 8.0)
    last_exc: Exception | None = None
    for attempt in range(len(backoffs) + 1):
        elapsed = time.monotonic() - _LAST_GEMINI_CALL_TS
        wait_sec = max(0.0, settings.gemini_min_interval - elapsed)
        if wait_sec > 0:
            time.sleep(wait_sec)
        _LAST_GEMINI_CALL_TS = time.monotonic()
        try:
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
                code in msg for code in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE")
            )
            if attempt < len(backoffs) and is_transient:
                time.sleep(backoffs[attempt])
                continue
            raise
    if last_exc:
        raise last_exc

def _disambiguate_with_gemini(
    normalized_url: str,
    job_id: str | None,
    partial_company: str | None,
    partial_website: str | None,
    partial_title: str | None,
    search_snippets: list[dict],
) -> Stage1CompanyInfo:
    """Use Gemini structured output to resolve company name and official website."""
    safe_company = None if _looks_like_location_only(partial_company) else partial_company
    if safe_company and safe_company.strip().lower() in {"linkedin", "unknown", "none"}:
        safe_company = None

    snip_company, snip_title = _extract_company_from_snippets(search_snippets)

    if not safe_company and snip_company:
        safe_company = snip_company
    if not partial_title and snip_title:
        partial_title = snip_title

    relevant_snippets = [
        s
        for s in search_snippets
        if (
            not job_id
            or job_id in f"{s.get('url', '')} {s.get('title', '')} {s.get('content', '')}"
        )
        and "linkedin"
        in f"{s.get('url', '')} {s.get('title', '')} {s.get('content', '')}".lower()
    ]
    if relevant_snippets:
        search_snippets = relevant_snippets

    if not settings.gemini_api_key:
        return Stage1CompanyInfo(
            company_name=safe_company,
            company_website=normalize_company_website(partial_website),
            job_title=partial_title,
            source_used="heuristic_only",
            notes="GEMINI_API_KEY not set; skipped LLM disambiguation.",
        )

    client = genai.Client(api_key=settings.gemini_api_key)
    prompt = (
        "Identify the hiring company's name (never a city, region, or country), "
        "official root website (https://...), and job title ONLY if the evidence "
        "clearly corresponds to this specific LinkedIn job posting/ID. If the search "
        "results are unrelated pages that do not describe this LinkedIn job, return null "
        "for company_name and company_website. Exclude linkedin.com, job boards/ATS hosts, "
        "and social media domains from company_website.\n\n"
        f"LinkedIn URL: {normalized_url}\n"
        f"Job ID: {job_id or 'unknown'}\n"
        f"Partial Company Name: {safe_company or 'unknown'}\n"
        f"Partial Website: {partial_website or 'unknown'}\n"
        f"Partial Job Title: {partial_title or 'unknown'}\n"
        f"Search Results JSON: {json.dumps(search_snippets, ensure_ascii=False)}"
    )

    try:
        response = _generate_with_quota_retry(
            client=client,
            model=settings.gemini_model,
            prompt=prompt,
            schema=Stage1CompanyInfo,
        )
        if response.text:
            parsed = Stage1CompanyInfo.model_validate_json(response.text)
            if _looks_like_location_only(parsed.company_name):
                parsed.company_name = safe_company
            if (
                parsed.company_name
                and parsed.company_name.strip().lower() in {"linkedin", "unknown", "none"}
            ):
                parsed.company_name = safe_company
            parsed.company_website = normalize_company_website(parsed.company_website)
            norm_partial_site = normalize_company_website(partial_website)
            if norm_partial_site and (
                _score_website_for_company(norm_partial_site, parsed.company_name)
                > _score_website_for_company(parsed.company_website, parsed.company_name)
            ):
                parsed.company_website = norm_partial_site
            parsed.source_used = (
                "direct_html+tavily+gemini" if search_snippets else "direct_html+gemini"
            )
            return parsed
    except Exception as exc:
        err_detail = f"{exc.__class__.__name__}: {str(exc)[:220]}"
        print(
            f"[Stage1 Gemini Error] model={settings.gemini_model} -> {err_detail}",
            file=sys.stderr,
        )
        return Stage1CompanyInfo(
            company_name=safe_company,
            company_website=normalize_company_website(partial_website),
            job_title=partial_title,
            source_used="fallback_after_gemini_error",
            notes=f"Gemini error ({settings.gemini_model}): {err_detail}",
        )

    return Stage1CompanyInfo(
        company_name=safe_company,
        company_website=normalize_company_website(partial_website),
        job_title=partial_title,
        source_used="partial_only",
        notes="Could not parse structured output from Gemini.",
    )

def resolve_company_from_linkedin_url(
    raw_url: str, http_client: httpx.Client | None = None
) -> Stage1CompanyInfo:
    """Resolve a LinkedIn job URL to company name and official website."""
    normalized_url, job_id = parse_linkedin_job_url(raw_url)
    notes_parts: list[str] = []

    owns_client = http_client is None
    client = http_client or httpx.Client(timeout=settings.request_timeout)
    try:
        company_name, company_website, job_title, html_status = _extract_from_public_html(
            client, normalized_url
        )
        notes_parts.append(f"html={html_status}")
    finally:
        if owns_client:
            client.close()

    search_snippets: list[dict] = []
    if not company_name or not company_website:
        search_snippets = _tavily_search_snippets(
            job_id=job_id,
            normalized_url=normalized_url,
            company_hint=company_name,
            title_hint=job_title,
        )
        notes_parts.append(f"tavily_hits={len(search_snippets)}")

    if search_snippets or (company_name and not company_website):
        info = _disambiguate_with_gemini(
            normalized_url=normalized_url,
            job_id=job_id,
            partial_company=company_name,
            partial_website=company_website,
            partial_title=job_title,
            search_snippets=search_snippets,
        )
        combined_notes = "; ".join(notes_parts + ([info.notes] if info.notes else []))
        info.notes = combined_notes
        return info

    return Stage1CompanyInfo(
        company_name=company_name,
        company_website=normalize_company_website(company_website),
        job_title=job_title,
        source_used=html_status,
        notes="; ".join(notes_parts),
    )