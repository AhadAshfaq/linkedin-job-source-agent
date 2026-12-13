"""Stage 2: Find and rank candidate career pages and ATS job boards for a company."""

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
from app.models import CareerRankingResult, RankedCareerCandidate


_BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9,de;q=0.8",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

_COMMON_CAREER_PATHS = [
    "/careers",
    "/jobs",
    "/company/careers",
    "/about/careers",
    "/careers/jobs",
    "/en/careers",
    "/karriere",
]

_ATS_DOMAINS = (
    "ashbyhq.com",
    "greenhouse.io",
    "lever.co",
    "myworkdayjobs.com",
    "smartrecruiters.com",
    "workable.com",
    "bamboohr.com",
    "recruitee.com",
    "personio.de",
    "personio.com",
    "teamtailor.com",
    "jobs.lever.co",
    "boards.greenhouse.io",
    "job-boards.greenhouse.io",
    "jobs.ashbyhq.com",
)

_BLOCKED_AGGREGATOR_HOSTS = (
    "haystackapp.io",
    "expado.app",
    "randstad.de",
    "kleinanzeigen.de",
    "jobstore.com",
    "roletrackr.com",
    "wellfound.com",
    "indeed.com",
    "indeed.de",
    "glassdoor.com",
    "glassdoor.de",
    "stepstone.de",
    "getclera.com",
    "welcometothejungle.com",
    "otta.com",
    "levels.fyi",
    "builtin.com",
    "kununu.com",
    "remjobs.works", 
    "usnews.com",
    "linkedin.com",
)

_CAREER_KEYWORDS = (
    "career",
    "careers",
    "job",
    "jobs",
    "openings",
    "positions",
    "vacancies",
    "join-us",
    "join_us",
    "work-with-us",
    "talent",
    "karriere",
    "stellen",
    "stellenangebote",
)

_SKIP_SCHEMES = ("mailto:", "tel:", "javascript:", "data:")

_SKIP_EXTENSIONS = (
    ".pdf",
    ".jpg",
    ".jpeg",
    ".png",
    ".gif",
    ".svg",
    ".webp",
    ".zip",
    ".css",
    ".js",
    ".xml",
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

def _canonicalize_candidate_url(raw_url: str) -> str:
    """Normalize scheme/host casing and strip fragments while preserving query params."""
    parsed = urlparse(raw_url.strip())
    scheme = parsed.scheme.lower() or "https"
    netloc = parsed.netloc.lower()
    path = parsed.path or "/"
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")
    return urlunparse((scheme, netloc, path, "", parsed.query, ""))

def _is_valid_http_url(url: str) -> bool:
    """Return True for valid http(s) URLs without non-web schemes, static assets, or errors."""
    lowered = url.lower()
    if any(lowered.startswith(prefix) for prefix in _SKIP_SCHEMES):
        return False
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return False
    if any(parsed.path.lower().endswith(ext) for ext in _SKIP_EXTENSIONS):
        return False
    if _is_error_or_aggregator_url(url):
        return False
    return True

def _is_ats_domain(url: str) -> bool:
    """Return True if the URL host matches a known ATS platform."""
    host = urlparse(url).netloc.lower()
    return any(ats in host for ats in _ATS_DOMAINS)

def _is_ats_or_career_url(url: str, label: str = "") -> bool:
    """Check if a URL or its link/snippet label strongly relates to careers or ATS."""
    if _is_error_or_aggregator_url(url):
        return False
    parsed = urlparse(url)
    host = parsed.netloc.lower()
    path_and_query = f"{parsed.path} {parsed.query}".lower()
    text = f"{host} {path_and_query} {label}".lower()

    if _is_ats_domain(url):
        return True
    if host.startswith(("careers.", "jobs.", "karriere.")):
        return True
    return any(kw in text for kw in _CAREER_KEYWORDS)

def _company_tokens(company_name: str | None) -> list[str]:
    """Extract normalized company-name tokens (3+ chars) for domain/slug matching."""
    if not company_name:
        return []
    stop = {"gmbh", "inc", "ltd", "corp", "group", "und", "and", "the", "ag", "se"}
    return [
        t.lower()
        for t in re.findall(r"[A-Za-z0-9]{3,}", company_name)
        if t.lower() not in stop
    ]

def _ats_matches_company(url: str, company_name: str | None) -> bool:
    """Return True if an ATS URL's subdomain or root path slug matches the company."""
    tokens = _company_tokens(company_name)
    if not tokens:
        return True
    parsed = urlparse(url)
    host = parsed.netloc.lower()
    first_seg = next((p.lower() for p in parsed.path.split("/") if p), "")
    slug_target = f"{host} {first_seg}"
    return any(tok in slug_target for tok in tokens)

def _heuristic_score(
    url: str, label: str = "", company_name: str | None = None
) -> float:
    """Assign a baseline heuristic score (0.0–1.0) for candidate career URLs."""
    parsed = urlparse(url)
    host = parsed.netloc.lower()
    path = parsed.path.lower()
    text = f"{path} {label}".lower()

    score = 0.2
    tokens = _company_tokens(company_name)
    if tokens:
        url_slug_area = f"{host} {path}"
        if any(tok in url_slug_area for tok in tokens):
            score += 0.35
        elif _is_ats_domain(url):
            score -= 0.85

    if _is_ats_domain(url):
        score += 0.65
    if host.startswith(("careers.", "jobs.", "karriere.")):
        score += 0.4
    if re.search(r"/(careers|jobs|karriere|openings|vacancies|positions)(/|$)", path):
        score += 0.25
    if any(
        kw in text
        for kw in ("open positions", "open roles", "job openings", "view jobs", "apply")
    ):
        score += 0.1
    if any(
        bad in path
        for bad in ("/blog", "/news", "/press", "/privacy", "/terms", "/cookie", "/login", "/legal")
    ):
        score -= 0.45

    return round(max(0.0, min(1.0, score)), 3)

def _fetch_html(client: httpx.Client, url: str) -> tuple[str | None, str]:
    """Fetch HTML text and final resolved URL string."""
    try:
        resp = client.get(url, headers=_BROWSER_HEADERS, follow_redirects=True)
    except httpx.HTTPError as exc:
        return None, f"http_error:{exc.__class__.__name__}"

    final_url = str(resp.url)
    if _is_error_or_aggregator_url(final_url):
        return None, "redirected_to_error_or_aggregator"
    if resp.status_code != 200 or not resp.text:
        return None, f"http_{resp.status_code}"
    return resp.text, final_url

def _add_candidate(
    candidates: dict[str, str], raw_url: str, label: str, boost_ats: bool = False
) -> None:
    """Validate, canonicalize, and store a candidate URL with its richest label."""
    if not _is_valid_http_url(raw_url):
        return
    canon = _canonicalize_candidate_url(raw_url)
    enriched_label = f"[ATS] {label}".strip() if (boost_ats and _is_ats_domain(canon)) else label
    existing = candidates.get(canon, "")
    if len(enriched_label) > len(existing):
        candidates[canon] = enriched_label

def _add_root_ats_board_if_applicable(
    candidates: dict[str, str], url: str, label: str
) -> None:
    """If `url` is a deep job/posting path on an ATS board, also enqueue the root board URL."""
    parsed = urlparse(url)
    host = parsed.netloc.lower()
    parts = [p for p in parsed.path.split("/") if p]

    root_url: str | None = None
    if ("ashbyhq.com" in host or "lever.co" in host) and len(parts) >= 2:
        root_url = f"https://{parsed.netloc}/{parts[0]}"
    elif "greenhouse.io" in host and len(parts) >= 2 and parts[0] != "embed":
        root_url = f"https://{parsed.netloc}/{parts[0]}"

    if root_url and _is_valid_http_url(root_url):
        _add_candidate(candidates, root_url, f"ATS board root ({label})", boost_ats=True)

def _extract_candidate_links(
    html: str, base_url: str, candidates: dict[str, str], from_career_page: bool = False
) -> None:
    """Extract relevant career/ATS links from HTML into `candidates[url] = label`."""
    soup = BeautifulSoup(html, "lxml")
    for anchor in soup.find_all("a", href=True):
        raw_href = (anchor.get("href") or "").strip()
        if not raw_href or raw_href.startswith("#"):
            continue
        abs_url = urljoin(base_url, raw_href).split("#", 1)[0]
        if not _is_valid_http_url(abs_url):
            continue

        anchor_text = " ".join(anchor.get_text(" ", strip=True).split())[:120]
        aria_label = (anchor.get("aria-label") or "").strip()[:80]
        label = " | ".join(part for part in (anchor_text, aria_label) if part)

        if _is_ats_or_career_url(abs_url, label):
            _add_candidate(candidates, abs_url, label, boost_ats=from_career_page)
            _add_root_ats_board_if_applicable(candidates, abs_url, label)

def _tavily_career_search(
    company_name: str | None, company_website: str | None
) -> dict[str, str]:
    """Search Tavily for career pages and ATS job boards when direct scan is sparse."""
    if not settings.tavily_api_key or (not company_name and not company_website):
        return {}

    domain: str | None = None
    if company_website:
        host = urlparse(company_website).netloc.lower()
        domain = host[4:] if host.startswith("www.") else host

    queries: list[str] = []
    if domain:
        queries.append(f"site:{domain} careers or jobs")
    if domain:
        sld = domain.split(".")[0]
        if len(sld) >= 3:
            queries.append(f"site:{sld}.jobs OR site:careers.{domain} OR site:jobs.{domain}")
    if company_name:
        queries.append(f'"{company_name}" careers or jobs or "open positions"')
        queries.append(
            f'"{company_name}" site:ashbyhq.com or site:greenhouse.io or site:lever.co or site:myworkdayjobs.com'
        )
        queries.append(
            f'"{company_name}" (careers or jobs or karriere or "open positions") -blog -news'
        )
    
    tavily = TavilyClient(api_key=settings.tavily_api_key)
    found: dict[str, str] = {}

    for q in queries[:4]:
        try:
            resp = tavily.search(query=q, max_results=5, search_depth="basic")
            for item in resp.get("results", []):
                url = (item.get("url") or "").strip()
                if not _is_valid_http_url(url):
                    continue
                if _is_ats_domain(url) and not _ats_matches_company(url, company_name):
                    continue
                title = (item.get("title") or "").strip()[:100]
                snippet = (item.get("content") or "").strip()[:160]
                label = f"{title} — {snippet}".strip(" —")
                if _is_ats_or_career_url(url, label):
                    _add_candidate(found, url, label, boost_ats=True)
                    _add_root_ats_board_if_applicable(found, url, label)
        except Exception:
            continue

    return found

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
        if _last_gemini_call_ts > 0 and elapsed < settings.gemini_min_interval:
            time.sleep(settings.gemini_min_interval - elapsed)
        _last_gemini_call_ts = time.monotonic()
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

def _rank_with_gemini(
    company_name: str | None,
    company_website: str | None,
    job_title: str | None,
    candidate_entries: list[dict[str, str]],
) -> tuple[CareerRankingResult | None, str | None]:
    """Use Gemini structured output to rank compact candidate career/ATS URLs."""
    if not settings.gemini_api_key or not candidate_entries:
        return None, None

    client = genai.Client(api_key=settings.gemini_api_key)
    prompt = (
        "Rank these candidate URLs by how likely they are to be the company's "
        "career page, open-roles listing, or ATS job board (Ashby, Greenhouse, Lever, "
        "Workday, SmartRecruiters, Workable, Personio, BambooHR, Recruitee, Teamtailor). "
        "Prioritize direct ATS boards and job listings over general blog, news, or legal pages.\n\n"
        f"Company Name: {company_name or 'unknown'}\n"
        f"Company Website: {company_website or 'unknown'}\n"
        f"Target Job Title: {job_title or 'unknown'}\n"
        f"Candidates JSON: {json.dumps(candidate_entries[:25], ensure_ascii=False)}"
    )

    try:
        response = _generate_with_quota_retry(
            client=client,
            model=settings.gemini_model,
            prompt=prompt,
            schema=CareerRankingResult,
        )

        if response.text:
            return CareerRankingResult.model_validate_json(response.text), None
    except Exception as exc:
        err_detail = f"{exc.__class__.__name__}: {str(exc)[:220]}"
        print(
            f"[Stage2 Gemini Error] model={settings.gemini_model} -> {err_detail}",
            file=sys.stderr,
        )
        return None, err_detail

    return None, None

def discover_career_candidates(
    company_name: str | None,
    company_website: str | None,
    job_title: str | None = None,
    http_client: httpx.Client | None = None,
    max_candidates: int = 8,
) -> tuple[list[RankedCareerCandidate], str]:
    """Discover, deduplicate, and rank candidate career/ATS URLs for a company."""
    candidates: dict[str, str] = {}
    notes: list[str] = []

    owns_client = http_client is None
    client = http_client or httpx.Client(timeout=settings.request_timeout)

    try:
        if company_website:
            home_html, home_status = _fetch_html(client, company_website)
            notes.append(f"homepage={home_status}")
            if home_html:
                _extract_candidate_links(
                    home_html, company_website, candidates, from_career_page=False
                )

            career_pages_to_scan: list[str] = []
            for u in list(candidates.keys()):
                if _is_ats_or_career_url(u, candidates[u]) and not _is_ats_domain(u):
                    career_pages_to_scan.append(u)

            base_root = company_website.rstrip("/")
            for path in _COMMON_CAREER_PATHS:
                probe_url = _canonicalize_candidate_url(f"{base_root}{path}")
                if probe_url not in career_pages_to_scan:
                    career_pages_to_scan.append(probe_url)

            scanned = 0
            for c_url in career_pages_to_scan:
                if scanned >= 4 or any(_is_ats_domain(u) for u in candidates):
                    break
                c_html, resolved_c_url = _fetch_html(client, c_url)
                scanned += 1
                if c_html:
                    _add_candidate(candidates, resolved_c_url, f"career page {resolved_c_url}")
                    _extract_candidate_links(
                        c_html, resolved_c_url, candidates, from_career_page=True
                    )
            notes.append(f"after_career_scan={len(candidates)}")
    finally:
        if owns_client:
            client.close()

    if not any(_is_ats_domain(u) for u in candidates) and (
        len(candidates) < 3 or not company_website):
        search_links = _tavily_career_search(company_name, company_website)
        for u, lbl in search_links.items():
            _add_candidate(candidates, u, lbl, boost_ats=True)
        notes.append(f"tavily_candidates={len(search_links)}")

    if not candidates:
        return [], "; ".join(notes)

    sorted_by_heuristic = sorted(
    candidates.items(),
    key=lambda item: _heuristic_score(item[0], item[1], company_name),
    reverse=True,)[:20]

    compact_entries = [
        {"url": url, "context": label} for url, label in sorted_by_heuristic
    ]

    matched_ats_urls = [
        u for u in candidates if _is_ats_domain(u) and _ats_matches_company(u, company_name)]
    ats_candidates_count = len(matched_ats_urls)
    if ats_candidates_count >= 2:
        fast_ranked = [
            RankedCareerCandidate(
                url=url,
                score=_heuristic_score(url, label, company_name),
                reason=label or "Heuristic ATS match (skipped Gemini)",
            )
            for url, label in sorted_by_heuristic[:max_candidates]]
        
        notes.append(f"ranked_by=heuristic_ats_fastpath({ats_candidates_count})")
        return fast_ranked, "; ".join(notes)

    llm_result, llm_err = _rank_with_gemini(
        company_name=company_name,
        company_website=company_website,
        job_title=job_title,
        candidate_entries=compact_entries,
    )
    if llm_err:
        notes.append(f"gemini_err={llm_err}")

    if llm_result and llm_result.candidates:
        valid_urls = set(candidates.keys())
        ranked: list[RankedCareerCandidate] = []
        seen: set[str] = set()
        for item in llm_result.candidates:
            canon = _canonicalize_candidate_url(item.url)
            match_url = (
                canon
                if canon in valid_urls
                else (item.url if item.url in valid_urls else None)
            )
            if match_url and match_url not in seen:
                seen.add(match_url)
                ranked.append(
                    RankedCareerCandidate(
                        url=match_url,
                        score=item.score,
                        reason=item.reason,
                    )
                )
        for url, label in sorted_by_heuristic:
            if url not in seen and len(ranked) < max_candidates:
                seen.add(url)
                ranked.append(
                    RankedCareerCandidate(
                        url=url,
                        score=_heuristic_score(url, label, company_name),
                        reason=label or "Heuristic career/ATS match",
                    )
                )
        ranked.sort(key=lambda c: c.score, reverse=True)
        notes.append("ranked_by=gemini")
        return ranked[:max_candidates], "; ".join(notes)

    fallback = [
        RankedCareerCandidate(
            url=url,
            score=_heuristic_score(url, label),
            reason=label or "Heuristic career/ATS match",
        )
        for url, label in sorted_by_heuristic[:max_candidates]
    ]
    notes.append("ranked_by=heuristic")
    return fallback, "; ".join(notes)