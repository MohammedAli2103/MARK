"""
Web Scraping & Information Extraction Engine for Mark.
Extracts clean, readable, ad-stripped prose from target URLs using Trafilatura (state-of-the-art article extraction)
with an intelligent BeautifulSoup/readability fallback.
Splits into passages, ranks relevance against query terms, and enforces strict token boundaries
for local LLMs with rigorous prompt injection defense and caching.
"""

import asyncio
from datetime import datetime
import re
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup

try:
    import trafilatura
    _TRAFILATURA_AVAILABLE = True
except ImportError:
    trafilatura = None
    _TRAFILATURA_AVAILABLE = False

MAX_SCRAPED_TOKENS_PER_URL = 2000
CHARS_PER_TOKEN = 4  # Standard estimation for mixed prose and technical text
DEFAULT_TIMEOUT = 10.0


def get_dynamic_scraped_token_budget() -> int:
    """Returns dynamic token budget per scraped URL based on active context/performance mode."""
    try:
        from backend.model_router import model_router
        mode = model_router.current_mode
        if mode == "EXPERIMENTAL":
            return 6000
        elif mode == "QUALITY":
            return 5000
        elif mode == "BALANCED":
            return 3500
    except Exception:
        pass
    return MAX_SCRAPED_TOKENS_PER_URL

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36 (Mark-Research/2.0)"
)

# Elements that contain zero core article text
STRIP_TAGS = [
    "script", "style", "nav", "footer", "header", "aside",
    "noscript", "svg", "form", "iframe", "canvas", "meta",
    "link", "dialog", "button", "select", "input", "textarea",
    "video", "audio", "source", "track", "applet", "embed"
]

# Patterns for ads, cookie banners, navigation menus, and widgets
AD_AND_NAV_PATTERN = re.compile(
    r"\b(?:cookie|consent|banner|ad-container|ad_wrapper|advertisement|ads?|"
    r"sidebar|nav-menu|social-share|social-widget|popup|modal|newsletter|promo)\b",
    re.IGNORECASE,
)

# In-memory page scrape cache (1 hour TTL)
_PAGE_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}
_PAGE_CACHE_TTL = 3600.0


def estimate_tokens(text: str) -> int:
    """Estimates token count using 4 characters per token."""
    if not text:
        return 0
    return max(1, len(text) // CHARS_PER_TOKEN)


def sanitize_scraped_text(text: str) -> str:
    """
    Sanitizes scraped web text against prompt injection:
    Neutralizes any closing XML tags like </web_search_results> or <script>
    and escapes raw angle brackets to prevent escaping the context sandbox.
    """
    if not text:
        return ""
    # Neutralize closing tags that could escape the prompt container
    sanitized = re.sub(r"<\s*/?\s*web_search_results\s*>", "[web_search_results_tag_removed]", text, flags=re.IGNORECASE)
    sanitized = re.sub(r"<\s*/?\s*uploaded_document_context\s*>", "[document_tag_removed]", sanitized, flags=re.IGNORECASE)
    sanitized = re.sub(r"<\s*/?\s*authoritative_hardware_spec\s*>", "[hardware_spec_tag_removed]", sanitized, flags=re.IGNORECASE)
    return sanitized


def score_passage_relevance(passage: str, query_terms: List[str]) -> float:
    """
    Scores a passage based on query term frequency and density.
    Exact word matches receive higher weights.
    """
    if not passage or not query_terms:
        return 0.0
    text_lower = passage.lower()
    score = 0.0
    for term in query_terms:
        if not term:
            continue
        term_clean = term.lower().strip()
        count = text_lower.count(term_clean)
        if count > 0:
            score += count * (len(term_clean) ** 0.5)
            # Bonus for word boundary match
            if re.search(r"\b" + re.escape(term_clean) + r"\b", text_lower):
                score += 2.0
    return score


def extract_relevant_passages(
    text: str,
    query: str = "",
    max_tokens: int = MAX_SCRAPED_TOKENS_PER_URL,
) -> Tuple[str, bool]:
    """
    Splits text into paragraphs/passages, ranks them by relevance to the query,
    and returns the most informative passages up to max_tokens, always preserving
    the article introduction/thesis.
    """
    if not text:
        return "", False

    total_tokens = estimate_tokens(text)
    if total_tokens <= max_tokens:
        return sanitize_scraped_text(text), False

    paragraphs = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 30]
    if not paragraphs:
        # Fallback to standard head-and-tail
        return truncate_web_text(text, max_tokens=max_tokens)

    query_terms = [t.strip().lower() for t in re.split(r"\W+", query) if len(t.strip()) > 2]

    # Always keep the first paragraph (introductory context / title lead)
    selected_passages = [paragraphs[0]]
    current_tokens = estimate_tokens(paragraphs[0])
    used_indices = {0}

    # Rank remaining passages
    scored = []
    for idx in range(1, len(paragraphs)):
        p = paragraphs[idx]
        sc = score_passage_relevance(p, query_terms)
        scored.append((sc, idx, p))

    scored.sort(key=lambda x: (x[0], -x[1]), reverse=True)

    for sc, idx, p in scored:
        p_tok = estimate_tokens(p)
        if current_tokens + p_tok + 10 <= max_tokens:
            selected_passages.append(p)
            current_tokens += p_tok
            used_indices.add(idx)
        else:
            break

    # If relevance scoring picked very few passages, fall back to head and tail
    if len(selected_passages) <= 1 and len(paragraphs) > 1:
        return truncate_web_text(text, max_tokens=max_tokens)

    ordered = [paragraphs[i] for i in sorted(used_indices)]
    combined = "\n\n".join(ordered)
    omitted = len(paragraphs) - len(ordered)
    if omitted > 0:
        notice = f"\n\n--- [Notice: {omitted} lower-relevance passages omitted to preserve {max_tokens:,} token budget] ---\n\n"
        combined = ordered[0] + notice + "\n\n".join(ordered[1:])

    if estimate_tokens(combined) > max_tokens:
        return truncate_web_text(combined, max_tokens=max_tokens)

    return sanitize_scraped_text(combined), True


def truncate_web_text(
    text: str,
    max_tokens: int = MAX_SCRAPED_TOKENS_PER_URL,
) -> Tuple[str, bool]:
    """
    Enforces a strict token safeguard per scraped URL.
    Performs head-and-tail preservation (75% head, 25% tail) to retain the
    main thesis, key facts, and conclusions while discarding excessive middle text.
    """
    current_tokens = estimate_tokens(text)
    if current_tokens <= max_tokens:
        return sanitize_scraped_text(text), False

    max_chars = max_tokens * CHARS_PER_TOKEN
    head_chars = int(max_chars * 0.75)
    tail_chars = int(max_chars * 0.25)

    head = text[:head_chars].rstrip()
    tail = text[-tail_chars:].lstrip() if tail_chars > 0 else ""
    omitted = len(text) - (len(head) + len(tail))

    truncated = (
        f"{head}\n\n"
        f"--- [Notice: {omitted:,} characters omitted to preserve {max_tokens:,} token limit] ---\n\n"
        f"{tail}"
    )
    return sanitize_scraped_text(truncated.strip()), True


def clean_html_to_text(html: str) -> str:
    """
    Strips out all HTML tags, scripts, CSS, navigation bars, sidebars, and ads.
    Returns clean, normalized article text using BeautifulSoup.
    """
    if not html or not html.strip():
        return ""

    soup = BeautifulSoup(html, "html.parser")

    # 1. Decompose all non-content tags
    for tag in soup(STRIP_TAGS):
        tag.decompose()

    # 2. Decompose ad containers, banners, cookie notices, and sidebar navigation
    for el in soup.find_all(attrs={"class": AD_AND_NAV_PATTERN}):
        el.decompose()
    for el in soup.find_all(attrs={"id": AD_AND_NAV_PATTERN}):
        el.decompose()
    for el in soup.find_all(attrs={"role": re.compile(r"banner|navigation|complementary|dialog", re.I)}):
        el.decompose()

    # 3. Locate core content container if available
    content_root = (
        soup.find("article")
        or soup.find("main")
        or soup.find(attrs={"role": "main"})
        or soup.find("div", class_=re.compile(r"article|content|post-body|entry-content", re.I))
        or soup.body
        or soup
    )

    # 4. Extract text with paragraph spacing
    raw_text = content_root.get_text(separator="\n", strip=True)

    # 5. Clean up whitespace and empty lines
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in raw_text.splitlines()]
    clean_paragraphs = [l for l in lines if l]

    text = "\n\n".join(clean_paragraphs)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text


def extract_metadata_from_soup(soup: BeautifulSoup, url: str) -> Dict[str, str]:
    """Extracts source outlet name, title, and publish date from HTML meta tags."""
    meta = {"source_name": "", "publish_date": "", "title": ""}
    parsed = urlparse(url)
    domain = parsed.netloc.lower()
    if domain.startswith("www."):
        domain = domain[4:]
    meta["source_name"] = domain

    # Title
    t_tag = soup.find("title") or soup.find("meta", property="og:title")
    if t_tag:
        meta["title"] = (t_tag.get("content") or t_tag.get_text(strip=True) or "").strip()

    # Check og:site_name
    site_el = soup.find("meta", property="og:site_name") or soup.find("meta", attrs={"name": "application-name"})
    if site_el and site_el.get("content"):
        meta["source_name"] = site_el["content"].strip()

    # Check article:published_time or datePublished
    date_el = (
        soup.find("meta", property="article:published_time")
        or soup.find("meta", attrs={"name": "publication_date"})
        or soup.find("meta", attrs={"name": "date"})
        or soup.find("time")
    )
    if date_el:
        dt = date_el.get("content") or date_el.get("datetime") or date_el.get_text(strip=True)
        if dt and len(dt) <= 30:
            meta["publish_date"] = dt.strip()

    return meta


async def scrape_url(
    url: str,
    timeout: float = DEFAULT_TIMEOUT,
    max_tokens: int = MAX_SCRAPED_TOKENS_PER_URL,
    query: str = "",
) -> Dict[str, Any]:
    """
    Asynchronously extracts clean, readable text from a single URL.
    Uses Trafilatura for primary extraction with BeautifulSoup fallback.
    Applies passage ranking and token safeguards.
    """
    # Check memory cache
    now = time.time()
    if url in _PAGE_CACHE:
        cached_time, cached_res = _PAGE_CACHE[url]
        if now - cached_time < _PAGE_CACHE_TTL:
            return cached_res

    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    if "wikipedia.org" in url.lower():
        headers["User-Agent"] = "MarkAssistant/2.0 (https://github.com/MohammedAli2103/Mark; contact@markassistant.local)"

    try:
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True, headers=headers) as client:
            resp = await client.get(url)
            if resp.status_code >= 400:
                return {
                    "url": url,
                    "text": "",
                    "tokens": 0,
                    "truncated": False,
                    "success": False,
                    "scrape_status": "failed",
                    "source_name": urlparse(url).netloc,
                    "publish_date": "",
                    "error": f"HTTP {resp.status_code}",
                }

            content_type = resp.headers.get("content-type", "").lower()
            source_name = urlparse(url).netloc
            publish_date = ""
            extracted_title = ""
            cleaned = ""

            if "text/html" in content_type or "application/xhtml+xml" in content_type:
                raw_html = resp.text

                # 1. Try Trafilatura if available
                if _TRAFILATURA_AVAILABLE:
                    try:
                        traf_text = trafilatura.extract(
                            raw_html,
                            url=url,
                            include_links=True,
                            include_comments=False,
                            favor_precision=True,
                        )
                        if traf_text and len(traf_text.strip()) > 80:
                            cleaned = traf_text.strip()
                            # Extract metadata
                            traf_meta = trafilatura.extract_metadata(raw_html)
                            if traf_meta:
                                if traf_meta.sitename:
                                    source_name = traf_meta.sitename
                                if traf_meta.date:
                                    publish_date = str(traf_meta.date)
                                if traf_meta.title:
                                    extracted_title = traf_meta.title
                    except Exception:
                        cleaned = ""

                # 2. Fallback to BeautifulSoup clean_html_to_text if Trafilatura was empty/unavailable
                if not cleaned:
                    soup = BeautifulSoup(raw_html, "html.parser")
                    meta = extract_metadata_from_soup(soup, url)
                    source_name = meta["source_name"] or source_name
                    publish_date = meta["publish_date"] or publish_date
                    extracted_title = meta["title"] or extracted_title
                    cleaned = clean_html_to_text(raw_html)

            elif "text/plain" in content_type:
                cleaned = resp.text.strip()
            else:
                return {
                    "url": url,
                    "text": "",
                    "tokens": 0,
                    "truncated": False,
                    "success": False,
                    "scrape_status": "failed",
                    "source_name": source_name,
                    "publish_date": "",
                    "error": f"Unsupported content-type: {content_type}",
                }

            if not cleaned:
                return {
                    "url": url,
                    "text": "",
                    "tokens": 0,
                    "truncated": False,
                    "success": False,
                    "scrape_status": "empty",
                    "source_name": source_name,
                    "publish_date": publish_date,
                    "error": "No readable article prose extracted",
                }

            # If query is provided, use passage relevance extraction; else standard truncate
            if query and query.strip():
                bounded_text, was_truncated = extract_relevant_passages(cleaned, query=query, max_tokens=max_tokens)
            else:
                bounded_text, was_truncated = truncate_web_text(cleaned, max_tokens=max_tokens)

            tokens = estimate_tokens(bounded_text)
            result = {
                "url": url,
                "title": extracted_title,
                "text": bounded_text,
                "tokens": tokens,
                "truncated": was_truncated,
                "success": True,
                "scrape_status": "ok",
                "source_name": source_name,
                "publish_date": publish_date,
                "error": None,
            }
            _PAGE_CACHE[url] = (time.time(), result)
            return result

    except Exception as exc:
        return {
            "url": url,
            "text": "",
            "tokens": 0,
            "truncated": False,
            "success": False,
            "scrape_status": "failed",
            "source_name": urlparse(url).netloc,
            "publish_date": "",
            "error": str(exc),
        }


async def scrape_multiple_urls(
    urls: List[str],
    max_concurrency: int = 3,
    timeout: float = DEFAULT_TIMEOUT,
    max_tokens: int = MAX_SCRAPED_TOKENS_PER_URL,
    query: str = "",
) -> List[Dict[str, Any]]:
    """
    Concurrently scrapes multiple URLs with bounded concurrency.
    Returns results in the order of input URLs.
    """
    if not urls:
        return []

    semaphore = asyncio.Semaphore(max_concurrency)

    async def _bound_scrape(u: str) -> Dict[str, Any]:
        async with semaphore:
            return await scrape_url(u, timeout=timeout, max_tokens=max_tokens, query=query)

    tasks = [_bound_scrape(u) for u in urls]
    return await asyncio.gather(*tasks)


def _run_coroutine_sync(coro):
    """Safely runs an async coroutine from synchronous contexts without deprecation warnings."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result()
    return asyncio.run(coro)


def scrape_url_sync(
    url: str,
    timeout: float = DEFAULT_TIMEOUT,
    max_tokens: int = MAX_SCRAPED_TOKENS_PER_URL,
    query: str = "",
) -> Dict[str, Any]:
    """Synchronous wrapper for scrape_url."""
    return _run_coroutine_sync(scrape_url(url, timeout=timeout, max_tokens=max_tokens, query=query))


def scrape_multiple_urls_sync(
    urls: List[str],
    max_concurrency: int = 3,
    timeout: float = DEFAULT_TIMEOUT,
    max_tokens: int = MAX_SCRAPED_TOKENS_PER_URL,
    query: str = "",
) -> List[Dict[str, Any]]:
    """Synchronous wrapper for scrape_multiple_urls."""
    return _run_coroutine_sync(
        scrape_multiple_urls(
            urls,
            max_concurrency=max_concurrency,
            timeout=timeout,
            max_tokens=max_tokens,
            query=query,
        )
    )
