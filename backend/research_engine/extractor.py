"""
Extraction Engine Subsystem (Phase 2.3 / 2.6).
Extracts structured article content, headings, metadata, publication dates,
tables, and lists while sanitizing untrusted content against prompt injection.
Reuses backend.web_scraper utilities without duplicating core logic.
"""

from datetime import datetime, timezone
import re
from typing import Any, Dict, List
from urllib.parse import urlparse

from bs4 import BeautifulSoup

from backend.research_engine.browser import BrowserFetchResult
from backend.research_engine.models import ExtractedPage
from backend.web_scraper import (
    _TRAFILATURA_AVAILABLE,
    clean_html_to_text,
    estimate_tokens,
    extract_metadata_from_soup,
    extract_relevant_passages,
    sanitize_scraped_text,
)

if _TRAFILATURA_AVAILABLE:
    import trafilatura

INJECTION_PATTERNS = [
    re.compile(r"(?i)ignore\s+(?:all\s+)?previous\s+instructions"),
    re.compile(r"(?i)system\s*prompt\s*:"),
    re.compile(r"(?i)you\s+are\s+now\s+(?:a|an)\s+"),
]


def neutralize_untrusted_text(text: str) -> str:
    cleaned = sanitize_scraped_text(text)
    for pat in INJECTION_PATTERNS:
        cleaned = pat.sub("[untrusted_instruction_neutralized]", cleaned)
    return cleaned


class ExtractionEngine:
    """Extracts clean structured information from fetched web pages."""

    def extract(
        self,
        fetch_res: BrowserFetchResult,
        query: str = "",
        snippet_fallback: str = "",
        title_hint: str = "",
        source_hint: str = "",
        publish_date_hint: str = "",
        provider: str = "",
        max_tokens: int = 2200,
    ) -> ExtractedPage:
        retrieved_at = datetime.now(timezone.utc).isoformat()
        domain = urlparse(fetch_res.url).netloc or source_hint

        if not fetch_res.success or not fetch_res.raw_html:
            safe_snip = neutralize_untrusted_text(snippet_fallback)
            return ExtractedPage(
                url=fetch_res.url,
                final_url=fetch_res.final_url or fetch_res.url,
                title=title_hint or domain,
                source_name=source_hint or domain,
                publish_date=publish_date_hint,
                retrieved_at=retrieved_at,
                main_text=safe_snip,
                snippet=safe_snip,
                tokens=estimate_tokens(safe_snip),
                extraction_method="snippet_fallback" if safe_snip else "none",
                fetch_status="access_restricted" if fetch_res.access_restricted else "failed",
                access_restricted=fetch_res.access_restricted,
                error=fetch_res.error,
                provider=provider,
            )

        raw = fetch_res.raw_html
        ctype = (fetch_res.content_type or "").lower()

        if "text/plain" in ctype or fetch_res.method == "jina_reader":
            bounded, trunc = extract_relevant_passages(raw, query=query, max_tokens=max_tokens)
            safe = neutralize_untrusted_text(bounded)
            return ExtractedPage(
                url=fetch_res.url,
                final_url=fetch_res.final_url or fetch_res.url,
                title=title_hint or domain,
                source_name=source_hint or domain,
                publish_date=publish_date_hint,
                retrieved_at=retrieved_at,
                main_text=safe,
                snippet=neutralize_untrusted_text(snippet_fallback),
                tokens=estimate_tokens(safe),
                truncated=trunc,
                extraction_method=fetch_res.method,
                fetch_status="ok",
                provider=provider,
            )

        soup = BeautifulSoup(raw, "html.parser")
        meta = extract_metadata_from_soup(soup, fetch_res.final_url or fetch_res.url)
        author_tag = soup.find("meta", attrs={"name": "author"})
        author = (author_tag.get("content", "").strip() if author_tag else "")

        headings = [
            h.get_text(separator=" ", strip=True)[:160]
            for h in soup.find_all(["h1", "h2", "h3"])
            if h.get_text(strip=True)
        ][:15]

        tables: List[List[List[str]]] = []
        for tbl in soup.find_all("table")[:3]:
            rows_data: List[List[str]] = []
            for tr in tbl.find_all("tr")[:12]:
                cells = [c.get_text(separator=" ", strip=True)[:80] for c in tr.find_all(["th", "td"])]
                if cells:
                    rows_data.append(cells)
            if rows_data:
                tables.append(rows_data)

        lists_data: List[List[str]] = []
        for lst in soup.find_all(["ul", "ol"])[:4]:
            items = [li.get_text(separator=" ", strip=True)[:140] for li in lst.find_all("li", recursive=False)]
            items = [i for i in items if len(i) > 8][:8]
            if len(items) >= 2:
                lists_data.append(items)

        extracted_text = ""
        method = "beautifulsoup"
        title = meta.get("title") or title_hint or domain
        source_name = meta.get("source_name") or source_hint or domain
        pub_date = meta.get("publish_date") or publish_date_hint

        if _TRAFILATURA_AVAILABLE:
            try:
                t_text = trafilatura.extract(
                    raw,
                    url=fetch_res.final_url or fetch_res.url,
                    include_links=True,
                    include_comments=False,
                    include_tables=True,
                    favor_precision=True,
                )
                if t_text and len(t_text.strip()) > 80:
                    extracted_text = t_text.strip()
                    method = "trafilatura"
                    t_meta = trafilatura.extract_metadata(raw)
                    if t_meta:
                        title = t_meta.title or title
                        source_name = t_meta.sitename or source_name
                        pub_date = str(t_meta.date or pub_date)
                        author = getattr(t_meta, "author", "") or author
            except Exception:
                extracted_text = ""

        if not extracted_text:
            extracted_text = clean_html_to_text(raw)

        if not extracted_text:
            extracted_text = snippet_fallback
            method = "snippet_fallback"

        if query and query.strip():
            bounded, trunc = extract_relevant_passages(extracted_text, query=query, max_tokens=max_tokens)
        else:
            bounded, trunc = extract_relevant_passages(extracted_text, query="", max_tokens=max_tokens)

        safe_main = neutralize_untrusted_text(bounded)
        return ExtractedPage(
            url=fetch_res.url,
            final_url=fetch_res.final_url or fetch_res.url,
            title=neutralize_untrusted_text(title),
            source_name=source_name,
            publish_date=pub_date,
            retrieved_at=retrieved_at,
            author=author,
            headings=[neutralize_untrusted_text(h) for h in headings],
            tables=tables,
            lists=lists_data,
            main_text=safe_main,
            snippet=neutralize_untrusted_text(snippet_fallback),
            tokens=estimate_tokens(safe_main),
            truncated=trunc,
            extraction_method=method,
            fetch_status="ok" if safe_main else "empty",
            provider=provider,
        )


extraction_engine = ExtractionEngine()
