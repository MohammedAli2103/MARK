"""
DuckDuckGo Direct HTML Scraper Search Provider for Mark.
Directly parses html.duckduckgo.com without API keys or token requirements.
Decodes uddg= proxy links into genuine direct article URLs.
"""

import re
from typing import List
from urllib.parse import parse_qs, unquote, urlparse

import httpx
from bs4 import BeautifulSoup

from backend.search_providers.base import SearchProvider, SearchResult

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
REQUEST_TIMEOUT = 9.0


def _clean_ddg_url(raw_url: str) -> str:
    """Extracts and decodes the target URL from DuckDuckGo wrapper links."""
    if not raw_url:
        return ""
    if "uddg=" in raw_url:
        parsed = parse_qs(urlparse(raw_url).query)
        if "uddg" in parsed and parsed["uddg"]:
            return unquote(parsed["uddg"][0])
    return raw_url


class DDGHTMLProvider(SearchProvider):
    name = "DuckDuckGo_HTML"
    priority = 30

    async def search(
        self,
        query: str,
        max_results: int = 5,
        categories: str = "general",
        time_range: str = "",
    ) -> List[SearchResult]:
        if not query.strip():
            return []

        headers = {
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
            "Referer": "https://html.duckduckgo.com/",
        }
        payload = {"q": query.strip(), "b": ""}
        if time_range in ("d", "w", "m"):
            payload["df"] = time_range

        try:
            async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT, follow_redirects=True, headers=headers) as client:
                resp = await client.post("https://html.duckduckgo.com/html/", data=payload)
                if resp.status_code != 200:
                    resp = await client.get("https://html.duckduckgo.com/html/", params=payload)
                if resp.status_code != 200:
                    return []

                soup = BeautifulSoup(resp.text, "html.parser")
                results: List[SearchResult] = []

                for result_div in soup.select(".result"):
                    title_el = result_div.select_one(".result__title a")
                    snippet_el = result_div.select_one(".result__snippet")

                    if not title_el:
                        continue

                    raw_url = title_el.get("href", "")
                    clean_url = _clean_ddg_url(raw_url)
                    title = title_el.get_text(separator=" ", strip=True)
                    snippet = snippet_el.get_text(separator=" ", strip=True) if snippet_el else ""

                    if not clean_url or "duckduckgo.com" in clean_url or not clean_url.startswith("http"):
                        continue

                    domain = urlparse(clean_url).netloc
                    results.append(
                        SearchResult(
                            title=title,
                            url=clean_url,
                            snippet=snippet,
                            source_name=domain,
                            provider="DuckDuckGo_HTML",
                        )
                    )
                    if len(results) >= max_results:
                        break

                return results
        except Exception as exc:
            print(f"[DDGHTMLProvider] Error: {exc}")
            return []
