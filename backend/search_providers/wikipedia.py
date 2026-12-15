"""
Wikipedia Search API Provider for Mark.
Provides encyclopedia-grade background knowledge and technical reference lookups.
Zero API keys, highly authoritative for concepts, standards, and historical data.
"""

from typing import List
import httpx
from bs4 import BeautifulSoup

from backend.search_providers.base import SearchProvider, SearchResult

WIKI_USER_AGENT = "MarkResearchAssistant/2.0 (https://github.com/mark-assistant; mark@local.net)"
REQUEST_TIMEOUT = 8.0


class WikipediaProvider(SearchProvider):
    name = "Wikipedia_API"
    priority = 50

    async def search(
        self,
        query: str,
        max_results: int = 5,
        categories: str = "general",
        time_range: str = "",
    ) -> List[SearchResult]:
        if not query.strip():
            return []

        clean_query = query.strip()
        headers = {"User-Agent": WIKI_USER_AGENT}
        params = {
            "action": "query",
            "list": "search",
            "srsearch": clean_query,
            "utf8": 1,
            "format": "json",
            "srlimit": max_results,
        }

        try:
            async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT, follow_redirects=True, headers=headers) as client:
                resp = await client.get("https://en.wikipedia.org/w/api.php", params=params)
                if resp.status_code != 200:
                    return []

                data = resp.json()
                items = data.get("query", {}).get("search", [])
                results: List[SearchResult] = []

                for item in items:
                    title = item.get("title", "")
                    raw_snippet = item.get("snippet", "")
                    snippet = BeautifulSoup(raw_snippet, "html.parser").get_text(separator=" ", strip=True)
                    url = f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}" if title else ""

                    if url and title:
                        results.append(
                            SearchResult(
                                title=f"{title} - Wikipedia",
                                url=url,
                                snippet=snippet,
                                source_name="en.wikipedia.org",
                                provider="Wikipedia_API",
                                score=0.9,
                            )
                        )
                    if len(results) >= max_results:
                        break

                return results
        except Exception as exc:
            print(f"[WikipediaProvider] Error: {exc}")
            return []
