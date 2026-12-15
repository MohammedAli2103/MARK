"""
Brave Search API Provider for Mark.
Optional provider activated when BRAVE_SEARCH_API_KEY environment variable is configured.
Independent index, high freshness, no reliance on Google or Bing.
"""

import os
from typing import List
from urllib.parse import urlparse

import httpx

from backend.search_providers.base import SearchProvider, SearchResult

REQUEST_TIMEOUT = 8.0


class BraveSearchProvider(SearchProvider):
    name = "Brave_Search"
    priority = 15  # High priority if user configured API key

    def __init__(self, api_key: str = ""):
        self.api_key = api_key or os.environ.get("BRAVE_SEARCH_API_KEY", "").strip()

    def is_available(self) -> bool:
        return bool(self.api_key)

    async def search(
        self,
        query: str,
        max_results: int = 5,
        categories: str = "general",
        time_range: str = "",
    ) -> List[SearchResult]:
        if not self.is_available() or not query.strip():
            return []

        clean_query = query.strip()
        headers = {
            "Accept": "application/json",
            "Accept-Encoding": "gzip",
            "X-Subscription-Token": self.api_key,
        }
        params = {
            "q": clean_query,
            "count": min(max_results, 20),
        }
        if time_range:
            # Brave uses freshness: pd, pw, pm, py
            freshness_map = {"d": "pd", "w": "pw", "m": "pm", "y": "py", "day": "pd", "week": "pw", "month": "pm"}
            if time_range in freshness_map:
                params["freshness"] = freshness_map[time_range]

        endpoint = "https://api.search.brave.com/res/v1/news/search" if categories == "news" else "https://api.search.brave.com/res/v1/web/search"

        try:
            async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT, headers=headers) as client:
                resp = await client.get(endpoint, params=params)
                if resp.status_code != 200:
                    print(f"[BraveSearch] API error: HTTP {resp.status_code}")
                    return []

                data = resp.json()
                raw_items = data.get("results", []) if categories == "news" else data.get("web", {}).get("results", [])
                results: List[SearchResult] = []

                for item in raw_items:
                    url = item.get("url", "")
                    title = item.get("title", "")
                    desc = item.get("description", "")
                    pub_date = item.get("age", "") or item.get("page_age", "")
                    domain = urlparse(url).netloc

                    if url and title and url.startswith("http"):
                        results.append(
                            SearchResult(
                                title=title,
                                url=url,
                                snippet=desc,
                                source_name=domain,
                                publish_date=str(pub_date),
                                provider="Brave_Search",
                            )
                        )
                    if len(results) >= max_results:
                        break

                return results
        except Exception as exc:
            print(f"[BraveSearch] Error: {exc}")
            return []
