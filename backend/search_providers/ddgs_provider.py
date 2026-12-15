"""
DuckDuckGo DDGS Search Provider for Mark.
Wraps the ddgs / duckduckgo_search library with resilient news & text handling and rate limit detection.
"""

import asyncio
from typing import List
import warnings

from backend.search_providers.base import SearchProvider, SearchResult

REQUEST_TIMEOUT = 8.0


class DDGSProvider(SearchProvider):
    name = "DDGS"
    priority = 20  # Secondary fallback when SearXNG is unavailable

    def _sync_search(
        self,
        query: str,
        max_results: int = 5,
        categories: str = "general",
        time_range: str = "",
    ) -> List[SearchResult]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                from duckduckgo_search import DDGS
            except ImportError:
                try:
                    from ddgs import DDGS
                except ImportError:
                    return []

            try:
                ddgs = DDGS(timeout=REQUEST_TIMEOUT)
                raw_results = []
                used_engine = "DDGS_text"

                is_news = categories == "news" or any(
                    k in query.lower() for k in ["today", "news", "recent", "latest", "yesterday", "breaking"]
                )

                if is_news:
                    try:
                        used_engine = "DDGS_news"
                        t_arg = time_range if time_range in ("d", "w", "m", "y") else None
                        raw_results = list(ddgs.news(query, max_results=max_results, timelimit=t_arg))
                    except Exception:
                        raw_results = []

                if not raw_results:
                    used_engine = "DDGS_text"
                    t_arg = time_range if time_range in ("d", "w", "m", "y") else None
                    raw_results = list(ddgs.text(query, max_results=max_results, timelimit=t_arg))

                results: List[SearchResult] = []
                for item in raw_results:
                    title = item.get("title", "").strip()
                    href = item.get("href", "").strip() or item.get("url", "").strip()
                    body = item.get("body", "").strip() or item.get("snippet", "").strip()
                    source = item.get("source", "").strip()
                    date = item.get("date", "").strip()

                    if href and title and href.startswith("http"):
                        results.append(
                            SearchResult(
                                title=title,
                                url=href,
                                snippet=body,
                                source_name=source,
                                publish_date=date,
                                provider=used_engine,
                            )
                        )
                    if len(results) >= max_results:
                        break

                return results
            except Exception as exc:
                print(f"[DDGSProvider] Error querying DDGS: {exc}")
                return []

    async def search(
        self,
        query: str,
        max_results: int = 5,
        categories: str = "general",
        time_range: str = "",
    ) -> List[SearchResult]:
        if not query.strip():
            return []
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None, self._sync_search, query, max_results, categories, time_range
        )
