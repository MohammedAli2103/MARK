"""
Multi-Provider Search Manager for Mark.
Orchestrates primary (SearXNG), secondary (DDGS, DDG HTML), specialist (GDELT, RSS News),
and optional (Brave, Wikipedia) search engines with caching, deduplication, and resilient fallback.
"""

import asyncio
from datetime import datetime, timedelta
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from backend.search_providers.base import SearchProvider, SearchResult
from backend.search_providers.cache import search_cache
from backend.search_providers.searxng import SearXNGProvider
from backend.search_providers.ddgs_provider import DDGSProvider
from backend.search_providers.ddg_html import DDGHTMLProvider
from backend.search_providers.wikipedia import WikipediaProvider
from backend.search_providers.brave import BraveSearchProvider
from backend.search_providers.gdelt import GDELTNewsProvider
from backend.search_providers.rss_news import RSSNewsProvider

# Global test hook for Test H (Provider failure testing)
FORCE_PRIMARY_SEARCH_FAILURE = False


class SearchCacheEntry:
    def __init__(self, results: List[SearchResult], ttl_seconds: float = 900.0):
        self.results = results
        self.expires_at = time.time() + ttl_seconds

    def is_expired(self) -> bool:
        return time.time() > self.expires_at


class MultiProviderSearchManager:
    """
    Unified metasearch orchestrator for Mark.
    Executes tiered searches with deterministic failover and transparent telemetry.
    """

    def __init__(self):
        self.searxng = SearXNGProvider()
        self.brave = BraveSearchProvider()
        self.ddgs = DDGSProvider()
        self.ddg_html = DDGHTMLProvider()
        self.gdelt = GDELTNewsProvider()
        self.rss = RSSNewsProvider()
        self.wikipedia = WikipediaProvider()

        self._cache: Dict[str, SearchCacheEntry] = {}
        self._cache_lock = asyncio.Lock()

    def _get_cache_key(self, query: str, categories: str, time_range: str) -> str:
        return f"{categories}:{time_range}:{query.strip().lower()}"

    def is_valid_result_url(self, url: str) -> bool:
        """Validates that a URL is a genuine, accessible web URL."""
        if not url or not url.startswith(("http://", "https://")):
            return False
        try:
            parsed = urlparse(url)
            host = (parsed.hostname or "").lower()
            if not host:
                return False
            # Block loopback, private IP ranges, placeholder, and invalid domains
            blocked = {
                "localhost", "127.0.0.1", "0.0.0.0", "::1",
                "example.com", "example.org", "test.com",
            }
            if host in blocked:
                return False
            if host.endswith(".local") or host.endswith(".internal"):
                return False
            return True
        except Exception:
            return False

    def deduplicate_results(
        self,
        results: List[SearchResult],
        max_results: int = 5,
        max_per_domain: int = 2,
    ) -> List[SearchResult]:
        """Deduplicates results by canonical URL and balances domain diversity."""
        seen_urls = set()
        domain_counts: Dict[str, int] = {}
        deduped: List[SearchResult] = []

        for r in results:
            clean_url = r.url.split("#")[0].rstrip("/")
            if clean_url in seen_urls:
                continue
            if not self.is_valid_result_url(clean_url):
                continue

            domain = urlparse(clean_url).netloc.lower()
            if domain_counts.get(domain, 0) >= max_per_domain:
                continue

            seen_urls.add(clean_url)
            domain_counts[domain] = domain_counts.get(domain, 0) + 1
            deduped.append(r)

            if len(deduped) >= max_results:
                break

        return deduped

    async def search(
        self,
        query: str,
        max_results: int = 5,
        categories: str = "general",
        time_range: str = "",
        bypass_cache: bool = False,
    ) -> Tuple[List[SearchResult], str]:
        """
        Executes multi-provider search with fallback cascade.
        Returns (results, successful_provider_name).
        """
        clean_query = query.strip()
        if not clean_query:
            return [], ""

        # 1. Check multi-tier search cache
        if not bypass_cache:
            cached_hits = search_cache.get(clean_query, categories)
            if cached_hits:
                hits, prov = cached_hits
                print(f"[SearchManager] Multi-tier cache hit for: '{clean_query}' ({len(hits)} hits, prov={prov})")
                return hits, "cache"

        cache_key = self._get_cache_key(clean_query, categories, time_range)
        if not bypass_cache and cache_key in self._cache:
            entry = self._cache[cache_key]
            if not entry.is_expired():
                print(f"[SearchManager] Memory cache hit for: '{clean_query}' ({len(entry.results)} hits)")
                return entry.results, "cache"

        # Determine if news category applies
        is_news_query = (
            categories == "news"
            or any(w in clean_query.lower() for w in ["today", "latest news", "breaking", "headline", "yesterday"])
        )

        # Build prioritized provider sequence
        providers: List[Tuple[str, SearchProvider, Dict[str, Any]]] = []

        # Tier 1: Primary SearXNG
        if not FORCE_PRIMARY_SEARCH_FAILURE and self.searxng.is_available():
            cat = "news" if is_news_query else categories
            providers.append(("SearXNG", self.searxng, {"categories": cat, "time_range": time_range}))

        # Tier 2: Specialized News if news query
        if is_news_query:
            providers.append(("RSS_Curated", self.rss, {"categories": "news", "time_range": time_range}))
            providers.append(("GDELT_News", self.gdelt, {"categories": "news", "time_range": time_range}))

        # Tier 3: Brave Search (if configured by user)
        if self.brave.is_available():
            cat = "news" if is_news_query else categories
            providers.append(("Brave_Search", self.brave, {"categories": cat, "time_range": time_range}))

        # Tier 4: DDGS (library)
        providers.append(("DDGS", self.ddgs, {"categories": "news" if is_news_query else categories, "time_range": time_range}))

        # Tier 5: DuckDuckGo direct HTML scraper
        providers.append(("DuckDuckGo_HTML", self.ddg_html, {"categories": categories, "time_range": time_range}))

        # Tier 6: Wikipedia API (for conceptual/encyclopedic queries)
        if not is_news_query:
            providers.append(("Wikipedia_API", self.wikipedia, {"categories": categories, "time_range": ""}))

        # Execute providers with strict 2.5s timeout per provider
        for prov_label, prov, kwargs in providers:
            try:
                hits = await asyncio.wait_for(
                    prov.search(clean_query, max_results=max_results + 3, **kwargs),
                    timeout=2.5
                )
                if hits:
                    clean_hits = self.deduplicate_results(hits, max_results=max_results)
                    if clean_hits:
                        print(f"[SearchManager] Answered by tier: {prov_label} ({len(clean_hits)} hits for '{clean_query}')")
                        self._cache[cache_key] = SearchCacheEntry(clean_hits)
                        search_cache.set(clean_query, clean_hits, prov_label, categories)
                        return clean_hits, prov_label
            except Exception as prov_err:
                print(f"[SearchManager] Provider {prov_label} failed or timed out: {prov_err}; attempting fallback...")

        print(f"[SearchManager] All configured search providers failed or returned 0 results for: '{clean_query}'")
        return [], ""


# Global singleton instance
search_manager = MultiProviderSearchManager()
