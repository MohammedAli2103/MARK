"""
Search Engine Subsystem (Phase 2.1).
Builds on existing backend.search_providers with:
- Parallel multi-query execution
- Configurable provider priorities & fallback
- Bounded retries & strict timeouts
- Duplicate detection & relevance ranking
- Low-quality / spam domain filtering
"""

import asyncio
from dataclasses import dataclass, field
import os
import re
import time
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse

from backend.search_providers.base import SearchProvider, SearchResult
from backend.search_providers.cache import search_cache
from backend.search_providers.manager import search_manager

LOW_VALUE_DOMAINS = {
    "pinterest.com", "pinterest.co.uk", "quora.com", "slideshare.net",
    "scribd.com", "coursehero.com", "chegg.com", "brainly.com",
}

AUTHORITATIVE_BOOST_DOMAINS = {
    "python.org", "docs.python.org", "developer.mozilla.org", "w3.org", "ietf.org",
    "github.com", "arxiv.org", "acm.org", "ieee.org", "rfc-editor.org",
    "fastapi.tiangolo.com", "djangoproject.com", "flask.palletsprojects.com",
    "auth0.com", "oauth.net", "openid.net", "ollama.com", "ai.google.dev",
    "cloudflare.com", "learn.microsoft.com", "st.com", "espressif.com",
    "en.wikipedia.org", "wikipedia.org",
}


@dataclass
class SearchExecutionStats:
    queries_executed: int = 0
    provider_calls: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    retries: int = 0
    providers_used: List[str] = field(default_factory=list)
    latency_sec: float = 0.0


class ResearchSearchEngine:
    """Provider-independent parallel metasearch engine."""

    def __init__(self):
        self.manager = search_manager
        self.timeout_per_provider = float(os.environ.get("SEARCH_PROVIDER_TIMEOUT", "3.0"))
        self.max_retries = int(os.environ.get("SEARCH_MAX_RETRIES", "1"))

    def _get_ordered_providers(self, categories: str, time_range: str) -> List[Tuple[str, SearchProvider, Dict[str, Any]]]:
        """Builds configurable priority-ordered provider list from existing search_manager."""
        priority_env = os.environ.get("SEARCH_PROVIDER_PRIORITY", "").strip()
        custom_order = [p.strip().lower() for p in priority_env.split(",") if p.strip()]

        catalog: Dict[str, Tuple[str, SearchProvider, Dict[str, Any]]] = {}
        if self.manager.searxng.is_available():
            catalog["searxng"] = ("SearXNG", self.manager.searxng, {"categories": categories, "time_range": time_range})
        if self.manager.brave.is_available():
            catalog["brave"] = ("Brave_Search", self.manager.brave, {"categories": categories, "time_range": time_range})
        catalog["ddgs"] = ("DDGS", self.manager.ddgs, {"categories": categories, "time_range": time_range})
        catalog["duckduckgo_html"] = ("DuckDuckGo_HTML", self.manager.ddg_html, {"categories": categories, "time_range": time_range})
        if categories == "news":
            catalog["rss"] = ("RSS_Curated", self.manager.rss, {"categories": "news", "time_range": time_range})
            catalog["gdelt"] = ("GDELT_News", self.manager.gdelt, {"categories": "news", "time_range": time_range})
        else:
            catalog["wikipedia"] = ("Wikipedia_API", self.manager.wikipedia, {"categories": categories, "time_range": ""})

        if custom_order:
            ordered = []
            seen = set()
            for key in custom_order:
                if key in catalog and key not in seen:
                    ordered.append(catalog[key])
                    seen.add(key)
            for key, item in catalog.items():
                if key not in seen:
                    ordered.append(item)
            return ordered

        default_order = ["searxng", "brave", "rss", "gdelt", "ddgs", "duckduckgo_html", "wikipedia"]
        return [catalog[k] for k in default_order if k in catalog]

    @staticmethod
    def _score_relevance(result: SearchResult, query: str) -> float:
        terms = [t for t in re.split(r"\W+", query.lower()) if len(t) > 2]
        haystack = f"{result.title} {result.snippet}".lower()
        score = 0.0
        for t in terms:
            if t in haystack:
                score += 1.5
            if t in result.title.lower():
                score += 1.0
        domain = (urlparse(result.url).netloc or "").lower().removeprefix("www.")
        if any(domain == d or domain.endswith("." + d) for d in AUTHORITATIVE_BOOST_DOMAINS):
            score += 3.0
        if result.publish_date:
            score += 0.5
        return round(score, 3)

    @staticmethod
    def _is_filtered_out(url: str) -> bool:
        try:
            domain = (urlparse(url).netloc or "").lower().removeprefix("www.")
            if not domain:
                return True
            if any(domain == bad or domain.endswith("." + bad) for bad in LOW_VALUE_DOMAINS):
                return True
            return False
        except Exception:
            return True

    async def search_single(
        self,
        query: str,
        max_results: int = 5,
        categories: str = "general",
        time_range: str = "",
        bypass_cache: bool = False,
    ) -> Tuple[List[SearchResult], str, bool, int]:
        """Executes single query with cache, provider fallback, and bounded retries."""
        clean_q = query.strip()
        if not clean_q:
            return [], "", False, 0

        if not bypass_cache:
            cached = search_cache.get(clean_q, f"{categories}:{time_range}" if time_range else categories)
            if cached:
                hits, prov = cached
                return hits[:max_results], f"cache({prov})", True, 0

        providers = self._get_ordered_providers(categories, time_range)
        retries_used = 0
        for label, prov, kwargs in providers:
            for attempt in range(self.max_retries + 1):
                try:
                    hits = await asyncio.wait_for(
                        prov.search(clean_q, max_results=max_results + 3, **kwargs),
                        timeout=self.timeout_per_provider,
                    )
                    if hits:
                        filtered = [
                            h for h in hits
                            if self.manager.is_valid_result_url(h.url) and not self._is_filtered_out(h.url)
                        ]
                        for h in filtered:
                            h.score = self._score_relevance(h, clean_q)
                        filtered.sort(key=lambda x: x.score, reverse=True)
                        deduped = self.manager.deduplicate_results(filtered, max_results=max_results)
                        if deduped:
                            cat_key = f"{categories}:{time_range}" if time_range else categories
                            search_cache.set(clean_q, deduped, label, cat_key)
                            return deduped, label, False, retries_used
                    break
                except Exception:
                    if attempt < self.max_retries:
                        retries_used += 1
                        await asyncio.sleep(0.15)
        return [], "", False, retries_used

    async def search_parallel(
        self,
        queries: List[str],
        max_results_per_query: int = 4,
        max_total_results: int = 8,
        categories: str = "general",
        time_range: str = "",
        bypass_cache: bool = False,
    ) -> Tuple[List[SearchResult], SearchExecutionStats]:
        """Runs decomposed queries concurrently, deduplicates, and ranks globally."""
        t0 = time.perf_counter()
        clean_queries = []
        seen_q: Set[str] = set()
        for q in queries:
            nq = " ".join(q.strip().split())
            if nq and nq.lower() not in seen_q:
                seen_q.add(nq.lower())
                clean_queries.append(nq)

        stats = SearchExecutionStats(queries_executed=len(clean_queries))
        if not clean_queries:
            return [], stats

        tasks = [
            self.search_single(
                q,
                max_results=max_results_per_query,
                categories=categories,
                time_range=time_range,
                bypass_cache=bypass_cache,
            )
            for q in clean_queries
        ]
        outcomes = await asyncio.gather(*tasks, return_exceptions=True)

        merged: List[SearchResult] = []
        seen_urls: Set[str] = set()
        seen_titles: Set[str] = set()

        for q, out in zip(clean_queries, outcomes):
            if isinstance(out, Exception):
                continue
            hits, prov, was_cached, retries = out
            stats.retries += retries
            if was_cached:
                stats.cache_hits += 1
            else:
                stats.cache_misses += 1
                stats.provider_calls += 1
            if prov and prov not in stats.providers_used:
                stats.providers_used.append(prov)

            for h in hits:
                canon_url = h.url.split("#")[0].rstrip("/")
                norm_title = re.sub(r"\W+", " ", (h.title or "").lower()).strip()
                if canon_url in seen_urls:
                    continue
                if norm_title and len(norm_title) > 15 and norm_title in seen_titles:
                    continue
                seen_urls.add(canon_url)
                if norm_title:
                    seen_titles.add(norm_title)
                h.score = self._score_relevance(h, " ".join(clean_queries))
                merged.append(h)

        merged.sort(key=lambda x: x.score, reverse=True)
        final_hits = self.manager.deduplicate_results(merged, max_results=max_total_results, max_per_domain=2)
        stats.latency_sec = round(time.perf_counter() - t0, 4)
        return final_hits, stats


research_search_engine = ResearchSearchEngine()
