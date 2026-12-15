"""
SearXNG Metasearch Engine Provider for Mark.
Connects to local or remote SearXNG instances using the native JSON API.
Configurable via SEARXNG_URL environment variable (default: http://127.0.0.1:8080).
Supports web, news, science, and it categories, time ranges, and provider engine tracking.
"""

import os
import time
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import httpx

from backend.search_providers.base import SearchProvider, SearchResult

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36 (Mark-Assistant/2.0)"
)
DEFAULT_TIMEOUT = 8.0


class SearXNGProvider(SearchProvider):
    name = "SearXNG"
    priority = 10  # Primary engine when active

    def __init__(self, base_url: Optional[str] = None):
        self.base_url = (base_url or os.environ.get("SEARXNG_URL", "http://127.0.0.1:8080")).rstrip("/")
        self._is_healthy: Optional[bool] = None
        self._last_failure_time: float = 0.0
        self._cooldown_seconds: float = 60.0

    def is_available(self) -> bool:
        # If explicitly disabled in env
        if os.environ.get("DISABLE_SEARXNG", "").lower() in ("1", "true", "yes"):
            return False
        if not self.base_url:
            return False
        # If marked unhealthy or failed within cooldown period, skip to avoid blocking timeout
        if (self._is_healthy is False or self._last_failure_time > 0) and (time.time() - self._last_failure_time < self._cooldown_seconds):
            return False
        return True

    async def check_health(self) -> bool:
        """Probes SearXNG config or health endpoint to verify JSON search availability."""
        if not self.base_url:
            return False
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                resp = await client.get(f"{self.base_url}/config")
                if resp.status_code == 200:
                    self._is_healthy = True
                    return True
        except Exception:
            pass
        self._is_healthy = False
        return False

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
        params: Dict[str, Any] = {
            "q": clean_query,
            "format": "json",
            "categories": categories,
        }
        if time_range:
            # SearXNG supports: day, week, month, year
            params["time_range"] = time_range

        headers = {
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
        }

        try:
            async with httpx.AsyncClient(timeout=DEFAULT_TIMEOUT, headers=headers, follow_redirects=True) as client:
                search_url = f"{self.base_url}/search"
                resp = await client.get(search_url, params=params)

                if resp.status_code != 200:
                    print(f"[SearXNG] HTTP {resp.status_code} from {self.base_url} (JSON may be disabled or rate-limited)")
                    return []

                data = resp.json()
                raw_results = data.get("results", [])
                results: List[SearchResult] = []

                for item in raw_results:
                    url = item.get("url", "").strip()
                    title = item.get("title", "").strip()
                    content = item.get("content", "").strip()
                    engine = item.get("engine", "searxng")
                    score = float(item.get("score", 1.0))
                    pub_date = item.get("publishedDate") or ""

                    # Validate URL before admitting
                    if not url or not url.startswith("http"):
                        continue
                    # Exclude loopback or local targets
                    domain = urlparse(url).netloc.lower()
                    if domain in ("localhost", "127.0.0.1", ""):
                        continue

                    res = SearchResult(
                        title=title,
                        url=url,
                        snippet=content,
                        source_name=domain,
                        publish_date=str(pub_date),
                        provider=f"SearXNG_{engine}",
                        score=score,
                        metadata={"engines": item.get("engines", [engine]), "category": item.get("category", "")},
                    )
                    results.append(res)
                    if len(results) >= max_results:
                        break

                if results:
                    self._is_healthy = True
                return results
        except Exception as exc:
            self._is_healthy = False
            self._last_failure_time = time.time()
            print(f"[SearXNG] Search error on {self.base_url}: {exc} (activating {int(self._cooldown_seconds)}s circuit-breaker cooldown)")
            return []
