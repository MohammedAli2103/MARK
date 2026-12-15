"""
Unified Multi-Tier Search & Web Cache for Mark.
Provides thread-safe in-memory and disk-backed caching with category-specific TTLs:
- News & Current Events: 15 minutes (900s)
- Weather Observations: 15 minutes (900s)
- General Web Search: 1 hour (3600s)
- Documentation & Encyclopedic: 24 hours (86400s)
"""

from datetime import datetime
import hashlib
import json
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from backend.search_providers.base import SearchResult

logger = logging.getLogger("Mark.SearchCache")

CACHE_DIR = Path("data/search_cache").resolve()


class SearchCacheManager:
    """Thread-safe multi-tier cache for search results and scraped pages."""

    def __init__(self, storage_dir: Optional[Path] = None):
        target = storage_dir or CACHE_DIR
        try:
            target.mkdir(parents=True, exist_ok=True)
            self.storage_dir = target
        except Exception:
            self.storage_dir = target
        self._memory_cache: Dict[str, Tuple[float, List[SearchResult], str]] = {}
        self._page_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self._lock = threading.RLock()

    @staticmethod
    def normalize_key(query: str, category: str = "general") -> str:
        clean = " ".join(query.strip().lower().split())
        return f"{category}:{clean}"

    @staticmethod
    def get_ttl_for_category(category: str) -> float:
        cat = category.lower().strip()
        if cat in ("news", "breaking", "weather"):
            return 900.0  # 15 minutes
        if cat in ("documentation", "docs", "wikipedia"):
            return 86400.0  # 24 hours
        return 3600.0  # 1 hour default

    def get(self, query: str, category: str = "general") -> Optional[Tuple[List[SearchResult], str]]:
        """Retrieves cached search results if not expired."""
        key = self.normalize_key(query, category)
        with self._lock:
            if key in self._memory_cache:
                expires_at, results, provider = self._memory_cache[key]
                if time.time() < expires_at:
                    logger.debug(f"[SearchCache] In-memory hit for '{query}' ({len(results)} hits)")
                    return results, provider
                else:
                    del self._memory_cache[key]

        # Check disk cache
        key_hash = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
        disk_file = self.storage_dir / f"search_{key_hash}.json"
        if disk_file.is_file():
            try:
                data = json.loads(disk_file.read_text(encoding="utf-8"))
                if time.time() < data.get("expires_at", 0):
                    results = [
                        SearchResult(
                            title=h.get("title", ""),
                            url=h.get("url", ""),
                            snippet=h.get("snippet", ""),
                            source=h.get("source", "cache"),
                            score=h.get("score", 0.0),
                            published_date=h.get("published_date")
                        )
                        for h in data.get("results", [])
                    ]
                    provider = data.get("provider", "disk_cache")
                    with self._lock:
                        self._memory_cache[key] = (data["expires_at"], results, provider)
                    return results, provider
                else:
                    disk_file.unlink(missing_ok=True)
            except Exception as e:
                logger.debug(f"Error reading disk cache {disk_file}: {e}")

        return None

    def set(
        self,
        query: str,
        results: List[SearchResult],
        provider: str,
        category: str = "general",
    ):
        """Stores search results in memory and on disk."""
        if not results:
            return

        key = self.normalize_key(query, category)
        ttl = self.get_ttl_for_category(category)
        expires_at = time.time() + ttl

        with self._lock:
            self._memory_cache[key] = (expires_at, results, provider)

        # Persist to disk asynchronously
        def _persist():
            try:
                key_hash = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
                disk_file = self.storage_dir / f"search_{key_hash}.json"
                payload = {
                    "query": query,
                    "category": category,
                    "provider": provider,
                    "expires_at": expires_at,
                    "results": [
                        {
                            "title": r.title,
                            "url": r.url,
                            "snippet": r.snippet,
                            "source": r.source,
                            "score": r.score,
                            "published_date": r.published_date,
                        }
                        for r in results
                    ],
                }
                disk_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            except Exception as exc:
                logger.debug(f"Failed to persist search cache: {exc}")

        threading.Thread(target=_persist, daemon=True).start()

    def get_page(self, url: str) -> Optional[Dict[str, Any]]:
        """Retrieves cached scraped page."""
        clean_url = url.split("#")[0].rstrip("/")
        with self._lock:
            if clean_url in self._page_cache:
                expires_at, page_data = self._page_cache[clean_url]
                if time.time() < expires_at:
                    return page_data
                else:
                    del self._page_cache[clean_url]
        return None

    def set_page(self, url: str, page_data: Dict[str, Any], ttl_seconds: float = 3600.0):
        """Stores scraped page in cache."""
        clean_url = url.split("#")[0].rstrip("/")
        expires_at = time.time() + ttl_seconds
        with self._lock:
            self._page_cache[clean_url] = (expires_at, page_data)


# Global singleton search cache
search_cache = SearchCacheManager()
