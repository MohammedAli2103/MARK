"""
Live Web Search Integration Module for Mark.
Provides asynchronous and synchronous multi-source web search, structured source integrations
(Open-Meteo Weather API), multi-round research loops, and resilient provider fallbacks.
Backbone powered by MultiProviderSearchManager (SearXNG -> DDGS -> DDG HTML -> Wikipedia -> GDELT / RSS).
"""

import asyncio
from datetime import datetime
import re
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlparse
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", message=".*renamed to.*")

import httpx
from bs4 import BeautifulSoup

from backend.search_providers import manager as search_mgr_mod
from backend.search_providers.manager import search_manager
from backend.specialized.weather import weather_service, WMO_WEATHER_CODES
from backend.research_pipeline import execute_research

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
REQUEST_TIMEOUT = 10.0

# Global test hook to force primary provider failure
FORCE_PRIMARY_SEARCH_FAILURE = False


def _clean_ddg_url(raw_url: str) -> str:
    """Extracts and decodes the target URL from DuckDuckGo wrapper links."""
    if not raw_url:
        return ""
    if "uddg=" in raw_url:
        parsed = parse_qs(urlparse(raw_url).query)
        if "uddg" in parsed and parsed["uddg"]:
            return unquote(parsed["uddg"][0])
    return raw_url


# ---------------------------------------------------------------------------
# Structured Source: Open-Meteo Live Weather & Forecast
# ---------------------------------------------------------------------------

async def fetch_weather_open_meteo(city_name: str) -> Optional[Dict[str, Any]]:
    """Fetches verified real-time weather and forecast data from Open-Meteo API."""
    return await weather_service.fetch_weather(city_name)


# ---------------------------------------------------------------------------
# Core Multi-Provider Search
# ---------------------------------------------------------------------------

async def search_web(
    query: str,
    max_results: int = 3,
    search_type: str = "auto",
) -> List[Dict[str, str]]:
    """
    Searches the web via MultiProviderSearchManager (SearXNG -> DDGS -> DDG HTML -> Wikipedia).
    Logs which provider answered for observability.
    """
    # Sync global test flag if modified
    search_mgr_mod.FORCE_PRIMARY_SEARCH_FAILURE = FORCE_PRIMARY_SEARCH_FAILURE

    clean_query = query.strip()
    if not clean_query:
        return []

    category = "news" if search_type == "news" else "general"
    results, provider = await search_manager.search(clean_query, max_results=max_results, categories=category)
    if not results:
        return []

    return [
        {
            "title": r.title,
            "url": r.url,
            "snippet": r.snippet,
            "source_name": r.source_name,
            "publish_date": r.publish_date,
            "provider": r.provider,
        }
        for r in results
    ]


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


def search_web_sync(
    query: str,
    max_results: int = 3,
    search_type: str = "auto",
) -> List[Dict[str, str]]:
    """Synchronous wrapper for search_web."""
    return _run_coroutine_sync(search_web(query, max_results=max_results, search_type=search_type))


# ---------------------------------------------------------------------------
# End-to-End Multi-Query Research Pipeline
# ---------------------------------------------------------------------------

async def execute_web_pipeline(
    query: str,
    max_results: int = 3,
    max_tokens_per_url: int = 2000,
    search_type: str = "auto",
    progress_callback: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """Executes end-to-end web research using the unified research pipeline."""
    search_mgr_mod.FORCE_PRIMARY_SEARCH_FAILURE = FORCE_PRIMARY_SEARCH_FAILURE
    results, _ = await execute_research(
        query=query,
        user_prompt=query,
        max_results=max_results,
        search_type=search_type,
        progress_callback=progress_callback,
    )
    return results


def execute_web_pipeline_sync(
    query: str,
    max_results: int = 3,
    max_tokens_per_url: int = 2000,
    search_type: str = "auto",
    progress_callback: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """Synchronous wrapper for execute_web_pipeline."""
    return _run_coroutine_sync(
        execute_web_pipeline(
            query,
            max_results=max_results,
            max_tokens_per_url=max_tokens_per_url,
            search_type=search_type,
            progress_callback=progress_callback,
        )
    )
