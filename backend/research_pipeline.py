"""
Unified Research and Grounding Pipeline for Mark.
Coordinates intent routing, multi-provider search (SearXNG / DDGS / GDELT / RSS / Wikipedia),
Trafilatura article extraction, technical documentation resolution, and factual verification.
"""

import asyncio
from datetime import datetime
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from backend.search_providers.manager import search_manager
from backend.search_providers.base import SearchResult
from backend.specialized.weather import weather_service
from backend.specialized.technical_docs import technical_docs_resolver
from backend.verification.fact_checker import fact_checker, EvidenceStatus
from backend.verification.math_verifier import math_verifier
from backend.web_scraper import scrape_multiple_urls, MAX_SCRAPED_TOKENS_PER_URL


async def execute_research(
    query: str,
    user_prompt: str = "",
    max_results: int = 3,
    search_type: str = "auto",
    time_range: str = "",
    progress_callback: Optional[Callable[[str, str], None]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Executes end-to-end multi-source research:
    1. Checks if structured weather or technical documentation applies.
    2. Queries multi-provider search manager (SearXNG -> DDGS -> etc. / GDELT / RSS).
    3. Reads and extracts accessible web pages with Trafilatura.
    4. Evaluates source independence and cross-claim corroboration.
    5. Returns (grounded_sources_list, research_metadata).
    """
    effective_prompt = user_prompt or query
    clean_query = query.strip()
    if not clean_query:
        return [], {}

    metadata = {
        "query": clean_query,
        "search_type": search_type,
        "provider": "",
        "is_structured": False,
        "fact_check_status": EvidenceStatus.UNVERIFIED.value,
    }

    # Step A: Check for weather request
    weather_match = re.search(
        r"(?i)\b(?:weather(?:\s+in|\s+for)?|temperature(?:\s+in)?)\s+([a-zA-Z\s]+)",
        clean_query,
    )
    if clean_query.lower().startswith("weather:") or weather_match:
        city = (
            clean_query.split(":", 1)[1].strip()
            if clean_query.lower().startswith("weather:")
            else weather_match.group(1).strip()
        )
        if progress_callback:
            progress_callback("searching_web", f"Querying Open-Meteo live weather data for {city}…")

        print(f"[ResearchPipeline] Routing to Open-Meteo weather service for: '{city}'")
        w_res = await weather_service.fetch_weather(city)
        if w_res:
            metadata["is_structured"] = True
            metadata["provider"] = "Open-Meteo"
            metadata["fact_check_status"] = EvidenceStatus.VERIFIED_AUTHORITATIVE.value
            return [w_res], metadata

    # Step B: Check for technical MCU/hardware documentation request
    mcu_spec = technical_docs_resolver.detect_hardware_mcu(effective_prompt)
    if mcu_spec:
        print(f"[ResearchPipeline] Detected authoritative MCU target: {mcu_spec.canonical_name}")
        # Optimize query for official documentation
        opt_query, domain_filter = technical_docs_resolver.construct_authoritative_query(clean_query)
        clean_query = opt_query

    # Step C: Multi-Provider Search
    if progress_callback:
        progress_callback("searching_web", f"Searching verified providers for “{clean_query}”…")

    category = "news" if search_type == "news" or any(w in clean_query.lower() for w in ["news", "latest", "breaking", "today", "yesterday"]) else "general"

    search_hits, provider_used = await search_manager.search(
        clean_query,
        max_results=max_results + 2,
        categories=category,
        time_range=time_range,
    )

    metadata["provider"] = provider_used
    if not search_hits:
        print(f"[ResearchPipeline] Zero search hits returned for '{clean_query}' across all providers.")
        return [], metadata

    # Step D: Concurrently Read and Extract Web Pages via Trafilatura
    if progress_callback:
        progress_callback("reading_sources", f"Reading and analyzing {min(len(search_hits), max_results)} web sources…")

    target_hits = search_hits[:max_results]
    urls_to_scrape = [h.url for h in target_hits]

    scraped_items = await scrape_multiple_urls(
        urls_to_scrape,
        max_concurrency=3,
        max_tokens=MAX_SCRAPED_TOKENS_PER_URL,
        query=clean_query,
    )

    scraped_by_url = {s["url"]: s for s in scraped_items}
    combined_results: List[Dict[str, Any]] = []

    for hit in target_hits:
        u = hit.url
        scraped = scraped_by_url.get(u, {})
        content = scraped.get("text", "").strip() or hit.snippet
        src_name = scraped.get("source_name") or hit.source_name or urlparse(u).netloc
        pub_date = scraped.get("publish_date") or hit.publish_date or ""
        scrape_status = scraped.get("scrape_status", "ok" if content else "failed")

        combined_results.append({
            "title": scraped.get("title") or hit.title,
            "url": u,
            "snippet": hit.snippet,
            "content": content,
            "source_name": src_name,
            "publish_date": pub_date,
            "scrape_status": scrape_status,
            "tokens": scraped.get("tokens", len(content) // 4),
            "truncated": scraped.get("truncated", False),
            "scraped_successfully": scraped.get("success", bool(content)),
            "provider": hit.provider or provider_used,
        })

    # Step E: Verify claim grounding & check source independence
    if progress_callback:
        progress_callback("verifying_claims", "Cross-checking claims and verifying factual grounding…")

    fact_check = fact_checker.verify_response_grounding("", combined_results, user_prompt=effective_prompt)
    metadata["fact_check_status"] = fact_check.overall_status.value
    metadata["verified_sources_count"] = len(combined_results)

    print(f"[ResearchPipeline] Research complete for '{clean_query}': {len(combined_results)} sources grounded via {provider_used}.")
    return combined_results, metadata


def _run_coroutine_sync(coro):
    """Safely runs an async coroutine from synchronous contexts."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result()
    return asyncio.run(coro)


def execute_research_sync(
    query: str,
    user_prompt: str = "",
    max_results: int = 3,
    search_type: str = "auto",
    time_range: str = "",
    progress_callback: Optional[Callable[[str, str], None]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Synchronous wrapper for execute_research."""
    return _run_coroutine_sync(
        execute_research(
            query=query,
            user_prompt=user_prompt,
            max_results=max_results,
            search_type=search_type,
            time_range=time_range,
            progress_callback=progress_callback,
        )
    )
