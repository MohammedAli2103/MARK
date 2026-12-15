"""
Image Search Integration for Mark.
Uses DuckDuckGo image search (HTML scraping) to find relevant images.
No API keys required. Returns verified image URLs with source attribution.
"""

import os
import re
from typing import Any, Dict, List, Optional
from urllib.parse import quote_plus, unquote, urlparse, parse_qs

import httpx
from bs4 import BeautifulSoup

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
REQUEST_TIMEOUT = 12.0


async def _search_searxng_images(
    client: httpx.AsyncClient,
    query: str,
    max_results: int,
) -> List[Dict[str, Any]]:
    """Queries SearXNG images category JSON API if available."""
    searxng_url = os.environ.get("SEARXNG_URL", "http://127.0.0.1:8080").rstrip("/")
    if os.environ.get("DISABLE_SEARXNG", "").lower() in ("1", "true", "yes"):
        return []
    try:
        resp = await client.get(
            f"{searxng_url}/search",
            params={"q": query, "categories": "images", "format": "json"},
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
            timeout=5.0,
        )
        if resp.status_code == 200:
            data = resp.json()
            results = []
            for item in data.get("results", []):
                img_url = item.get("img_src") or item.get("thumbnail_src") or item.get("url")
                if _is_valid_image_url(img_url):
                    results.append({
                        "image_url": img_url,
                        "thumbnail_url": item.get("thumbnail_src") or img_url,
                        "source_url": item.get("url", ""),
                        "title": item.get("title", query).strip(),
                        "source_name": item.get("engine", "SearXNG"),
                        "width": item.get("width", 0),
                        "height": item.get("height", 0),
                    })
                    if len(results) >= max_results:
                        break
            if results:
                return results
    except Exception:
        pass
    return []


def _extract_ddg_image_url(raw_url: str) -> str:
    """Extracts the actual image URL from DuckDuckGo proxy URLs."""
    if not raw_url:
        return ""
    if "uddg=" in raw_url:
        parsed = parse_qs(urlparse(raw_url).query)
        if "uddg" in parsed and parsed["uddg"]:
            return unquote(parsed["uddg"][0])
    return raw_url


def _is_valid_image_url(url: str) -> bool:
    """Validates that a URL looks like a real image URL."""
    if not url or len(url) < 10:
        return False
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return False
    # Reject localhost, placeholder, and common ad domains
    blocked_hosts = {"127.0.0.1", "localhost", "placeholder.com", "via.placeholder.com"}
    if parsed.hostname and parsed.hostname in blocked_hosts:
        return False
    return True


async def search_images_async(
    query: str,
    max_results: int = 4,
) -> List[Dict[str, Any]]:
    """
    Searches DuckDuckGo for images matching the query.
    Returns list of dicts with keys: image_url, thumbnail_url, source_url, title, source_name.
    """
    if not query or not query.strip():
        return []

    results: List[Dict[str, Any]] = []
    encoded_query = quote_plus(query.strip())

    try:
        async with httpx.AsyncClient(
            timeout=REQUEST_TIMEOUT,
            headers={"User-Agent": USER_AGENT},
            follow_redirects=True,
        ) as client:
            # 1. Try SearXNG Image Search if configured
            searxng_hits = await _search_searxng_images(client, query, max_results)
            if searxng_hits:
                return searxng_hits

            # 2. DuckDuckGo Image Search
            # First, get the vqd token needed for DDG image API
            resp = await client.get(f"https://duckduckgo.com/?q={encoded_query}")
            if resp.status_code != 200:
                return []

            # Extract vqd token from the page
            vqd_match = re.search(r'vqd="([^"]+)"', resp.text)
            if not vqd_match:
                vqd_match = re.search(r"vqd=([^&]+)", resp.text)
            if not vqd_match:
                # Fallback: try the JSON API endpoint directly
                return await _fallback_image_search(client, query, max_results)

            vqd = vqd_match.group(1)

            # Use DDG image API
            api_url = (
                f"https://duckduckgo.com/i.js"
                f"?l=us-en&o=json&q={encoded_query}&vqd={vqd}"
                f"&f=,,,,,&p=1"
            )

            api_resp = await client.get(
                api_url,
                headers={
                    "User-Agent": USER_AGENT,
                    "Referer": "https://duckduckgo.com/",
                    "Accept": "application/json",
                },
            )

            if api_resp.status_code != 200:
                return await _fallback_image_search(client, query, max_results)

            data = api_resp.json()
            raw_results = data.get("results", [])

            for item in raw_results[:max_results * 2]:  # Fetch extra for filtering
                img_url = item.get("image", "")
                thumb_url = item.get("thumbnail", "")
                source_url = item.get("url", "")
                title = item.get("title", "").strip()
                source_name = item.get("source", "").strip()
                width = item.get("width", 0)
                height = item.get("height", 0)

                if not _is_valid_image_url(img_url):
                    continue

                # Skip very small images (likely icons/ads)
                if width and height and (width < 100 or height < 100):
                    continue

                results.append({
                    "image_url": img_url,
                    "thumbnail_url": thumb_url or img_url,
                    "source_url": source_url,
                    "title": title,
                    "source_name": source_name,
                    "width": width,
                    "height": height,
                })

                if len(results) >= max_results:
                    break

    except Exception as e:
        print(f"[ImageSearch] Error searching for '{query}': {e}")

    return results


async def _fallback_image_search(
    client: httpx.AsyncClient,
    query: str,
    max_results: int,
) -> List[Dict[str, Any]]:
    """Fallback HTML scraping approach for image search."""
    results: List[Dict[str, Any]] = []
    encoded_query = quote_plus(query.strip())

    try:
        resp = await client.get(
            f"https://lite.duckduckgo.com/lite/?q={encoded_query}+images",
            headers={"User-Agent": USER_AGENT},
        )
        if resp.status_code == 200:
            soup = BeautifulSoup(resp.text, "html.parser")
            for img in soup.find_all("img", src=True)[:max_results]:
                src = img.get("src", "")
                if _is_valid_image_url(src) and "duckduckgo" not in src:
                    results.append({
                        "image_url": src,
                        "thumbnail_url": src,
                        "source_url": "",
                        "title": img.get("alt", ""),
                        "source_name": urlparse(src).hostname or "",
                        "width": 0,
                        "height": 0,
                    })
    except Exception as e:
        print(f"[ImageSearch] Fallback search error: {e}")

    return results


def search_images_sync(
    query: str,
    max_results: int = 4,
) -> List[Dict[str, Any]]:
    """Synchronous wrapper for async image search."""
    import asyncio

    try:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as pool:
                future = pool.submit(
                    asyncio.run,
                    search_images_async(query, max_results)
                )
                return future.result(timeout=15)
        else:
            return asyncio.run(search_images_async(query, max_results))
    except Exception as e:
        print(f"[ImageSearch] Sync search error: {e}")
        return []


# ---------------------------------------------------------------------------
# LLM Image Intent Detection
# ---------------------------------------------------------------------------

# Patterns that indicate the LLM wants to include images
IMAGE_INTENT_PATTERNS = [
    re.compile(r"\[IMAGE_SEARCH:\s*(.+?)\]", re.IGNORECASE),
    re.compile(r"\[SEARCH_IMAGE:\s*(.+?)\]", re.IGNORECASE),
    re.compile(r"\[IMG:\s*(.+?)\]", re.IGNORECASE),
]


def detect_and_replace_image_markers(
    text: str,
    max_images_per_marker: int = 3,
) -> tuple[str, List[Dict[str, Any]]]:
    """
    Scans LLM output for image search markers like [IMAGE_SEARCH: query].
    Replaces them with actual image results in Markdown format.
    Returns (processed_text, all_image_results).
    """
    all_images: List[Dict[str, Any]] = []

    for pattern in IMAGE_INTENT_PATTERNS:
        matches = list(pattern.finditer(text))
        for match in matches:
            query = match.group(1).strip()
            if not query:
                continue

            try:
                images = search_images_sync(query, max_results=max_images_per_marker)
            except Exception as e:
                print(f"[ImageSearch] Failed to search for '{query}': {e}")
                images = []

            if images:
                all_images.extend(images)
                # Build Markdown image gallery
                img_md_parts = []
                for img in images:
                    source_text = img.get("source_name", "") or urlparse(img["image_url"]).hostname or "source"
                    source_link = img.get("source_url", img["image_url"])
                    title = img.get("title", query)
                    img_md_parts.append(
                        f'<div class="image-result">'
                        f'<a href="{source_link}" target="_blank" rel="noopener noreferrer">'
                        f'<img src="{img["image_url"]}" alt="{title}" loading="lazy" '
                        f'onerror="this.parentElement.parentElement.style.display=\'none\'">'
                        f'</a>'
                        f'<a href="{source_link}" target="_blank" rel="noopener noreferrer" class="image-source">'
                        f'📷 {source_text}</a>'
                        f'</div>'
                    )
                gallery_html = f'<div class="image-grid">{"".join(img_md_parts)}</div>'
                text = text.replace(match.group(0), gallery_html)
            else:
                # Remove the marker if no images found
                text = text.replace(match.group(0), "")

    return text, all_images
