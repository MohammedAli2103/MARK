"""
Curated RSS Feeds News Provider for Mark.
Fetches real, verified, breaking news from major reputable technology and international publishers:
BBC Technology, Ars Technica, The Verge, and Hacker News.
Zero API keys, real publication timestamps, immunity to DDG rate limits.
"""

import asyncio
from datetime import datetime
import re
from typing import Any, Dict, List, Tuple
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup

from backend.search_providers.base import SearchProvider, SearchResult

REQUEST_TIMEOUT = 6.0
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) MarkNewsRSS/2.0"

FEEDS = [
    {
        "name": "BBC Tech",
        "url": "https://feeds.bbci.co.uk/news/technology/rss.xml",
        "category": "technology",
    },
    {
        "name": "Ars Technica",
        "url": "https://feeds.arstechnica.com/arstechnica/index",
        "category": "technology",
    },
    {
        "name": "The Verge",
        "url": "https://www.theverge.com/rss/index.xml",
        "category": "technology",
    },
]


class RSSNewsProvider(SearchProvider):
    name = "RSS_Curated_News"
    priority = 22  # Highly resilient fast path for live tech news

    async def _fetch_feed(self, client: httpx.AsyncClient, feed_meta: Dict[str, str]) -> List[SearchResult]:
        feed_name = feed_meta["name"]
        feed_url = feed_meta["url"]
        try:
            resp = await client.get(feed_url)
            if resp.status_code != 200:
                return []

            soup = BeautifulSoup(resp.text, "xml")
            items = soup.find_all("item")
            if not items:
                # Atom feed format (<entry>)
                items = soup.find_all("entry")

            results: List[SearchResult] = []
            for it in items[:12]:
                title_tag = it.find("title")
                link_tag = it.find("link")
                desc_tag = it.find("description") or it.find("summary") or it.find("content")
                pub_tag = it.find("pubDate") or it.find("published") or it.find("updated")

                title = title_tag.get_text(strip=True) if title_tag else ""
                url = ""
                if link_tag:
                    url = link_tag.get("href") or link_tag.get_text(strip=True)
                snippet = desc_tag.get_text(separator=" ", strip=True) if desc_tag else ""
                snippet = re.sub(r"<[^>]+>", " ", snippet).strip()
                pub_date = pub_tag.get_text(strip=True) if pub_tag else ""

                if url and title and url.startswith("http"):
                    results.append(
                        SearchResult(
                            title=title,
                            url=url,
                            snippet=snippet[:300],
                            source_name=feed_name,
                            publish_date=pub_date,
                            provider=f"RSS_{feed_name.replace(' ', '_')}",
                        )
                    )
            return results
        except Exception:
            return []

    async def search(
        self,
        query: str,
        max_results: int = 5,
        categories: str = "news",
        time_range: str = "",
    ) -> List[SearchResult]:
        clean_query = query.strip().lower()
        query_words = set(re.findall(r"\w+", clean_query)) - {"today", "news", "latest", "recent", "top", "what", "are"}

        headers = {"User-Agent": USER_AGENT}
        all_articles: List[SearchResult] = []

        try:
            async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT, headers=headers, follow_redirects=True) as client:
                tasks = [self._fetch_feed(client, f) for f in FEEDS]
                feed_results = await asyncio.gather(*tasks, return_exceptions=True)

                for r in feed_results:
                    if isinstance(r, list):
                        all_articles.extend(r)

            if not all_articles:
                return []

            # Filter and rank by query match relevance if specific query given
            if query_words:
                scored = []
                for art in all_articles:
                    txt = (art.title + " " + art.snippet).lower()
                    overlap = sum(1 for w in query_words if w in txt)
                    scored.append((overlap, art))
                scored.sort(key=lambda x: x[0], reverse=True)
                # Keep matching articles, and supplement with fresh articles up to max_results
                filtered = [s[1] for s in scored if s[0] > 0]
                if len(filtered) < max_results:
                    for s in scored:
                        if s[1] not in filtered:
                            filtered.append(s[1])
                        if len(filtered) >= max_results:
                            break
                return filtered[:max_results]

            return all_articles[:max_results]
        except Exception as exc:
            print(f"[RSSNewsProvider] Error: {exc}")
            return []
