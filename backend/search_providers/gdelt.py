"""
GDELT 2.0 Global News Research Provider for Mark.
Connects to GDELT 2.0 Doc API (Global Database of Events, Language, and Tone).
Zero API keys, comprehensive global news coverage across thousands of languages and outlets.
"""

from datetime import datetime
import re
from typing import List
from urllib.parse import quote_plus, urlparse

import httpx

from backend.search_providers.base import SearchProvider, SearchResult

REQUEST_TIMEOUT = 7.0
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) MarkNewsResearch/2.0"


class GDELTNewsProvider(SearchProvider):
    name = "GDELT_News"
    priority = 25  # High priority specialist for news inquiries

    def _parse_gdelt_date(self, raw_date: str) -> str:
        """Parses GDELT timestamp format YYYYMMDDTHHMMSSZ into YYYY-MM-DD."""
        if not raw_date:
            return ""
        try:
            m = re.match(r"^(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})Z$", raw_date)
            if m:
                return f"{m.group(1)}-{m.group(2)}-{m.group(3)} {m.group(4)}:{m.group(5)} UTC"
            return raw_date[:10]
        except Exception:
            return raw_date

    async def search(
        self,
        query: str,
        max_results: int = 5,
        categories: str = "news",
        time_range: str = "",
    ) -> List[SearchResult]:
        if not query.strip():
            return []

        clean_query = query.strip()
        # Add tone or format filters
        encoded_q = quote_plus(clean_query)
        # Timespan filter: e.g. 24h, 7d, 1m
        timespan = "7d"
        if time_range in ("d", "day", "1d"):
            timespan = "24h"
        elif time_range in ("w", "week", "7d"):
            timespan = "7d"
        elif time_range in ("m", "month", "1m"):
            timespan = "1m"

        endpoint = (
            f"https://api.gdeltproject.org/api/v2/doc/doc"
            f"?query={encoded_q}&mode=artlist&maxrecords={max_results * 2}"
            f"&timespan={timespan}&format=json&sort=DateDesc"
        )

        headers = {"User-Agent": USER_AGENT}

        try:
            async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT, headers=headers) as client:
                resp = await client.get(endpoint)
                if resp.status_code != 200:
                    return []

                data = resp.json()
                articles = data.get("articles", [])
                results: List[SearchResult] = []

                for art in articles:
                    url = art.get("url", "").strip()
                    title = art.get("title", "").strip()
                    raw_date = art.get("seendate", "")
                    domain = art.get("domain", "") or urlparse(url).netloc
                    lang = art.get("language", "English")

                    if url and title and url.startswith("http"):
                        pub_date = self._parse_gdelt_date(raw_date)
                        results.append(
                            SearchResult(
                                title=title,
                                url=url,
                                snippet=f"Reported by {domain} ({lang}) on {pub_date}.",
                                source_name=domain,
                                publish_date=pub_date,
                                provider="GDELT_News",
                                metadata={"seendate": raw_date, "language": lang},
                            )
                        )
                    if len(results) >= max_results:
                        break

                return results
        except Exception as exc:
            # GDELT has occasional SSL handshakes or timeouts under heavy load
            print(f"[GDELTNewsProvider] Notice: {exc}")
            return []
