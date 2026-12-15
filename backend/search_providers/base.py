"""
Search Provider Interfaces and Data Models for Mark.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str = ""
    content: str = ""
    source_name: str = ""
    publish_date: str = ""
    provider: str = ""
    score: float = 0.0
    is_structured: bool = False
    scrape_status: str = "pending"
    tokens: int = 0
    truncated: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not self.source_name and self.url:
            try:
                self.source_name = urlparse(self.url).netloc
            except Exception:
                self.source_name = "Web Source"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "title": self.title,
            "url": self.url,
            "snippet": self.snippet,
            "content": self.content,
            "source_name": self.source_name,
            "publish_date": self.publish_date,
            "provider": self.provider,
            "score": self.score,
            "is_structured": self.is_structured,
            "scrape_status": self.scrape_status,
            "tokens": self.tokens,
            "truncated": self.truncated,
            "metadata": self.metadata,
        }


class SearchProvider(ABC):
    """Abstract base class for all search providers in Mark."""

    name: str = "base"
    priority: int = 100  # Lower number = higher priority

    @abstractmethod
    async def search(
        self,
        query: str,
        max_results: int = 5,
        categories: str = "general",
        time_range: str = "",
    ) -> List[SearchResult]:
        """Performs search and returns standardized SearchResult objects."""
        pass

    def is_available(self) -> bool:
        """Returns True if the provider is currently configured and operational."""
        return True
