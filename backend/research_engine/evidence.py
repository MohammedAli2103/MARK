"""
Evidence Manager Subsystem (Phase 2.4).
Classifies source types (primary, official docs, academic, reporting, community, unverified),
maps claims to supporting/conflicting sources, and detects outdated or unsupported claims.
"""

from datetime import datetime
import re
from typing import Dict, List, Set, Tuple
from urllib.parse import urlparse

from backend.research_engine.models import (
    ClaimSupportStatus,
    ExtractedPage,
    ResearchClaim,
    SourceAssessment,
    SourceCategory,
)

OFFICIAL_DOC_DOMAINS = {
    "docs.python.org", "python.org", "developer.mozilla.org", "w3.org", "ietf.org",
    "rfc-editor.org", "fastapi.tiangolo.com", "djangoproject.com", "flask.palletsprojects.com",
    "learn.microsoft.com", "ai.google.dev", "ollama.com", "st.com", "espressif.com",
    "oauth.net", "openid.net", "auth0.com", "nodejs.org", "react.dev", "typescriptlang.org",
}

ACADEMIC_DOMAINS = {
    "arxiv.org", "acm.org", "ieee.org", "springer.com", "sciencedirect.com",
    "nature.com", "semanticscholar.org", "ncbi.nlm.nih.gov", "scholar.google.com",
}

REPORTING_DOMAINS = {
    "reuters.com", "apnews.com", "bbc.com", "bbc.co.uk", "arstechnica.com",
    "theverge.com", "wired.com", "techcrunch.com", "bloomberg.com", "ft.com",
    "nytimes.com", "theguardian.com", "infoq.com", "lwn.net",
}

COMMUNITY_DOMAINS = {
    "github.com", "stackoverflow.com", "reddit.com", "news.ycombinator.com",
    "medium.com", "dev.to", "hashnode.dev", "huggingface.co",
}

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "and", "or", "but", "to", "in", "on", "at", "for", "with", "of", "by",
    "from", "that", "this", "these", "those", "it", "its", "as", "can", "may",
    "will", "would", "should", "could", "has", "have", "had", "not", "which",
}


class EvidenceManager:
    """Evaluates source credibility, claim grounding, and cross-source contradictions."""

    def classify_source(self, page: ExtractedPage) -> SourceAssessment:
        domain = (urlparse(page.url).netloc or "").lower().removeprefix("www.")
        cat = SourceCategory.UNVERIFIED
        auth = 0.35
        notes = "General web source"

        if any(domain == d or domain.endswith("." + d) for d in OFFICIAL_DOC_DOMAINS) or domain.startswith("docs."):
            cat = SourceCategory.OFFICIAL_DOCUMENTATION
            auth = 0.95
            notes = "Official technical documentation or standards body"
        elif any(domain == d or domain.endswith("." + d) for d in ACADEMIC_DOMAINS) or domain.endswith(".edu") or domain.endswith(".gov"):
            cat = SourceCategory.ACADEMIC_PUBLICATION
            auth = 0.92
            notes = "Academic, peer-reviewed, or government/research repository"
        elif "github.com" in domain and ("/blob/" in page.url or "/releases" in page.url or page.url.count("/") <= 4):
            cat = SourceCategory.PRIMARY_SOURCE
            auth = 0.85
            notes = "Primary open-source repository or release documentation"
        elif any(domain == d or domain.endswith("." + d) for d in REPORTING_DOMAINS):
            cat = SourceCategory.ESTABLISHED_REPORTING
            auth = 0.80
            notes = "Established news or technical journalism outlet"
        elif any(domain == d or domain.endswith("." + d) for d in COMMUNITY_DOMAINS):
            cat = SourceCategory.COMMUNITY_DISCUSSION
            auth = 0.55
            notes = "Developer community / technical blog / discussion"
        elif "wikipedia.org" in domain:
            cat = SourceCategory.ESTABLISHED_REPORTING
            auth = 0.78
            notes = "Encyclopedic reference (secondary summary)"

        # Flag potential outdated date
        if page.publish_date:
            m = re.search(r"\b(20\d{2})\b", page.publish_date)
            if m and int(m.group(1)) <= datetime.now().year - 3:
                notes += f" (Older publication year: {m.group(1)})"

        return SourceAssessment(
            url=page.url,
            title=page.title,
            source_name=page.source_name,
            category=cat,
            authority_score=auth,
            publish_date=page.publish_date,
            retrieved_at=page.retrieved_at,
            supports_claims=False,
            notes=notes,
        )

    @staticmethod
    def _tokenize(text: str) -> Set[str]:
        return {
            w for w in re.findall(r"[a-z0-9_.\-]{3,}", text.lower())
            if w not in STOPWORDS
        }

    def verify_claims(
        self,
        candidate_claims: List[str],
        pages: List[ExtractedPage],
        assessments: List[SourceAssessment],
    ) -> Tuple[List[ResearchClaim], List[str], List[str]]:
        """
        Cross-checks candidate claims against extracted page text.
        Returns (verified_claims, conflicts, unverified_statements).
        """
        verified_claims: List[ResearchClaim] = []
        conflicts: List[str] = []
        unverified_list: List[str] = []

        page_tokens_map: Dict[str, Set[str]] = {}
        page_text_map: Dict[str, str] = {}
        for p in pages:
            combined = f"{p.title} {p.main_text} {p.snippet}"
            page_text_map[p.url] = combined.lower()
            page_tokens_map[p.url] = self._tokenize(combined)

        assess_by_url = {a.url: a for a in assessments}

        for idx, stmt in enumerate(candidate_claims, 1):
            clean_stmt = stmt.strip()
            if not clean_stmt:
                continue
            c_tokens = self._tokenize(clean_stmt)
            if not c_tokens:
                continue

            supporting_urls: List[str] = []
            conflicting_urls: List[str] = []
            excerpts: List[str] = []

            has_negation_in_claim = bool(re.search(r"\b(?:not|never|no|deprecated|cannot|doesn't|isn't)\b", clean_stmt.lower()))

            for url, p_tokens in page_tokens_map.items():
                overlap = c_tokens.intersection(p_tokens)
                ratio = len(overlap) / max(1, len(c_tokens))
                if len(overlap) >= 3 or ratio >= 0.45:
                    p_low = page_text_map[url]
                    # Check if page strongly negates/questions an affirmative claim or vice versa
                    neg_hits = sum(
                        1 for w in ("false", "myth", "incorrect", "contradict", "not supported", "deprecated", "confused", "misconception")
                        if w in p_low
                    )
                    if neg_hits >= 1 and not has_negation_in_claim and len(overlap) < len(c_tokens):
                        if neg_hits >= 2 or "confused" in p_low or "false" in p_low:
                            conflicting_urls.append(url)
                            continue
                    supporting_urls.append(url)
                    if url in assess_by_url:
                        assess_by_url[url].supports_claims = True
                    # Extract best matching sentence excerpt
                    for sent in re.split(r"(?<=[.!?])\s+", p_low[:3500]):
                        if len(self._tokenize(sent).intersection(c_tokens)) >= min(3, len(c_tokens)):
                            excerpts.append(sent[:220])
                            break

            supp_domains = {(urlparse(u).netloc or "").lower().removeprefix("www.") for u in supporting_urls}
            if supporting_urls and conflicting_urls:
                status = ClaimSupportStatus.CONFLICTING
                conf = 0.4
                conflicts.append(f"Claim '{clean_stmt[:90]}...' has both supporting and conflicting sources.")
            elif len(supp_domains) >= 2:
                status = ClaimSupportStatus.CORROBORATED
                conf = 0.9
            elif len(supporting_urls) == 1:
                status = ClaimSupportStatus.SUPPORTED
                conf = 0.7
            else:
                status = ClaimSupportStatus.UNVERIFIED
                conf = 0.2
                unverified_list.append(clean_stmt)

            verified_claims.append(
                ResearchClaim(
                    claim_id=f"claim_{idx}",
                    statement=clean_stmt,
                    status=status,
                    supporting_urls=supporting_urls[:4],
                    conflicting_urls=conflicting_urls[:3],
                    evidence_excerpts=excerpts[:2],
                    confidence=conf,
                )
            )

        return verified_claims, conflicts, unverified_list


evidence_manager = EvidenceManager()
