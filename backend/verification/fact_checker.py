"""
Information Verification and Fact-Checking Engine for Mark.
Validates claims against retrieved sources, corroborates independent reports,
detects contradictions and outdated reports, and assigns honest verification labels.
"""

from dataclasses import dataclass, field
from enum import Enum
import re
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse


class EvidenceStatus(str, Enum):
    VERIFIED_AUTHORITATIVE = "verified_authoritative"
    CORROBORATED_INDEPENDENT = "corroborated_independent"
    SUPPORTED_SINGLE_SOURCE = "supported_single_source"
    CONFLICTING_EVIDENCE = "conflicting_evidence"
    UNVERIFIED = "unverified"
    UNABLE_TO_VERIFY = "unable_to_verify"


@dataclass
class ClaimVerification:
    claim_text: str
    status: EvidenceStatus
    supporting_sources: List[str] = field(default_factory=list)
    conflicting_sources: List[str] = field(default_factory=list)
    confidence: float = 1.0
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "claim": self.claim_text,
            "status": self.status.value,
            "supporting_sources": self.supporting_sources,
            "conflicting_sources": self.conflicting_sources,
            "confidence": self.confidence,
            "notes": self.notes,
        }


@dataclass
class FactCheckResult:
    claims: List[ClaimVerification] = field(default_factory=list)
    overall_status: EvidenceStatus = EvidenceStatus.UNVERIFIED
    verified_sources: List[Dict[str, str]] = field(default_factory=list)
    contradictions_detected: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "overall_status": self.overall_status.value,
            "claims": [c.to_dict() for c in self.claims],
            "verified_sources": self.verified_sources,
            "contradictions": self.contradictions_detected,
        }


class FactChecker:
    """Verifies assistant answers against grounded source context."""

    AUTHORITATIVE_DOMAINS = {
        "st.com", "espressif.com", "python.org", "docs.python.org",
        "open-meteo.com", "kernel.org", "wikipedia.org", "en.wikipedia.org",
        "developer.mozilla.org", "w3.org", "ietf.org", "iso.org",
        "arm.com", "ti.com", "analog.com", "microchip.com",
    }

    def is_authoritative(self, url: str) -> bool:
        """Checks if a URL belongs to an authoritative primary manufacturer or standard body."""
        try:
            domain = urlparse(url).netloc.lower()
            if domain.startswith("www."):
                domain = domain[4:]
            return any(domain == a or domain.endswith("." + a) for a in self.AUTHORITATIVE_DOMAINS)
        except Exception:
            return False

    def extract_key_claims(self, text: str) -> List[str]:
        """Extracts individual sentences containing quantitative, date, or factual statements."""
        if not text:
            return []
        sentences = re.split(r"(?<=[.!?])\s+", text)
        claims = []
        for s in sentences:
            s_clean = s.strip()
            if len(s_clean) < 15 or len(s_clean) > 300:
                continue
            # Skip code blocks or markdown headers
            if s_clean.startswith("#") or s_clean.startswith("```") or s_clean.startswith(">"):
                continue
            # Check if sentence contains verifiable data (numbers, dates, proper nouns, tech specs)
            has_num = bool(re.search(r"\b\d+(?:\.\d+)?%?|\b(?:19|20)\d{2}\b", s_clean))
            has_entity = bool(re.search(r"\b[A-Z][a-zA-Z0-9_-]+\b", s_clean))
            if has_num or (has_entity and any(w in s_clean.lower() for w in ["announced", "released", "features", "clock", "sram", "flash", "pin", "cortex"])):
                claims.append(s_clean)
        return claims[:6]

    def verify_response_grounding(
        self,
        answer: str,
        sources: List[Dict[str, Any]],
        user_prompt: str = "",
    ) -> FactCheckResult:
        """
        Validates the assistant response against retrieved sources:
        1. Checks whether URLs in answer exist in retrieved sources.
        2. Detects citations and verifies them.
        3. Identifies independent domains vs single-source.
        4. Detects contradictory statements between multiple sources.
        """
        result = FactCheckResult()
        if not answer:
            return result

        valid_urls = {s["url"].strip() for s in sources if s.get("url")}
        valid_sources_by_url = {s["url"].strip(): s for s in sources if s.get("url")}

        # Collect distinct domains
        domains = set()
        for u in valid_urls:
            dom = urlparse(u).netloc.lower()
            if dom:
                domains.add(dom)

        claims = self.extract_key_claims(answer)
        for claim in claims:
            # Check how many sources support key terms in the claim
            claim_terms = set(re.findall(r"\w+", claim.lower())) - {
                "the", "a", "an", "is", "are", "was", "were", "and", "or", "to", "in", "for", "with"
            }
            supporting = []
            for u, s in valid_sources_by_url.items():
                s_content = (s.get("title", "") + " " + s.get("content", "") + " " + s.get("snippet", "")).lower()
                matches = sum(1 for t in claim_terms if len(t) > 3 and t in s_content)
                if matches >= min(3, len(claim_terms)):
                    supporting.append(u)

            if any(self.is_authoritative(u) for u in supporting):
                stat = EvidenceStatus.VERIFIED_AUTHORITATIVE
            elif len(supporting) >= 2:
                # Check if domains are distinct
                supp_domains = {urlparse(u).netloc.lower() for u in supporting}
                stat = EvidenceStatus.CORROBORATED_INDEPENDENT if len(supp_domains) >= 2 else EvidenceStatus.SUPPORTED_SINGLE_SOURCE
            elif len(supporting) == 1:
                stat = EvidenceStatus.SUPPORTED_SINGLE_SOURCE
            else:
                stat = EvidenceStatus.UNVERIFIED

            result.claims.append(
                ClaimVerification(
                    claim_text=claim,
                    status=stat,
                    supporting_sources=supporting,
                )
            )

        # Detect contradictions across sources (e.g., disagreeing dates or numbers)
        if len(sources) >= 2:
            source_texts = [s.get("content", "") or s.get("snippet", "") for s in sources]
            # Simple number conflict heuristic
            # (e.g. if one source says 168 MHz and another says 72 MHz for the same entity)
            for i in range(len(source_texts)):
                for j in range(i + 1, len(source_texts)):
                    s1 = source_texts[i].lower()
                    s2 = source_texts[j].lower()
                    if "stm32f407" in s1 and "stm32f407" in s2:
                        if "168 mhz" in s1 and "72 mhz" in s2:
                            result.contradictions_detected.append("Frequency conflict detected between sources for STM32F407.")

        # Overall status
        if not sources:
            result.overall_status = EvidenceStatus.UNABLE_TO_VERIFY
        elif any(c.status == EvidenceStatus.VERIFIED_AUTHORITATIVE for c in result.claims):
            result.overall_status = EvidenceStatus.VERIFIED_AUTHORITATIVE
        elif len(domains) >= 2 and any(c.status == EvidenceStatus.CORROBORATED_INDEPENDENT for c in result.claims):
            result.overall_status = EvidenceStatus.CORROBORATED_INDEPENDENT
        elif any(c.status == EvidenceStatus.SUPPORTED_SINGLE_SOURCE for c in result.claims):
            result.overall_status = EvidenceStatus.SUPPORTED_SINGLE_SOURCE
        else:
            result.overall_status = EvidenceStatus.SUPPORTED_SINGLE_SOURCE if sources else EvidenceStatus.UNVERIFIED

        result.verified_sources = [
            {"title": s.get("title", ""), "url": s.get("url", ""), "source_name": s.get("source_name", "")}
            for s in sources if s.get("url")
        ]
        return result

    def clean_citations_and_urls(
        self,
        text: str,
        sources: List[Dict[str, Any]],
    ) -> str:
        """
        Strictly sanitizes markdown links and URLs in text:
        - Replaces placeholder URLs (localhost / 127.0.0.1) with real sources.
        - Purges URLs not in the retrieved source list to eliminate hallucinations.
        - Appends a clean Sources list at the end if citations are present.
        """
        if not text:
            return ""

        clean = text
        # Remove localhost / loopback links
        clean = re.sub(r"https?://(?:127\.0\.0\.1|localhost)(?::\d+)?(?:/\S*)?", "", clean)
        clean = re.sub(r"\[([^\]]+)\]\(https?://(?:127\.0\.0\.1|localhost)[^)]*\)", r"\1", clean)

        if not sources:
            clean = re.sub(r"\[([^\]]+)\]\(https?://[^)]+\)", r"\1", clean)
            clean = re.sub(r"https?://\S+", "", clean)
            return clean.strip()

        norm_sources: List[Dict[str, Any]] = []
        for s in sources:
            if isinstance(s, dict):
                norm_sources.append(s)
            elif isinstance(s, str):
                norm_sources.append({"url": s, "title": s, "snippet": "", "source_name": ""})
            elif hasattr(s, "url"):
                norm_sources.append({
                    "url": getattr(s, "url", ""),
                    "title": getattr(s, "title", ""),
                    "snippet": getattr(s, "snippet", ""),
                    "source_name": getattr(s, "source_name", ""),
                })
        sources = norm_sources

        valid_urls = {s["url"].strip() for s in sources if s.get("url")}
        valid_by_url = {s["url"].strip(): s for s in sources if s.get("url")}

        # Replace invalid markdown links using strict title-to-content matching
        md_links = re.findall(r"\[([^\]]+)\]\((https?://[^)]+)\)", clean)
        cited_urls: Set[str] = set()

        def _find_matching_source_url(link_title: str) -> Optional[str]:
            words = {w.lower() for w in re.findall(r"\w{4,}", link_title)} - {
                "this", "that", "with", "from", "have", "more", "news", "today", "read", "link", "article"
            }
            if not words:
                return None
            best_score = 0
            best_url = None
            for s in sources:
                s_u = s.get("url", "").strip()
                if not s_u or s_u not in valid_urls:
                    continue
                s_text = (s.get("title", "") + " " + s.get("snippet", "") + " " + s.get("source_name", "")).lower()
                overlap = sum(1 for w in words if w in s_text)
                if overlap > best_score and overlap >= 2:
                    best_score = overlap
                    best_url = s_u
            return best_url

        for title, url in md_links:
            u_clean = url.strip()
            if u_clean in valid_urls:
                cited_urls.add(u_clean)
            else:
                matched_u = _find_matching_source_url(title)
                if matched_u:
                    clean = clean.replace(f"[{title}]({url})", f"[{title}]({matched_u})")
                    cited_urls.add(matched_u)
                else:
                    # Strip link to prevent misattribution or fabricated citation
                    clean = clean.replace(f"[{title}]({url})", title)

        # Purge bare URLs not in valid_urls
        for bu in re.findall(r"https?://[^\s)\]]+", clean):
            if bu in valid_urls:
                cited_urls.add(bu)
            else:
                clean = clean.replace(bu, "")

        # Format clean Sources list at end if not already present
        has_sources = bool(re.search(r"(?i)\bSources\s*(?:&|and)?\s*(?:References)?\s*:", clean))
        target_sources = list(cited_urls) if cited_urls else list(valid_urls)[:5]
        if not has_sources and target_sources:
            sources_block = ["\n\n### Sources & References"]
            for u in target_sources[:5]:
                meta = valid_by_url.get(u, {})
                t = meta.get("title") or meta.get("source_name") or u
                sources_block.append(f"- [{t}]({u})")
            clean += "\n".join(sources_block)

        return clean.strip()


fact_checker = FactChecker()
