"""
Mark Self-Improvement Engine (MSIE) — Empirical Verification Bridge.

Connects the quality critic and decision engine with real deterministic tools:
- Local compilers, syntax analyzers, and code runners (code_engine)
- Symbolic and arithmetic verification (math_verifier)
- Fact grounding and source validation (fact_checker)
"""

import logging
from typing import Dict, Any, List, Optional, Tuple

logger = logging.getLogger("MSIE.VerificationBridge")


class VerificationBridge:
    """Provides empirical validation to ground AI critique in deterministic reality."""

    @staticmethod
    def verify_code(text: str) -> List[Dict[str, Any]]:
        """
        Extracts code blocks from text and executes syntax/compilation checks.
        Returns a list of verification result dictionaries.
        """
        results: List[Dict[str, Any]] = []
        try:
            from backend.code_engine import code_engine, VerificationStatus

            blocks = code_engine.extract_code_blocks(text, source="msie_eval")
            if not blocks:
                return results

            for block in blocks:
                verif = code_engine.verify_code_block(block, execute_if_safe=True)
                err_msg = "; ".join(verif.errors) if getattr(verif, "errors", None) else (getattr(verif, "stderr", "") or "")
                tests_list = getattr(verif, "tests", [])
                results.append({
                    "block_id": block.id,
                    "language": block.language,
                    "valid": verif.valid,
                    "status": verif.status.value if hasattr(verif.status, "value") else str(verif.status),
                    "error": err_msg,
                    "stdout": verif.stdout[:300] if getattr(verif, "stdout", None) else "",
                    "has_tests": len(tests_list) > 0,
                    "all_tests_passed": all(t.passed for t in tests_list) if tests_list else None,
                })
        except Exception as e:
            logger.warning(f"[MSIE] Code verification bridge notice: {e}")

        return results

    @staticmethod
    def verify_math(text: str) -> Optional[Dict[str, Any]]:
        """
        Extracts mathematical expressions and checks arithmetic/symbolic consistency.
        """
        try:
            from backend.verification.math_verifier import math_verifier

            report = math_verifier.verify_all_math_in_text(text)
            if report and hasattr(report, "total_expressions") and report.total_expressions > 0:
                return {
                    "total_expressions": report.total_expressions,
                    "verified_expressions": report.verified_expressions,
                    "invalid_expressions": report.invalid_expressions,
                    "is_all_valid": report.invalid_expressions == 0,
                }
        except Exception as e:
            logger.debug(f"[MSIE] Math verification bridge notice: {e}")

        return None

    @staticmethod
    def verify_facts(text: str, web_results: Optional[List[Dict[str, Any]]] = None) -> Optional[Dict[str, Any]]:
        """
        Checks claims against retrieved web evidence or local facts.
        """
        if not web_results:
            return None
        try:
            from backend.verification.fact_checker import fact_checker, EvidenceStatus

            res = fact_checker.verify_response_grounding(answer=text, sources=web_results)
            if res:
                unsupported = [
                    c.claim_text for c in res.claims
                    if c.status in (EvidenceStatus.UNVERIFIED, EvidenceStatus.UNABLE_TO_VERIFY, EvidenceStatus.CONFLICTING_EVIDENCE)
                    or not c.supporting_sources
                ]
                return {
                    "overall_status": res.overall_status.value if hasattr(res.overall_status, "value") else str(res.overall_status),
                    "claims_count": len(res.claims),
                    "unsupported_claims": unsupported,
                    "verified_sources_count": len(res.verified_sources),
                    "contradictions_detected": len(res.contradictions_detected),
                }
        except Exception as e:
            logger.debug(f"[MSIE] Fact verification bridge notice: {e}")

        return None


# Singleton instance
verification_bridge = VerificationBridge()
