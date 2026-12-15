"""
Mark Output Assurance System (MOAS) - Deterministic Verification Bridge.
Executes programmatic math verification, code compilation/testing, and fact grounding.
Ensures empirical verification is prioritized and distinguished from subjective opinions.
"""

from dataclasses import dataclass, field
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from backend.verification.math_verifier import math_verifier, MathVerification
from backend.verification.fact_checker import fact_checker, FactCheckResult, EvidenceStatus

logger = logging.getLogger("Mark.MOAS.Verifier")


@dataclass
class VerificationSummary:
    """Consolidated record of empirical verifications executed on a response."""
    has_math: bool = False
    math_all_passed: bool = True
    math_details: List[Dict[str, Any]] = field(default_factory=list)

    has_code: bool = False
    code_all_passed: bool = True
    code_all_verified: bool = False
    code_details: List[Dict[str, Any]] = field(default_factory=list)

    has_facts: bool = False
    facts_grounded: bool = True
    fact_details: Optional[Dict[str, Any]] = None

    contradictions_detected: List[str] = field(default_factory=list)
    limitations: List[str] = field(default_factory=list)

    @property
    def is_empirically_verified(self) -> bool:
        """True if any empirical checks were run and verified against an oracle/proof.
        Strict invariant: execution alone without test assertions or oracle does NOT equal verification."""
        if self.has_code and not self.code_all_verified:
            return False
        if self.has_math or (self.has_code and self.code_all_verified) or self.has_facts:
            return self.math_all_passed and self.code_all_passed and self.facts_grounded
        return False

    @property
    def has_empirical_failure(self) -> bool:
        """True if any empirical verification explicitly failed."""
        if self.has_math and not self.math_all_passed:
            return True
        if self.has_code and not self.code_all_passed:
            return True
        if self.has_facts and not self.facts_grounded:
            return True
        return False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_empirically_verified": self.is_empirically_verified,
            "has_empirical_failure": self.has_empirical_failure,
            "has_math": self.has_math,
            "math_all_passed": self.math_all_passed,
            "math_count": len(self.math_details),
            "math_details": self.math_details,
            "has_code": self.has_code,
            "code_all_passed": self.code_all_passed,
            "code_count": len(self.code_details),
            "code_details": self.code_details,
            "has_facts": self.has_facts,
            "facts_grounded": self.facts_grounded,
            "fact_details": self.fact_details,
            "contradictions": self.contradictions_detected,
            "limitations": self.limitations,
        }


class MOASVerifier:
    """
    Coordinates multi-domain empirical verifications.
    Never marks a response VERIFIED without concrete verification evidence.
    """

    def verify_response(
        self,
        text: str,
        user_prompt: str = "",
        sources: Optional[List[Dict[str, Any]]] = None,
        code_engine_ref: Optional[Any] = None,
    ) -> VerificationSummary:
        """
        Executes all applicable deterministic verifications on text.
        """
        summary = VerificationSummary()

        if not text or not text.strip():
            return summary

        # 1. Deterministic Math & Arithmetic Verification
        try:
            m_verifs = math_verifier.scan_and_verify_text(text)
            if m_verifs:
                summary.has_math = True
                summary.math_details = [mv.to_dict() for mv in m_verifs]
                failed_math = [mv for mv in m_verifs if not mv.is_correct]
                if failed_math:
                    summary.math_all_passed = False
                    for fm in failed_math:
                        summary.limitations.append(
                            f"Calculation mismatch in '{fm.expression}': claimed {fm.claimed_result}, computed {fm.computed_result}"
                        )
        except Exception as me:
            logger.warning(f"[MOAS.Verifier] Math verification exception: {me}")

        # 2. Code Block Static Checking & Sandboxed Execution
        try:
            if code_engine_ref is not None:
                blocks = code_engine_ref.extract_code_blocks(text, source="chat")
                if blocks:
                    summary.has_code = True
                    has_verified_oracle = False
                    for b in blocks:
                        c_res = code_engine_ref.verify_code_block(b, execute_if_safe=True)
                        res_dict = c_res.to_dict()
                        summary.code_details.append(res_dict)
                        if not c_res.valid:
                            summary.code_all_passed = False
                            summary.limitations.append(
                                f"Code block '{b.language}' verification failed: {'; '.join(c_res.errors or ['Invalid code'])}"
                            )
                        else:
                            # Check whether output was verified against an authoritative oracle or test suite
                            stat_val = str(c_res.status.value if hasattr(c_res.status, 'value') else c_res.status).upper()
                            has_oracle = (
                                stat_val in ("TESTS_PASSED", "VERIFIED", "VERIFIED_SUCCESS")
                                or (hasattr(c_res, "tests") and c_res.tests and all(t.passed for t in c_res.tests))
                            )
                            if has_oracle:
                                has_verified_oracle = True
                            else:
                                summary.limitations.append(
                                    f"Code block '{b.language}' executed successfully (exit code 0), but output correctness was not verified against test assertions."
                                )

                    # Code is verified only if all blocks passed without error and all were backed by test assertions/oracles
                    summary.code_all_verified = (
                        summary.code_all_passed
                        and has_verified_oracle
                        and all(
                            str(d.get("status", "")).upper() in ("TESTS_PASSED", "VERIFIED", "VERIFIED_SUCCESS")
                            or (d.get("mee", {}).get("verification_status") == "VERIFIED_SUCCESS")
                            for d in summary.code_details
                        )
                    )
        except Exception as ce:
            logger.warning(f"[MOAS.Verifier] Code verification exception: {ce}")

        # 3. Source Citation Grounding & Contradiction Detection
        if sources:
            try:
                summary.has_facts = True
                f_res: FactCheckResult = fact_checker.verify_response_grounding(
                    answer=text,
                    sources=sources,
                    user_prompt=user_prompt,
                )
                summary.fact_details = f_res.to_dict()
                if f_res.overall_status in (EvidenceStatus.CONFLICTING_EVIDENCE, EvidenceStatus.UNVERIFIED):
                    summary.facts_grounded = False
                    summary.limitations.append("Contains claims not grounded in or conflicting with retrieved sources.")
                if f_res.contradictions_detected:
                    summary.contradictions_detected = f_res.contradictions_detected
                    summary.limitations.extend(f_res.contradictions_detected)
            except Exception as fe:
                logger.warning(f"[MOAS.Verifier] Fact verification exception: {fe}")

        return summary


moas_verifier = MOASVerifier()
