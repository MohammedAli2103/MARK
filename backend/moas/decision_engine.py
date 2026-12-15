"""
Mark Output Assurance System (MOAS) - Assurance Decision Engine.
Maps completeness, empirical verifications, and Critic quality evaluations
into authoritative, honest presentation statuses.
"""

from dataclasses import dataclass, field
import logging
from typing import Any, Dict, List, Optional

from backend.moas.lifecycle import AssuranceStatus
from backend.moas.completeness import CompletenessReport
from backend.moas.verifier import VerificationSummary

logger = logging.getLogger("Mark.MOAS.DecisionEngine")


@dataclass
class AssuranceDecision:
    """The authoritative quality and presentation verdict for a response."""
    status: AssuranceStatus
    can_present: bool
    needs_continuation: bool = False
    needs_repair: bool = False
    reasons: List[str] = field(default_factory=list)
    limitations: List[str] = field(default_factory=list)
    badge_text: str = ""
    disclaimer: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status.value,
            "can_present": self.can_present,
            "needs_continuation": self.needs_continuation,
            "needs_repair": self.needs_repair,
            "reasons": self.reasons,
            "limitations": self.limitations,
            "badge_text": self.badge_text,
            "disclaimer": self.disclaimer,
        }


class MOASDecisionEngine:
    """
    Decides response readiness and trustworthiness.
    Strict Invariant:
    A response is NEVER marked VERIFIED simply because generation completed or a high Critic score was given.
    Only responses with passed empirical verifications (code tests, math evaluations, source grounding) earn VERIFIED.
    """

    def decide(
        self,
        completeness: CompletenessReport,
        verification: VerificationSummary,
        msie_action: Optional[str] = None,
        critic_score: Optional[float] = None,
        is_policy_blocked: bool = False,
    ) -> AssuranceDecision:
        reasons: List[str] = []
        limitations: List[str] = list(verification.limitations)

        # 1. Safety and Policy Violation Guard
        if is_policy_blocked or msie_action == "BLOCK":
            return AssuranceDecision(
                status=AssuranceStatus.BLOCKED,
                can_present=True,
                reasons=["Response blocked due to safety, security, or policy constraint."],
                badge_text="[BLOCKED]",
                disclaimer="This response was halted due to security or safety policies.",
            )

        # 2. Incompleteness Check
        if not completeness.is_complete:
            if completeness.recoverable:
                return AssuranceDecision(
                    status=AssuranceStatus.INCOMPLETE,
                    can_present=False,
                    needs_continuation=True,
                    reasons=completeness.issues,
                    badge_text="[INCOMPLETE - CONTINUING]",
                    disclaimer="Response is currently incomplete and undergoing automated continuation.",
                )
            else:
                return AssuranceDecision(
                    status=AssuranceStatus.INCOMPLETE,
                    can_present=True,
                    needs_continuation=False,
                    reasons=completeness.issues,
                    badge_text="[INCOMPLETE]",
                    disclaimer="Notice: Output generation was terminated before reaching completion.",
                )

        # 3. Hard Empirical Verification Failures
        if verification.has_empirical_failure:
            return AssuranceDecision(
                status=AssuranceStatus.FAILED,
                can_present=True,
                needs_repair=True,
                reasons=["One or more empirical checks (code execution or arithmetic calculation) failed."],
                limitations=limitations,
                badge_text="[VERIFICATION FAILED]",
                disclaimer="Empirical validation detected discrepancies or execution errors in this output.",
            )

        # 4. Successfully Verified
        if verification.is_empirically_verified and not limitations:
            badge = "[VERIFIED]"
            if verification.has_code and verification.has_math:
                badge = "[CODE & MATH VERIFIED]"
            elif verification.has_code:
                badge = "[CODE VERIFIED]"
            elif verification.has_math:
                badge = "[CALCULATION VERIFIED]"
            elif verification.has_facts:
                badge = "[FACTS GROUNDED]"

            return AssuranceDecision(
                status=AssuranceStatus.VERIFIED,
                can_present=True,
                reasons=["All applicable empirical assertions, code tests, and calculations passed."],
                badge_text=badge,
                disclaimer="Deterministically verified by Mark's execution and calculation engine.",
            )

        # 5. Verified with Known Limitations
        if verification.is_empirically_verified and limitations:
            return AssuranceDecision(
                status=AssuranceStatus.VERIFIED_WITH_LIMITATIONS,
                can_present=True,
                reasons=["Core checks passed, but specific non-critical limitations were noted."],
                limitations=limitations,
                badge_text="[VERIFIED WITH LIMITATIONS]",
                disclaimer="Output verified with the stated operational constraints or uncorroborated details.",
            )

        # 6. Complete but Not Independently Verified (Code Executed without Oracle)
        if verification.has_code and verification.code_all_passed and not verification.code_all_verified:
            return AssuranceDecision(
                status=AssuranceStatus.UNVERIFIED,
                can_present=True,
                reasons=["Code executed successfully (exit code 0), but output correctness has not been independently verified against an oracle."],
                limitations=limitations,
                badge_text="[EXECUTED - UNVERIFIED]",
                disclaimer="Execution succeeded (Exit code 0), but output correctness has not been independently verified.",
            )

        # 7. Complete but Not Independently Verified (General Chat, Creative, or Speculative)
        return AssuranceDecision(
            status=AssuranceStatus.UNVERIFIED,
            can_present=True,
            reasons=["Response is syntactically complete, but contains no deterministic assertions to execute."],
            badge_text="[COMPLETE - UNVERIFIED]",
            disclaimer="Response generated naturally without independent deterministic verification.",
        )


moas_decision_engine = MOASDecisionEngine()
