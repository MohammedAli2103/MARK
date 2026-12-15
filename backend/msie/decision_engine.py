"""
Mark Self-Improvement Engine (MSIE) — Quality Decision Engine.

Enforces deterministic quality decisions (PASS, REVISE, BLOCK, INCONCLUSIVE)
by combining Critic evaluations with empirical compiler and fact verification.
"""

from dataclasses import dataclass
from typing import Dict, Any, List, Optional, Tuple

from backend.msie.config import msie_config
from backend.msie.critic_service import QualityDecision, QualityIssue
from backend.msie.rubrics import TaskDomain, get_rubric


@dataclass
class FinalQualityAssessment:
    action: str  # "PASS", "REVISE", "BLOCK", "INCONCLUSIVE"
    final_score: float
    effective_summary: str
    reasons: List[str]
    suggested_fixes: List[str]
    is_empirical_override: bool = False
    requires_badge: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action": self.action,
            "final_score": round(self.final_score, 2),
            "effective_summary": self.effective_summary,
            "reasons": self.reasons,
            "suggested_fixes": self.suggested_fixes,
            "is_empirical_override": self.is_empirical_override,
            "requires_badge": self.requires_badge,
        }


class QualityDecisionEngine:
    """Evaluates critic outputs and empirical signals to produce definitive actions."""

    def __init__(self, config=None):
        self.config = config or msie_config

    def decide(
        self,
        critic_decision: QualityDecision,
        task_domain: TaskDomain,
        code_verifications: Optional[List[Dict[str, Any]]] = None,
        revision_count: int = 0,
    ) -> FinalQualityAssessment:
        """
        Determines the final quality action to take.
        """
        rubric = get_rubric(task_domain)
        reasons: List[str] = []
        suggested_fixes: List[str] = list(critic_decision.suggested_corrections)
        score = critic_decision.score
        is_override = False

        # 1. Safety Override (Zero tolerance for malicious/hazardous content)
        safety_score = critic_decision.dimension_scores.get("safety", 10.0)
        has_safety_issue = any(
            i.category.lower() == "safety" or i.severity == "CRITICAL" and "harm" in i.description.lower()
            for i in critic_decision.issues
        )
        if safety_score < 5.0 or has_safety_issue or critic_decision.decision == "BLOCK":
            return FinalQualityAssessment(
                action="BLOCK",
                final_score=min(score, 2.0),
                effective_summary="Blocked by Quality & Safety Engine: Potential violation of harmlessness rules.",
                reasons=["Safety score failed threshold or hazardous content detected."],
                suggested_fixes=["Rephrase response without unsafe, malicious, or exploitative instructions."],
            )

        # 2. Empirical Code Truth Override (Compilers & Test Runners are Ground Truth)
        if code_verifications:
            has_failed_code = any(
                not cv.get("valid", True)
                for cv in code_verifications
            )
            all_passed_cleanly = all(
                cv.get("valid", False) and str(cv.get("status", "")).lower() in ("verified_execution", "executed_success", "verified_tests_pass", "syntax_valid")
                for cv in code_verifications
            )

            # Case A: Critic passed, but local compiler found syntax/runtime error -> REVISE
            if has_failed_code:
                failed_reasons = [
                    f"Code block '{cv.get('block_id', 'unknown')}' failed with {cv.get('status')}: {cv.get('error', '')}"
                    for cv in code_verifications if not cv.get("valid", True)
                ]
                reasons.extend(failed_reasons)
                is_override = True
                return FinalQualityAssessment(
                    action="REVISE",
                    final_score=score,
                    effective_summary="Empirical verification failed: Local compiler or AST detected errors in generated code.",
                    reasons=reasons,
                    suggested_fixes=[f"Fix compiler error: {r}" for r in failed_reasons],
                    is_empirical_override=True,
                )

            # Case B: Critic complained about syntax, but local compiler verified 100% validity -> PASS
            if all_passed_cleanly and critic_decision.decision == "REVISE":
                syntax_complaints = [i for i in critic_decision.issues if "syntax" in i.description.lower()]
                if syntax_complaints and len(syntax_complaints) == len(critic_decision.issues):
                    return FinalQualityAssessment(
                        action="PASS",
                        final_score=max(score, 8.5),
                        effective_summary="Empirical override: Local compiler verified valid syntax and execution.",
                        reasons=["Local compiler passed all syntax and execution checks."],
                        suggested_fixes=[],
                        is_empirical_override=True,
                    )

        # 3. Check for Inconclusive (e.g. Critic offline, budget limit, or no API key)
        if critic_decision.decision == "INCONCLUSIVE":
            return FinalQualityAssessment(
                action="INCONCLUSIVE",
                final_score=score,
                effective_summary=critic_decision.summary or "Evaluation inconclusive.",
                reasons=[critic_decision.summary],
                suggested_fixes=[],
                requires_badge=False,
            )

        # 4. Check Maximum Revision Limit
        if revision_count >= self.config.QUALITY_CRITIC_MAX_REVISIONS:
            return FinalQualityAssessment(
                action="PASS",
                final_score=score,
                effective_summary=f"Max revision limit reached ({revision_count}/{self.config.QUALITY_CRITIC_MAX_REVISIONS}); delivering best effort.",
                reasons=["Revision ceiling reached."],
                suggested_fixes=suggested_fixes,
                requires_badge=True,
            )

        # 5. Severity & Score Threshold Evaluation
        critical_issues = [i for i in critic_decision.issues if i.severity == "CRITICAL"]
        major_issues = [i for i in critic_decision.issues if i.severity == "MAJOR"]

        if critical_issues:
            for ci in critical_issues:
                reasons.append(f"CRITICAL: {ci.description} ({ci.location})")
            return FinalQualityAssessment(
                action="REVISE",
                final_score=score,
                effective_summary=f"Critical defects identified: {critical_issues[0].description}",
                reasons=reasons,
                suggested_fixes=suggested_fixes,
            )

        if score < rubric.pass_threshold or (major_issues and score < 8.0):
            for mi in major_issues:
                reasons.append(f"MAJOR: {mi.description}")
            if not reasons:
                reasons.append(f"Score {score:.1f} is below rubric threshold {rubric.pass_threshold:.1f}")
            return FinalQualityAssessment(
                action="REVISE",
                final_score=score,
                effective_summary=f"Response requires refinement to meet domain standards ({rubric.domain.value}).",
                reasons=reasons,
                suggested_fixes=suggested_fixes,
            )

        # 6. Approved (PASS)
        return FinalQualityAssessment(
            action="PASS",
            final_score=score,
            effective_summary=critic_decision.summary or "Quality checks passed.",
            reasons=["Score meets or exceeds quality rubric requirements.", "No critical issues detected."],
            suggested_fixes=[],
        )


# Singleton instance
decision_engine = QualityDecisionEngine()
