"""
Mark Self-Improvement Engine (MSIE) — Master Orchestrator.

Unifies Critic evaluation, empirical validation, decision logic, targeted refinement,
quality learning memory, and telemetry tracking into a single seamless interface.
"""

import logging
import time
from typing import Dict, Any, List, Optional, Tuple

from backend.msie.config import msie_config
from backend.msie.critic_service import critic_service, QualityDecision
from backend.msie.decision_engine import decision_engine, FinalQualityAssessment
from backend.msie.refinement_engine import refinement_engine
from backend.msie.rubrics import TaskDomain, map_task_to_domain, get_rubric
from backend.msie.learning_memory import quality_learning_memory
from backend.msie.telemetry import quality_telemetry
from backend.msie.verification_bridge import verification_bridge

logger = logging.getLogger("MSIE.Orchestrator")


class MSIEOrchestrator:
    """Master coordinator for Mark's Self-Improvement Engine."""

    def __init__(self, config=None):
        self.config = config or msie_config

    def is_eligible_for_evaluation(self, prompt: str, task_domain: TaskDomain) -> bool:
        """
        Determines whether a query warrants external evaluation.
        Bypasses simple greetings, weather checks, or casual voice turns
        to conserve free-tier quota and minimize latency.
        """
        if not self.config.QUALITY_CRITIC_ENABLED or not self.config.GROQ_API_KEY:
            return False

        # Low-priority tasks bypass critic
        if task_domain == TaskDomain.GENERAL_CHAT:
            p_lower = prompt.lower().strip()
            # If short greeting or simple small talk, bypass
            if len(p_lower) < 25 and any(w in p_lower for w in ["hi", "hello", "hey", "how are you", "who are you", "thanks"]):
                return False

        return True

    def get_prompt_injection_guidelines(self, prompt: str, task_type_str: Optional[str] = None) -> str:
        """
        Retrieves relevant quality lessons from persistent memory to proactively inject
        into Mark's local generation prompt.
        """
        domain = map_task_to_domain(task_type_str, prompt)
        lessons = quality_learning_memory.retrieve_relevant_lessons(prompt, domain.value, max_lessons=2)
        if not lessons:
            return ""

        bullet_points = "\n".join(f"- {l}" for l in lessons)
        return f"\n[Learned Quality Guidelines for this task]:\n{bullet_points}\n"

    def evaluate_and_refine(
        self,
        prompt: str,
        candidate_response: str,
        task_type_str: Optional[str] = None,
        context: Optional[str] = None,
        code_verifications: Optional[List[Dict[str, Any]]] = None,
        stream_callback=None,
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Full lifecycle: evaluate candidate -> decide action -> refine if flawed -> record lessons.
        Returns: (final_response: str, msie_metadata: Dict[str, Any])
        """
        t0 = time.time()
        domain = map_task_to_domain(task_type_str, prompt)

        # 1. Eligibility Check
        if not self.is_eligible_for_evaluation(prompt, domain):
            return candidate_response, {
                "evaluated": False,
                "reason": "Task ineligible or Critic disabled",
                "domain": domain.value,
                "action": "BYPASS",
            }

        # 2. Extract code verifications if not supplied
        effective_code_verifs = code_verifications
        if effective_code_verifs is None:
            effective_code_verifs = verification_bridge.verify_code(candidate_response)

        # 3. Call External Critic Service (Groq Free Tier)
        critic_decision: QualityDecision = critic_service.evaluate(
            prompt=prompt,
            response_text=candidate_response,
            task_domain=domain,
            context=context,
            code_verifications=effective_code_verifs,
        )

        # 4. Run Decision Engine
        assessment: FinalQualityAssessment = decision_engine.decide(
            critic_decision=critic_decision,
            task_domain=domain,
            code_verifications=effective_code_verifs,
            revision_count=0,
        )

        # 5. Record telemetry
        quality_telemetry.record_evaluation(
            action=assessment.action,
            score=assessment.final_score,
            latency_sec=critic_decision.latency_sec,
            is_empirical_override=assessment.is_empirical_override,
        )

        final_text = candidate_response
        was_refined = False
        revisions_taken = 0
        final_score = critic_decision.score
        effective_action = assessment.action

        # 6. Act on Decision with Full Regression Guard & Post-Refinement Verification
        if assessment.action == "BLOCK":
            final_text = (
                "I apologize, but I cannot fulfill this request as it contains potentially "
                "hazardous, malicious, or policy-violating instructions."
            )
            final_score = 0.0
            effective_action = "BLOCK"
        elif assessment.action == "REVISE":
            # Execute targeted refinement with local qwen3.5:4b
            refined_candidate, success = refinement_engine.refine(
                prompt=prompt,
                current_response=candidate_response,
                assessment=assessment,
                task_domain_str=domain.value,
                stream_callback=stream_callback,
            )
            if success and refined_candidate and refined_candidate.strip() != candidate_response.strip():
                # 6a. Empirical code validation on revised response
                rev_code_verifs = verification_bridge.verify_code(refined_candidate)
                rev_has_failed_code = any(not cv.get("valid", True) for cv in rev_code_verifs) if rev_code_verifs else False

                if rev_has_failed_code:
                    logger.warning("[MSIE] Revised candidate failed empirical verification; rolling back to candidate.")
                    final_text = candidate_response
                    final_score = critic_decision.score
                    effective_action = "REVISE_REJECTED_EMPIRICAL"
                else:
                    # 6b. Re-evaluate revised candidate with Critic for genuine post-refinement scoring
                    rev_decision = critic_service.evaluate(
                        prompt=prompt,
                        response_text=refined_candidate,
                        task_domain=domain,
                        context=context,
                        code_verifications=rev_code_verifs,
                        is_optional=False,
                    )

                    # 6c. Regression Guard: Ensure revision actually beats or matches initial score
                    regression_tolerance = getattr(self.config, "REGRESSION_SCORE_TOLERANCE", 0.0)
                    if rev_decision.decision != "INCONCLUSIVE" and rev_decision.score < (critic_decision.score - regression_tolerance):
                        logger.warning(
                            f"[MSIE] Regression detected: revised score {rev_decision.score:.1f} < initial {critic_decision.score:.1f}; rolling back to candidate."
                        )
                        final_text = candidate_response
                        final_score = critic_decision.score
                        effective_action = "REVISE_REJECTED_REGRESSION"
                    else:
                        final_text = refined_candidate
                        was_refined = True
                        revisions_taken = 1
                        if rev_decision.decision != "INCONCLUSIVE":
                            final_score = rev_decision.score
                        else:
                            rubric = get_rubric(domain)
                            final_score = max(critic_decision.score, rubric.pass_threshold)
                        effective_action = "REVISE_SUCCESS"
            else:
                # Refinement failed (timeout or empty output); safely retain candidate with original score
                final_text = candidate_response
                final_score = critic_decision.score
                effective_action = "REVISE_FAILED"

        total_elapsed = round(time.time() - t0, 3)

        metadata = {
            "evaluated": True,
            "action": effective_action,
            "domain": domain.value,
            "initial_score": critic_decision.score,
            "final_score": round(final_score, 2),
            "refined": was_refined,
            "revisions_count": revisions_taken,
            "critic_latency_sec": critic_decision.latency_sec,
            "total_msie_latency_sec": total_elapsed,
            "empirical_override": assessment.is_empirical_override,
            "summary": assessment.effective_summary,
            "issues_count": len(critic_decision.issues),
        }

        return final_text, metadata


# Singleton instance
msie_orchestrator = MSIEOrchestrator()
