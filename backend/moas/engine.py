"""
Mark Output Assurance System (MOAS) - Master Engine.
Orchestrates the 9-stage response lifecycle, multi-signal completeness verification,
deterministic verification bridge, and authoritative quality decisions.
"""

import logging
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from backend.moas.lifecycle import (
    AssuranceStatus,
    LifecycleStage,
    ResponseLifecycle,
)
from backend.moas.completeness import CompletenessChecker, CompletenessReport, completeness_checker
from backend.moas.verifier import MOASVerifier, VerificationSummary, moas_verifier
from backend.moas.decision_engine import (
    AssuranceDecision,
    MOASDecisionEngine,
    moas_decision_engine,
)

logger = logging.getLogger("Mark.MOAS.Engine")


class MOASEngine:
    """Master orchestrator for Mark Output Assurance System."""

    def __init__(
        self,
        checker: Optional[CompletenessChecker] = None,
        verifier: Optional[MOASVerifier] = None,
        decision_engine: Optional[MOASDecisionEngine] = None,
    ):
        self.checker = checker or completeness_checker
        self.verifier = verifier or moas_verifier
        self.decision_engine = decision_engine or moas_decision_engine
        self._active_lifecycles: Dict[str, ResponseLifecycle] = {}

    def start_lifecycle(self, response_id: str, user_prompt: str) -> ResponseLifecycle:
        """Initializes a new response lifecycle at REQUEST_RECEIVED."""
        lifecycle = ResponseLifecycle(response_id=response_id, user_prompt=user_prompt)
        lifecycle.transition_to(LifecycleStage.REQUEST_RECEIVED, note="Request accepted by Mark.")
        self._active_lifecycles[response_id] = lifecycle
        return lifecycle

    def get_lifecycle(self, response_id: str) -> Optional[ResponseLifecycle]:
        """Retrieves active lifecycle record."""
        return self._active_lifecycles.get(response_id)

    def process_assurance(
        self,
        lifecycle: ResponseLifecycle,
        text: str,
        finish_reason: str = "stop",
        eval_count: int = 0,
        num_predict: int = 0,
        sources: Optional[List[Dict[str, Any]]] = None,
        code_engine_ref: Optional[Any] = None,
        msie_meta: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, AssuranceDecision]:
        """
        Runs the full assurance pipeline on a candidate or finalized response.
        RESPONSE_ASSEMBLED -> COMPLETENESS_CHECK -> VERIFICATION -> QUALITY_DECISION -> FINAL_RESPONSE.
        """
        # Stage: RESPONSE_ASSEMBLED
        lifecycle.transition_to(LifecycleStage.RESPONSE_ASSEMBLED, note=f"Response generated ({len(text)} chars)")

        # Stage: COMPLETENESS_CHECK
        lifecycle.transition_to(LifecycleStage.COMPLETENESS_CHECK)
        c_report = self.checker.verify(
            text=text,
            finish_reason=finish_reason,
            prompt=lifecycle.user_prompt,
            eval_count=eval_count,
            num_predict=num_predict,
        )
        lifecycle.completeness_passed = c_report.is_complete
        lifecycle.completeness_reason = "; ".join(c_report.issues) if c_report.issues else None

        # Stage: VERIFICATION
        lifecycle.transition_to(LifecycleStage.VERIFICATION)
        v_summary = self.verifier.verify_response(
            text=text,
            user_prompt=lifecycle.user_prompt,
            sources=sources,
            code_engine_ref=code_engine_ref,
        )
        lifecycle.math_verifications = v_summary.math_details
        lifecycle.code_verifications = v_summary.code_details
        lifecycle.fact_verifications = v_summary.fact_details
        lifecycle.is_empirical_verified = v_summary.is_empirically_verified
        lifecycle.limitations = v_summary.limitations

        # Stage: QUALITY_DECISION
        lifecycle.transition_to(LifecycleStage.QUALITY_DECISION)
        critic_score = None
        msie_action = None
        if msie_meta:
            lifecycle.msie_metadata = msie_meta
            critic_score = msie_meta.get("score")
            msie_action = msie_meta.get("action")
            lifecycle.critic_score = critic_score

        decision = self.decision_engine.decide(
            completeness=c_report,
            verification=v_summary,
            msie_action=msie_action,
            critic_score=critic_score,
        )
        lifecycle.assurance_status = decision.status

        # Stage: FINAL_RESPONSE
        lifecycle.transition_to(
            LifecycleStage.FINAL_RESPONSE,
            note=f"Status: {decision.status.value}",
            metadata={"badge": decision.badge_text},
        )

        return text, decision

    def confirm_delivery(self, response_id: str):
        """Marks lifecycle stage as DELIVERY_CONFIRMED."""
        lifecycle = self._active_lifecycles.get(response_id)
        if lifecycle:
            lifecycle.delivery_confirmed = True
            lifecycle.delivery_timestamp = time.time()
            lifecycle.transition_to(LifecycleStage.DELIVERY_CONFIRMED, note="Response successfully sent to client.")


moas_engine = MOASEngine()
