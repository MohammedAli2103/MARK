"""
Mark Output Assurance System (MOAS) - Formal Response Lifecycle & Status Models.
Implements the 9-stage response lifecycle and final quality assurance states.
"""

from dataclasses import dataclass, field
from enum import Enum
import time
from typing import Any, Dict, List, Optional


class LifecycleStage(str, Enum):
    REQUEST_RECEIVED = "REQUEST_RECEIVED"
    CONTEXT_ASSEMBLED = "CONTEXT_ASSEMBLED"
    RESPONSE_GENERATING = "RESPONSE_GENERATING"
    RESPONSE_ASSEMBLED = "RESPONSE_ASSEMBLED"
    COMPLETENESS_CHECK = "COMPLETENESS_CHECK"
    VERIFICATION = "VERIFICATION"
    QUALITY_DECISION = "QUALITY_DECISION"
    FINAL_RESPONSE = "FINAL_RESPONSE"
    DELIVERY_CONFIRMED = "DELIVERY_CONFIRMED"


class AssuranceStatus(str, Enum):
    VERIFIED = "VERIFIED"
    VERIFIED_WITH_LIMITATIONS = "VERIFIED_WITH_LIMITATIONS"
    UNVERIFIED = "UNVERIFIED"
    INCOMPLETE = "INCOMPLETE"
    FAILED = "FAILED"
    BLOCKED = "BLOCKED"


@dataclass
class StageTransition:
    stage: LifecycleStage
    timestamp: float = field(default_factory=time.time)
    note: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ResponseLifecycle:
    """Tracks the complete lifecycle history of a user request and Mark's response."""
    response_id: str
    user_prompt: str
    created_at: float = field(default_factory=time.time)
    current_stage: LifecycleStage = LifecycleStage.REQUEST_RECEIVED
    assurance_status: AssuranceStatus = AssuranceStatus.UNVERIFIED
    stages_traversed: List[StageTransition] = field(default_factory=list)
    completeness_passed: bool = False
    completeness_reason: Optional[str] = None
    verification_results: List[Dict[str, Any]] = field(default_factory=list)
    math_verifications: List[Dict[str, Any]] = field(default_factory=list)
    fact_verifications: Optional[Dict[str, Any]] = None
    code_verifications: List[Dict[str, Any]] = field(default_factory=list)
    msie_metadata: Optional[Dict[str, Any]] = None
    critic_score: Optional[float] = None
    is_empirical_verified: bool = False
    delivery_confirmed: bool = False
    delivery_timestamp: Optional[float] = None
    limitations: List[str] = field(default_factory=list)

    def transition_to(self, stage: LifecycleStage, note: str = "", metadata: Optional[Dict[str, Any]] = None):
        """Records a formal stage transition."""
        self.current_stage = stage
        self.stages_traversed.append(StageTransition(
            stage=stage,
            timestamp=time.time(),
            note=note,
            metadata=metadata or {},
        ))

    def to_status_dict(self) -> Dict[str, Any]:
        """Provides frontend/API status representation."""
        return {
            "response_id": self.response_id,
            "lifecycle_stage": self.current_stage.value,
            "assurance_status": self.assurance_status.value,
            "completeness_passed": self.completeness_passed,
            "is_empirical_verified": self.is_empirical_verified,
            "delivery_confirmed": self.delivery_confirmed,
            "limitations": self.limitations,
            "critic_score": self.critic_score,
            "duration_sec": round(time.time() - self.created_at, 3),
        }
