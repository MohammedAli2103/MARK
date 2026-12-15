"""
Mark Self-Improvement Engine (MSIE).

Production-grade external quality evaluation, task-specific rubrics,
empirical verification bridge, targeted local refinement, persistent quality memory,
and free-only financial safety guardrails.
"""

from backend.msie.config import msie_config, MSIEConfig
from backend.msie.security import SecretRedactor, redact_sensitive_content
from backend.msie.usage_manager import usage_manager, GroqUsageManager
from backend.msie.rubrics import (
    TaskDomain,
    QualityRubric,
    TASK_RUBRICS,
    map_task_to_domain,
    get_rubric,
)
from backend.msie.critic_service import (
    critic_service,
    QualityCriticService,
    QualityDecision,
    QualityIssue,
)
from backend.msie.decision_engine import (
    decision_engine,
    QualityDecisionEngine,
    FinalQualityAssessment,
)
from backend.msie.verification_bridge import verification_bridge, VerificationBridge
from backend.msie.learning_memory import (
    quality_learning_memory,
    QualityLearningMemory,
    QualityLesson,
)
from backend.msie.telemetry import quality_telemetry, QualityTelemetry
from backend.msie.refinement_engine import refinement_engine, RefinementEngine
from backend.msie.orchestrator import msie_orchestrator, MSIEOrchestrator

__all__ = [
    "msie_config",
    "MSIEConfig",
    "SecretRedactor",
    "redact_sensitive_content",
    "usage_manager",
    "GroqUsageManager",
    "TaskDomain",
    "QualityRubric",
    "TASK_RUBRICS",
    "map_task_to_domain",
    "get_rubric",
    "critic_service",
    "QualityCriticService",
    "QualityDecision",
    "QualityIssue",
    "decision_engine",
    "QualityDecisionEngine",
    "FinalQualityAssessment",
    "verification_bridge",
    "VerificationBridge",
    "quality_learning_memory",
    "QualityLearningMemory",
    "QualityLesson",
    "quality_telemetry",
    "QualityTelemetry",
    "refinement_engine",
    "RefinementEngine",
    "msie_orchestrator",
    "MSIEOrchestrator",
]
