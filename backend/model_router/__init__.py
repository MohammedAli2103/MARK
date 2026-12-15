"""
Intelligent Model Router Subsystem for Mark.
"""

from backend.model_router.fallback import ModelFallbackHandler, fallback_handler
from backend.model_router.model_health import ModelHealthManager, model_health
from backend.model_router.model_registry import ModelFamily, ModelProfile, ModelRegistry, model_registry
from backend.model_router.router import ModelRouter, model_router
from backend.model_router.routing_policy import ModelRouteDecision, RoutingPolicy, routing_policy
from backend.model_router.task_classifier import TaskClassifier, TaskType, task_classifier
from backend.model_router.truncation_handler import TruncationAnalysis, TruncationHandler, truncation_handler

__all__ = [
    "ModelFallbackHandler",
    "ModelFamily",
    "ModelHealthManager",
    "ModelProfile",
    "ModelRegistry",
    "ModelRouteDecision",
    "ModelRouter",
    "RoutingPolicy",
    "TaskClassifier",
    "TaskType",
    "TruncationAnalysis",
    "TruncationHandler",
    "fallback_handler",
    "model_health",
    "model_registry",
    "model_router",
    "routing_policy",
    "task_classifier",
    "truncation_handler",
]
