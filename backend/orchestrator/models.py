"""Structured Pydantic interfaces for Mark's Central Orchestrator (Phase 1)."""

from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field


class OrchestratorTaskClass(str, Enum):
    SIMPLE_QUESTION = "simple_question"
    TECHNICAL_EXPLANATION = "technical_explanation"
    RESEARCH = "research"
    COMPLEX_RESEARCH = "complex_research"
    MULTI_SOURCE_VERIFICATION = "multi_source_verification"
    PLANNING = "planning"
    WORKSPACE_CODING = "workspace_coding"
    END_TO_END_DEVELOPMENT = "end_to_end_development"
    FAILURE_RECOVERY = "failure_recovery"
    CHECKPOINT_RECOVERY = "checkpoint_recovery"
    PDF_DOCUMENT = "pdf_document"
    VOICE_CONVERSATION = "voice_conversation"


class TaskComplexity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class WorkflowRoute(str, Enum):
    DIRECT_RESPONSE = "direct_response"
    RESEARCH_RESPONSE = "research_response"
    PLAN_ONLY = "plan_only"
    AGENTIC_WORKFLOW = "agentic_workflow"


class OrchestratorDecision(BaseModel):
    task_class: OrchestratorTaskClass
    complexity: TaskComplexity
    route: WorkflowRoute
    needs_research: bool = False
    needs_planning: bool = False
    needs_execution: bool = False
    needs_verification: bool = False
    skip_external_critic: bool = False
    required_agents: List[str] = Field(default_factory=list)
    rationale: str = ""
    orchestrator_model: str = "deterministic"
    orchestrator_model_calls: int = 0
