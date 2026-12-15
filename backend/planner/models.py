"""Pydantic schemas for validated structured execution plans (Phase 3.2)."""

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, model_validator


class PlannerTaskType(str, Enum):
    RESEARCH = "research"
    ANALYZE = "analyze"
    DESIGN = "design"
    WRITE_FILE = "write_file"
    EDIT_FILE = "edit_file"
    RUN_COMMAND = "run_command"
    VERIFY = "verify"
    SYNTHESIZE = "synthesize"


class AssignedAgent(str, Enum):
    ORCHESTRATOR = "orchestrator"
    RESEARCH_AGENT = "research_agent"
    PLANNER = "planner"
    QWEN_EXECUTOR = "qwen_executor"
    VERIFIER = "verifier"


class ExecutionTaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    AWAITING_REVIEW = "awaiting_review"
    COMPLETED = "completed"
    FAILED = "failed"
    REJECTED = "rejected"
    SKIPPED = "skipped"


class PlannerDecisionStatus(str, Enum):
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    PLAN_REVISION_REQUIRED = "PLAN_REVISION_REQUIRED"


class RetryPolicy(BaseModel):
    max_retries: int = Field(default=2, ge=0, le=5)
    retry_on_transient: bool = True
    allow_replan: bool = True
    irreversible: bool = False


class PlannedTask(BaseModel):
    task_id: str
    description: str
    task_type: PlannerTaskType
    assigned_agent: AssignedAgent
    dependencies: List[str] = Field(default_factory=list)
    required_inputs: List[str] = Field(default_factory=list)
    expected_outputs: List[str] = Field(default_factory=list)
    instructions: str
    success_criteria: str
    objective: str = ""
    verification_procedure: str = ""
    relevant_files: List[str] = Field(default_factory=list)
    retry_policy: RetryPolicy = Field(default_factory=RetryPolicy)
    status: ExecutionTaskStatus = ExecutionTaskStatus.PENDING
    target_files: List[str] = Field(default_factory=list)
    files_to_read: List[str] = Field(default_factory=list)
    files_to_create: List[str] = Field(default_factory=list)
    files_to_modify: List[str] = Field(default_factory=list)
    expected_imports: List[str] = Field(default_factory=list)
    expected_exports: List[str] = Field(default_factory=list)
    required_dependencies: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ExecutionPlan(BaseModel):
    plan_id: str
    plan_version: int = 1
    objective: str
    plan_summary: str = ""
    project_architecture: str = ""
    technologies: List[str] = Field(default_factory=list)
    risks: List[str] = Field(default_factory=list)
    expected_outcome: str = ""
    needs_additional_research: bool = False
    additional_research_queries: List[str] = Field(default_factory=list)
    tasks: List[PlannedTask] = Field(default_factory=list)
    assumptions: List[str] = Field(default_factory=list)
    model_used: str = ""
    used_fallback: bool = False
    fallback_reason: str = ""
    reduced_capabilities: bool = False

    @model_validator(mode="after")
    def validate_dag(self) -> "ExecutionPlan":
        ids = {t.task_id for t in self.tasks}
        if len(ids) != len(self.tasks):
            raise ValueError("Duplicate task_id found in ExecutionPlan")
        for t in self.tasks:
            for dep in t.dependencies:
                if dep not in ids:
                    raise ValueError(f"Task '{t.task_id}' depends on unknown task '{dep}'")
                if dep == t.task_id:
                    raise ValueError(f"Task '{t.task_id}' cannot depend on itself")

        # Topological cycle detection
        visited: Dict[str, int] = {}

        def _visit(tid: str, adj: Dict[str, List[str]]) -> None:
            state = visited.get(tid, 0)
            if state == 1:
                raise ValueError(f"Dependency cycle detected involving '{tid}'")
            if state == 2:
                return
            visited[tid] = 1
            for nxt in adj.get(tid, []):
                _visit(nxt, adj)
            visited[tid] = 2

        adj = {t.task_id: t.dependencies for t in self.tasks}
        for t in self.tasks:
            _visit(t.task_id, adj)
        return self

    def format_markdown(self) -> str:
        lines = [f"## Execution Plan: {self.objective}", ""]
        if self.plan_summary:
            lines.append(self.plan_summary)
            lines.append("")
        lines.append("| Task ID | Type | Agent | Dependencies | Success Criteria |")
        lines.append("|---|---|---|---|---|")
        for t in self.tasks:
            deps = ", ".join(t.dependencies) if t.dependencies else "None"
            lines.append(
                f"| `{t.task_id}` | `{t.task_type.value}` | `{t.assigned_agent.value}` | {deps} | {t.success_criteria} |"
            )
        lines.append("")
        for t in self.tasks:
            lines.append(f"### {t.task_id}: {t.description}")
            lines.append(f"- **Instructions**: {t.instructions}")
            lines.append(f"- **Expected Outputs**: {', '.join(t.expected_outputs) or 'Task output'}")
            lines.append(f"- **Success Criteria**: {t.success_criteria}")
            lines.append("")
        return "\n".join(lines)


class TaskExecutionReport(BaseModel):
    task_id: str
    attempt: int = 1
    success: bool
    files_created: List[str] = Field(default_factory=list)
    files_modified: List[str] = Field(default_factory=list)
    files_deleted: List[str] = Field(default_factory=list)
    files_inspected: List[str] = Field(default_factory=list)
    inspected_evidence: List[Dict[str, Any]] = Field(default_factory=list)
    commands_executed: List[Dict[str, Any]] = Field(default_factory=list)
    dependencies_added: List[str] = Field(default_factory=list)
    implementation_summary: str = ""
    remaining_issues: List[str] = Field(default_factory=list)
    deviations: List[str] = Field(default_factory=list)
    error: str = ""
    config_validation: Optional[Dict[str, Any]] = None
    contract_validation: Optional[Dict[str, Any]] = None
    build_verification: Optional[Dict[str, Any]] = None
    coder_model: str = "ollama:qwen2.5-coder:7b"
    duration_sec: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tokens_per_second: float = 0.0


class PlannerReviewDecision(BaseModel):
    status: PlannerDecisionStatus
    task_id: str
    plan_version: int = 1
    summary: str = ""
    problems: List[str] = Field(default_factory=list)
    evidence: List[str] = Field(default_factory=list)
    required_corrections: List[str] = Field(default_factory=list)
    relevant_files: List[str] = Field(default_factory=list)
    additional_tests_required: List[str] = Field(default_factory=list)
    revision_reason: str = ""
    affected_task_ids: List[str] = Field(default_factory=list)
    revised_tasks: List[PlannedTask] = Field(default_factory=list)
    valid_approved_tasks: List[str] = Field(default_factory=list)
    reviewer_model: str = "ollama:qwen3.5:4b"
    duration_sec: float = 0.0
