"""
Structured Real-Time Workspace Event Emitter Helper (Phase 2).
Maintains backwards compatibility with existing `stage` subscribers while emitting
canonical dotted `event` names (e.g. `task.started`, `files.read`, `planner.review.approved`)
with task_id, timestamp, and genuine execution metadata.
"""

import time
from typing import Any, Callable, Dict, Optional
import uuid

STAGE_TO_CANONICAL_EVENT: Dict[str, str] = {
    "understanding_request": "agent.started",
    "agent_started": "agent.started",
    "classifying_request": "agent.thinking",
    "generating_plan": "agent.thinking",
    "plan_generated": "agent.thinking",
    "inspecting_workspace": "files.exploring",
    "workspace_inspected": "files.exploring",
    "listing_files": "files.exploring",
    "reading_file": "files.read",
    "creating_file": "files.created",
    "editing_file": "files.modified",
    "deleting_file": "files.deleted",
    "executing_command": "command.started",
    "installing_dependencies": "command.started",
    "running_tests": "command.started",
    "command_output": "command.output",
    "command_completed": "command.completed",
    "command_failed": "command.failed",
    "task_started": "task.started",
    "task_completed": "task.completed",
    "task_failed": "agent.failed",
    "task_rejected": "planner.review.rejected",
    "verification_started": "verification.started",
    "verification_complete": "verification.completed",
    "planner_review_started": "planner.review.started",
    "planner_review_approved": "planner.review.approved",
    "planner_review_rejected": "planner.review.rejected",
    "model_loading": "model.loading",
    "model_unloading": "model.unloading",
    "waiting_for_user": "agent.waiting_for_user",
    "completed": "agent.completed",
    "completed_with_errors": "agent.failed",
    "failed": "agent.failed",
}


def resolve_canonical_event(stage: str, status: str = "", explicit_event: str = "") -> str:
    if explicit_event:
        return explicit_event
    if stage in ("executing_command", "installing_dependencies", "running_tests"):
        if status == "completed":
            return "command.completed"
        if status == "failed":
            return "command.failed"
        return "command.started"
    return STAGE_TO_CANONICAL_EVENT.get(stage, f"agent.{stage}")


def emit_structured_event(
    callback: Optional[Callable[..., None]],
    stage: str,
    message: str,
    *,
    category: str = "agent",
    title: Optional[str] = None,
    status: str = "running",
    details: Optional[Dict[str, Any]] = None,
    event: str = "",
    **extra: Any,
) -> None:
    if not callable(callback):
        return
    canonical = resolve_canonical_event(stage, status=status, explicit_event=event)
    payload: Dict[str, Any] = {
        "event_id": f"evt_{uuid.uuid4().hex[:10]}",
        "type": "agent_step",
        "event": canonical,
        "stage": stage,
        "category": category,
        "title": title or stage.replace("_", " ").title(),
        "message": message,
        "status": status,
        "timestamp": time.time(),
        "task_id": extra.get("task_id", ""),
        "details": details or {},
        **extra,
    }
    try:
        if getattr(callback, "_accepts_event_dict", False):
            callback(payload)
        else:
            callback(stage, message)
    except Exception:
        pass
