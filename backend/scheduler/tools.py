"""Registers Module H (Scheduler & Startup) tools into OperatorToolRegistry."""

from typing import Any, Dict, Optional
from pydantic import BaseModel, Field

from backend.operator_core.permissions import PermissionScope
from backend.operator_core.task_manager import parse_deadline
from backend.operator_core.tool_registry import ToolDefinition, operator_tool_registry
from backend.scheduler.worker import background_scheduler


class CreateJobArgs(BaseModel):
    name: str = Field(..., min_length=1, max_length=180)
    when: str = ""
    run_at_ts: Optional[float] = None
    trigger_type: str = "once"
    job_type: str = "operator_instruction"
    instruction: str = ""
    requires_active_session: bool = False
    hour: Optional[int] = None
    minute: Optional[int] = None
    interval_seconds: Optional[int] = None


class EmptyArgs(BaseModel):
    pass


class StartupArgs(BaseModel):
    enable: bool = True


def register_scheduler_tools() -> None:
    operator_tool_registry.register(ToolDefinition(
        name="scheduler.create_job",
        category="scheduler",
        description="Schedule a persistent one-time, interval, or cron background job that survives restarts.",
        scope=PermissionScope.ROUTINE_SCHEDULE.value,
        args_schema=CreateJobArgs,
        handler=lambda a: _handle_create_job(a),
    ))
    operator_tool_registry.register(ToolDefinition(
        name="scheduler.list_jobs",
        category="scheduler",
        description="List all persisted scheduled background jobs and their next run times.",
        scope=PermissionScope.ROUTINE_SCHEDULE.value,
        args_schema=EmptyArgs,
        handler=lambda _a: {
            "success": True,
            "verified": True,
            "jobs": background_scheduler.list_jobs(),
            "summary": f"{len(background_scheduler.list_jobs())} persisted scheduled job(s).",
        },
    ))
    operator_tool_registry.register(ToolDefinition(
        name="scheduler.windows_startup",
        category="scheduler",
        description="Enable or disable launching Mark 2.0 automatically when Windows starts.",
        scope=PermissionScope.ROUTINE_SCHEDULE.value,
        args_schema=StartupArgs,
        handler=lambda a: background_scheduler.register_windows_startup(a.enable),
    ))


def _handle_create_job(a: CreateJobArgs) -> Dict[str, Any]:
    tt = a.trigger_type.lower().strip()
    spec: Dict[str, Any] = {}
    if a.run_at_ts:
        spec["run_at_ts"] = a.run_at_ts
    elif a.when:
        if "every day" in a.when.lower() or "every morning" in a.when.lower():
            tt = "cron"
            spec["hour"] = a.hour if a.hour is not None else 8
            spec["minute"] = a.minute if a.minute is not None else 0
        else:
            ts, _ = parse_deadline(a.when)
            if ts:
                spec["run_at_ts"] = ts
            else:
                spec["when"] = a.when
    if a.interval_seconds:
        tt = "interval"
        spec["seconds"] = a.interval_seconds
    if a.hour is not None and tt == "cron":
        spec["hour"] = a.hour
        spec["minute"] = a.minute or 0

    job = background_scheduler.schedule_job(
        name=a.name,
        job_type=a.job_type,
        trigger_type=tt,
        trigger_spec=spec,
        payload={"instruction": a.instruction or a.name, "message": a.instruction or a.name},
        requires_active_session=a.requires_active_session,
    )
    persisted = background_scheduler.get_job(job["job_id"]) is not None
    return {
        "success": persisted,
        "verified": persisted,
        "job": job,
        "summary": f"Scheduled persistent job '{job['name']}' (ID: `{job['job_id']}`, next run: `{job.get('next_run_iso', 'pending')}`).",
    }
