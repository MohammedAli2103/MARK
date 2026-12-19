"""Registers Module J (Notifications & Daily Briefing) tools into OperatorToolRegistry."""

from pydantic import BaseModel, Field

from backend.notifications.briefing import briefing_generator
from backend.notifications.manager import notification_manager
from backend.operator_core.permissions import PermissionScope
from backend.operator_core.tool_registry import ToolDefinition, operator_tool_registry


class NotifyArgs(BaseModel):
    title: str = Field(..., min_length=1, max_length=180)
    message: str = Field(..., min_length=1, max_length=1200)
    category: str = "info"
    severity: str = "normal"
    send_desktop_toast: bool = True


class BriefingArgs(BaseModel):
    notify_user: bool = False


def register_notification_tools() -> None:
    operator_tool_registry.register(ToolDefinition(
        name="notify.send",
        category="notifications",
        description="Send an in-chat and Windows desktop notification.",
        scope=PermissionScope.ROUTINE_NOTIFY.value,
        args_schema=NotifyArgs,
        handler=lambda a: {
            "success": True,
            "verified": True,
            "notification": notification_manager.notify(
                a.title, a.message, category=a.category, severity=a.severity, send_desktop_toast=a.send_desktop_toast
            ),
            "summary": f"Notification dispatched: {a.title}",
        },
    ))
    operator_tool_registry.register(ToolDefinition(
        name="briefing.generate",
        category="notifications",
        description="Generate Mark 2.0's daily briefing (schedule, emails, deadlines, overdue, priorities, completed work).",
        scope=PermissionScope.ROUTINE_NOTIFY.value,
        args_schema=BriefingArgs,
        handler=lambda a: _run_briefing(a.notify_user),
    ))


def _run_briefing(notify_user: bool) -> dict:
    res = briefing_generator.generate()
    if notify_user:
        notification_manager.notify("Mark 2.0 Daily Briefing", res["summary"], category="briefing", send_desktop_toast=True)
    return res
