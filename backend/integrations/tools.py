"""Registers Module I (Gmail & Google Calendar) tools into OperatorToolRegistry."""

from pydantic import BaseModel, Field

from backend.integrations.google_workspace import google_workspace_client
from backend.operator_core.permissions import PermissionScope
from backend.operator_core.tool_registry import ToolDefinition, operator_tool_registry


class EmptyAuthArgs(BaseModel):
    pass


class EmailListArgs(BaseModel):
    query: str = ""
    max_results: int = Field(default=10, ge=1, le=50)


class DraftEmailArgs(BaseModel):
    to: str = Field(..., min_length=3)
    subject: str = Field(..., min_length=1)
    body: str = Field(..., min_length=1)
    thread_id: str = ""


class SendEmailArgs(BaseModel):
    to: str = Field(..., min_length=3)
    subject: str = Field(..., min_length=1)
    body: str = Field(..., min_length=1)


class CalendarListArgs(BaseModel):
    days_ahead: int = Field(default=7, ge=1, le=60)


class CreateEventArgs(BaseModel):
    summary: str = Field(..., min_length=1)
    start_iso: str = Field(..., min_length=10)
    end_iso: str = Field(..., min_length=10)
    description: str = ""


def register_integration_tools() -> None:
    operator_tool_registry.register(ToolDefinition(
        name="google.authorize",
        category="integrations",
        description="Run interactive OAuth2 login for Gmail & Google Calendar using config/google_credentials.json.",
        scope=PermissionScope.ROUTINE_EMAIL_READ.value,
        args_schema=EmptyAuthArgs,
        requires_active_session=True,
        handler=lambda _a: google_workspace_client.authorize_interactive(),
    ))
    operator_tool_registry.register(ToolDefinition(
        name="email.list",
        category="integrations",
        description="Read and summarize recent or matching Gmail messages, extracting deadlines and attachments.",
        scope=PermissionScope.ROUTINE_EMAIL_READ.value,
        args_schema=EmailListArgs,
        handler=lambda a: google_workspace_client.list_and_summarize_emails(a.query, a.max_results),
    ))
    operator_tool_registry.register(ToolDefinition(
        name="email.draft_reply",
        category="integrations",
        description="Create a Gmail draft reply without sending.",
        scope=PermissionScope.ROUTINE_EMAIL_READ.value,
        args_schema=DraftEmailArgs,
        handler=lambda a: google_workspace_client.draft_reply(a.to, a.subject, a.body, a.thread_id),
    ))
    operator_tool_registry.register(ToolDefinition(
        name="email.send",
        category="integrations",
        description="Send an external email via Gmail (requires user confirmation).",
        scope=PermissionScope.SENSITIVE_EXTERNAL_EMAIL.value,
        args_schema=SendEmailArgs,
        handler=lambda a: google_workspace_client.send_email(a.to, a.subject, a.body),
    ))
    operator_tool_registry.register(ToolDefinition(
        name="calendar.list_events",
        category="integrations",
        description="List upcoming Google Calendar events and detect scheduling conflicts.",
        scope=PermissionScope.ROUTINE_CALENDAR_MANAGE.value,
        args_schema=CalendarListArgs,
        handler=lambda a: google_workspace_client.list_calendar_events(a.days_ahead),
    ))
    operator_tool_registry.register(ToolDefinition(
        name="calendar.create_event",
        category="integrations",
        description="Create an event on Google Calendar.",
        scope=PermissionScope.ROUTINE_CALENDAR_MANAGE.value,
        args_schema=CreateEventArgs,
        handler=lambda a: google_workspace_client.create_calendar_event(a.summary, a.start_iso, a.end_iso, a.description),
    ))
