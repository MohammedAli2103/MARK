"""
Module J — Daily Briefing Generator for Mark 2.0.
Compiles:
1. Today's schedule (Calendar events + scheduled tasks)
2. Important emails
3. Pending responsibilities
4. Approaching deadlines
5. Overdue tasks
6. Recommended priorities
7. Recently completed work
"""

from datetime import datetime
import logging
from typing import Any, Dict, List

from backend.operator_core.task_manager import personal_task_manager

logger = logging.getLogger("Mark.Notifications.Briefing")


class BriefingGenerator:
    """Produces Mark 2.0's structured daily briefing."""

    def generate(self) -> Dict[str, Any]:
        analysis = personal_task_manager.analyze_responsibilities()
        active_tasks = personal_task_manager.list_tasks(include_completed=False)

        calendar_events: List[Dict[str, Any]] = []
        important_emails: List[Dict[str, Any]] = []
        google_status = "not_configured"
        try:
            from backend.integrations.google_workspace import google_workspace_client
            if google_workspace_client.is_configured():
                google_status = "configured"
                cal = google_workspace_client.list_calendar_events(days_ahead=1)
                if cal.get("success"):
                    calendar_events = cal.get("events", [])
                em = google_workspace_client.list_and_summarize_emails(query="is:unread", max_results=5)
                if em.get("success"):
                    important_emails = em.get("emails", [])
        except Exception as exc:
            google_status = f"error: {exc}"

        lines = [
            f"## Daily Briefing — {datetime.now().strftime('%A, %B %d, %Y')}",
            "",
            "### 1. Today's Schedule",
        ]
        if calendar_events:
            for ev in calendar_events:
                lines.append(f"- **{ev.get('summary', 'Event')}** ({ev.get('start', '')})")
        else:
            lines.append("- No Google Calendar events synced today." if google_status != "configured" else "- No calendar events today.")

        lines.extend(["", "### 2. Important Emails"])
        if important_emails:
            for m in important_emails:
                lines.append(f"- **{m.get('subject', '(No Subject)')}** from `{m.get('from', '')}`")
        else:
            lines.append("- Gmail not configured (`config/google_credentials.json`)." if google_status != "configured" else "- No unread important emails.")

        lines.extend(["", f"### 3. Pending Responsibilities ({len(active_tasks)})"])
        if active_tasks:
            for t in active_tasks[:8]:
                lines.append(f"- **[{t.priority.upper()}] {t.title}** — due `{t.deadline_iso or 'No deadline'}` ({t.progress}%)")
        else:
            lines.append("- No pending tasks.")

        lines.extend(["", f"### 4. Approaching Deadlines ({len(analysis['upcoming'])})"])
        for t in analysis["upcoming"][:6]:
            lines.append(f"- **{t['title']}** — `{t['deadline_iso']}`")
        if not analysis["upcoming"]:
            lines.append("- None within the next 7 days.")

        lines.extend(["", f"### 5. Overdue Tasks ({len(analysis['overdue'])})"])
        for t in analysis["overdue"][:6]:
            lines.append(f"- **{t['title']}** (was due `{t['deadline_iso']}`)")
        if not analysis["overdue"]:
            lines.append("- None overdue.")

        lines.extend(["", "### 6. Recommended Priorities"])
        for s in analysis["recommended_schedule"][:5]:
            lines.append(f"{s['order']}. **{s['title']}** (`{s['priority'].upper()}`) -> {s['suggested_slot']}")
        if not analysis["recommended_schedule"]:
            lines.append("- All caught up.")

        lines.extend(["", f"### 7. Recently Completed Work ({len(analysis['recently_completed'])})"])
        for t in analysis["recently_completed"][:5]:
            lines.append(f"- {t['title']}")
        if not analysis["recently_completed"]:
            lines.append("- No tasks completed in the last 7 days.")

        md = "\n".join(lines)
        return {
            "success": True,
            "verified": True,
            "generated_at": datetime.now().isoformat(),
            "google_status": google_status,
            "calendar_events": calendar_events,
            "important_emails": important_emails,
            "analysis": analysis,
            "briefing_markdown": md,
            "summary": f"Daily briefing ready ({analysis['total_active']} active, {len(analysis['overdue'])} overdue, {len(analysis['upcoming'])} upcoming).",
        }


briefing_generator = BriefingGenerator()
