"""
Modular HTTP API Router for Mark 2.0 Operator, Tasks, Memory, Permissions,
Notifications, Briefing, and Scheduler endpoints.
"""

import json
import logging
from typing import Any, Callable, Dict, Optional
from urllib.parse import parse_qs, urlparse

from backend.memory.conversation_manager import conversation_manager
from backend.memory.personal_memory import personal_memory
from backend.operator_core.engine import operator_engine
from backend.operator_core.permissions import permission_manager
from backend.operator_core.task_manager import personal_task_manager
from backend.operator_core.tool_registry import operator_tool_registry

logger = logging.getLogger("Mark.API.OperatorRouter")


def _read_json_body(handler: Any, max_bytes: int = 200_000) -> Optional[Dict[str, Any]]:
    try:
        length = int(handler.headers.get("Content-Length", "0"))
    except ValueError:
        handler.respond(400, {"error": "Invalid Content-Length"})
        return None
    if length < 0 or length > max_bytes:
        handler.respond(400, {"error": "Invalid request payload size"})
        return None
    if length == 0:
        return {}
    try:
        raw = handler.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            handler.respond(400, {"error": "JSON body must be an object"})
            return None
        return data
    except Exception:
        handler.respond(400, {"error": "Invalid JSON body"})
        return None


def handle_operator_api(
    handler: Any,
    method: str,
    auth_check: Callable[[Any], bool],
) -> bool:
    """
    Handles Mark 2.0 REST routes. Returns True if the request was handled, False otherwise.
    """
    parsed = urlparse(handler.path)
    path = parsed.path
    query = parse_qs(parsed.query)

    prefixes = (
        "/api/operator/",
        "/api/tasks",
        "/api/memory",
        "/api/history",
        "/api/notifications",
        "/api/briefing",
        "/api/scheduler",
        "/api/calendar",
        "/api/desktop",
        "/api/browser",
        "/api/files",
        "/api/models",
        "/api/activity",
        "/api/settings",
        "/api/system/memory",
    )
    if not any(path == p.rstrip("/") or path.startswith(p) for p in prefixes):
        return False

    # Let existing /api/tasks/status remain handled by app.py if exact match
    if path == "/api/tasks/status":
        return False

    if not auth_check(handler):
        handler.respond(403, {"error": "Forbidden"})
        return True

    operator_engine.ensure_tools_registered()

    from backend.api.ui_endpoints import handle_ui_endpoints
    if handle_ui_endpoints(handler, path, method, query, _read_json_body):
        return True

    # -------------------- HISTORY --------------------
    if path == "/api/history" and method == "GET":
        handler.respond(200, {"turns": conversation_manager.get_raw_history()})
        return True

    # -------------------- PERSONAL MEMORY --------------------
    if path == "/api/memory" and method == "GET":
        cat = (query.get("category", [None])[0])
        q_str = (query.get("q", [""])[0])
        items = personal_memory.search_memories(q_str) if q_str else personal_memory.list_memories(category=cat)
        handler.respond(200, {"memories": [m.to_dict() for m in items]})
        return True

    if path == "/api/memory" and method == "POST":
        body = _read_json_body(handler)
        if body is None:
            return True
        content = str(body.get("content", "")).strip()
        if not content:
            handler.respond(400, {"error": "content is required"})
            return True
        item = personal_memory.remember(
            content=content,
            category=str(body.get("category", "fact")),
            key_text=str(body.get("key_text", "")),
            source="api",
        )
        handler.respond(201, {"memory": item.to_dict()})
        return True

    if path.startswith("/api/memory/") and method == "DELETE":
        mem_id = path[len("/api/memory/"):].strip("/")
        ok = personal_memory.forget(mem_id)
        handler.respond(200 if ok else 404, {"deleted": ok, "memory_id": mem_id})
        return True

    # -------------------- PERSONAL TASKS (MODULE B) --------------------
    if path == "/api/tasks/analysis" and method == "GET":
        handler.respond(200, personal_task_manager.analyze_responsibilities())
        return True

    if path == "/api/tasks" and method == "GET":
        status = query.get("status", [None])[0]
        include_completed = query.get("include_completed", ["true"])[0].lower() in ("1", "true", "yes")
        tasks = personal_task_manager.list_tasks(status=status, include_completed=include_completed)
        handler.respond(200, {
            "tasks": [t.to_dict() for t in tasks],
            "analysis": personal_task_manager.analyze_responsibilities(),
        })
        return True

    if path == "/api/tasks" and method == "POST":
        body = _read_json_body(handler)
        if body is None:
            return True
        title = str(body.get("title", "")).strip()
        if not title:
            handler.respond(400, {"error": "title is required"})
            return True
        task = personal_task_manager.create_task(
            title=title,
            description=str(body.get("description", "")),
            deadline=body.get("deadline"),
            deadline_ts=body.get("deadline_ts"),
            priority=str(body.get("priority", "medium")),
            status=str(body.get("status", "pending")),
            dependencies=body.get("dependencies"),
            related_tasks=body.get("related_tasks"),
            tags=body.get("tags"),
            source="api",
        )
        handler.respond(201, {"task": task.to_dict()})
        return True

    if path.startswith("/api/tasks/") and method == "PUT":
        tid = path[len("/api/tasks/"):].strip("/")
        body = _read_json_body(handler)
        if body is None:
            return True
        if body.get("status") == "completed":
            updated, _ = personal_task_manager.complete_task(tid, str(body.get("completion_info", "")))
        else:
            updated = personal_task_manager.update_task(
                tid,
                title=body.get("title"),
                description=body.get("description"),
                deadline=body.get("deadline"),
                deadline_ts=body.get("deadline_ts"),
                priority=body.get("priority"),
                status=body.get("status"),
                progress=body.get("progress"),
                completion_info=body.get("completion_info"),
                reminders=body.get("reminders"),
                dependencies=body.get("dependencies"),
                related_tasks=body.get("related_tasks"),
            )
        if not updated:
            handler.respond(404, {"error": "Task not found"})
            return True
        handler.respond(200, {"task": updated.to_dict()})
        return True

    if path.startswith("/api/tasks/") and method == "DELETE":
        tid = path[len("/api/tasks/"):].strip("/")
        ok = personal_task_manager.delete_task(tid)
        handler.respond(200 if ok else 404, {"deleted": ok, "task_id": tid})
        return True

    # -------------------- OPERATOR ENGINE & CONTROLS --------------------
    if path == "/api/operator/status" and method == "GET":
        ctrl = permission_manager.get_control_status()
        ctrl["registered_tools"] = len(operator_tool_registry.list_tools())
        ctrl["recent_runs"] = operator_engine.list_runs(limit=10)
        handler.respond(200, ctrl)
        return True

    if path == "/api/operator/tools" and method == "GET":
        handler.respond(200, {"tools": operator_tool_registry.list_tools()})
        return True

    if path == "/api/operator/audit" and method == "GET":
        run_id = query.get("run_id", [None])[0]
        limit = int(query.get("limit", ["50"])[0])
        handler.respond(200, {"audit": permission_manager.get_audit_log(limit=limit, run_id=run_id)})
        return True

    if path == "/api/operator/runs" and method == "GET":
        handler.respond(200, {"runs": operator_engine.list_runs(limit=30)})
        return True

    if path.startswith("/api/operator/runs/") and method == "GET":
        rid = path[len("/api/operator/runs/"):].strip("/")
        run = operator_engine.get_run(rid)
        if not run:
            handler.respond(404, {"error": "Run not found"})
            return True
        handler.respond(200, {"run": run})
        return True

    if path == "/api/operator/run" and method == "POST":
        body = _read_json_body(handler)
        if body is None:
            return True
        tool_name = body.get("tool_name")
        if tool_name:
            outcome = operator_tool_registry.execute(
                str(tool_name),
                body.get("args") or {},
                approved=bool(body.get("approved", False)),
            )
            handler.respond(200 if outcome.success else (202 if outcome.requires_approval else 400), outcome.to_dict())
            return True
        instruction = str(body.get("instruction", "")).strip()
        if not instruction:
            handler.respond(400, {"error": "instruction or tool_name is required"})
            return True
        decision = operator_engine.classify_and_plan(instruction)
        if decision.clarification_needed:
            handler.respond(200, {"status": "clarification_needed", "reply": decision.clarification_question})
            return True
        if decision.direct_reply:
            handler.respond(200, {"status": "completed", "intent": decision.intent, "reply": decision.direct_reply})
            return True
        if not decision.steps:
            handler.respond(400, {"error": "No actionable operator workflow detected for this instruction."})
            return True
        if bool(body.get("background", False)):
            rid = operator_engine.start_background_run(instruction, decision.steps, intent=decision.intent)
            handler.respond(202, {"status": "accepted", "run_id": rid, "steps": [s.to_dict() for s in decision.steps]})
            return True
        res = operator_engine.execute_steps(instruction, decision.steps, intent=decision.intent)
        handler.respond(200, res)
        return True

    if path == "/api/operator/pause" and method == "POST":
        body = _read_json_body(handler) or {}
        st = permission_manager.set_paused(True, str(body.get("reason", "Paused via API")))
        handler.respond(200, st)
        return True

    if path == "/api/operator/resume" and method == "POST":
        st = permission_manager.set_paused(False, "")
        handler.respond(200, st)
        return True

    if path == "/api/operator/emergency-stop" and method == "POST":
        body = _read_json_body(handler) or {}
        st = permission_manager.trigger_emergency_stop(str(body.get("reason", "User emergency stop")))
        handler.respond(200, st)
        return True

    if path == "/api/operator/emergency-clear" and method == "POST":
        st = permission_manager.clear_emergency_stop()
        handler.respond(200, st)
        return True

    if path == "/api/operator/permissions" and method == "GET":
        handler.respond(200, {"policies": permission_manager.get_all_policies()})
        return True

    if path == "/api/operator/permissions" and method == "POST":
        body = _read_json_body(handler)
        if body is None:
            return True
        scope = str(body.get("scope", "")).strip()
        policy = str(body.get("policy", "")).strip()
        if not scope or not policy:
            handler.respond(400, {"error": "scope and policy are required"})
            return True
        try:
            updated = permission_manager.set_policy(scope, policy, str(body.get("notes", "")))
            handler.respond(200, updated)
        except ValueError as exc:
            handler.respond(400, {"error": str(exc)})
        return True

    if path == "/api/operator/approvals" and method == "GET":
        status = query.get("status", [None])[0]
        handler.respond(200, {"approvals": permission_manager.list_approvals(status=status)})
        return True

    if path.startswith("/api/operator/approvals/") and method == "POST":
        apr_id = path[len("/api/operator/approvals/"):].strip("/")
        body = _read_json_body(handler) or {}
        approved = bool(body.get("approved", False))
        resolved = permission_manager.resolve_approval(apr_id, approved=approved)
        if not resolved:
            handler.respond(404, {"error": "Approval request not found"})
            return True
        resp_payload: Dict[str, Any] = {"approval": resolved}
        if approved and resolved.get("run_id"):
            run = operator_engine.get_run(resolved["run_id"])
            if run:
                resumed = operator_engine.resume_run(
                    resolved["run_id"],
                    approved_step_index=int(run.get("current_step_index", 0)),
                )
                resp_payload["resumed_run"] = resumed
        elif approved and resolved.get("tool_name"):
            outcome = operator_tool_registry.execute(
                resolved["tool_name"],
                resolved.get("args") or {},
                approved=True,
            )
            resp_payload["execution"] = outcome.to_dict()
        handler.respond(200, resp_payload)
        return True

    # -------------------- NOTIFICATIONS & BRIEFING --------------------
    if path == "/api/notifications" and method == "GET":
        try:
            from backend.notifications.manager import notification_manager
            unread_only = query.get("unread_only", ["false"])[0].lower() in ("1", "true", "yes")
            handler.respond(200, {"notifications": notification_manager.list_notifications(unread_only=unread_only)})
        except ImportError:
            handler.respond(200, {"notifications": []})
        return True

    if path == "/api/notifications/read" and method == "POST":
        body = _read_json_body(handler) or {}
        try:
            from backend.notifications.manager import notification_manager
            nid = body.get("notification_id")
            if nid:
                notification_manager.mark_read(str(nid))
            else:
                notification_manager.mark_all_read()
            handler.respond(200, {"status": "ok"})
        except ImportError:
            handler.respond(200, {"status": "ok"})
        return True

    if path == "/api/briefing" and method == "GET":
        try:
            from backend.notifications.briefing import briefing_generator
            handler.respond(200, briefing_generator.generate())
        except ImportError:
            handler.respond(200, {
                "analysis": personal_task_manager.analyze_responsibilities(),
                "summary": "Briefing module initializing.",
            })
        return True

    # -------------------- SCHEDULER --------------------
    if path == "/api/scheduler/jobs" and method == "GET":
        try:
            from backend.scheduler.worker import background_scheduler
            handler.respond(200, {"jobs": background_scheduler.list_jobs()})
        except ImportError:
            handler.respond(200, {"jobs": []})
        return True

    if path == "/api/scheduler/jobs" and method == "POST":
        body = _read_json_body(handler)
        if body is None:
            return True
        try:
            from backend.scheduler.worker import background_scheduler
            job = background_scheduler.schedule_job(
                name=str(body.get("name", "Scheduled Task")),
                job_type=str(body.get("job_type", "operator_instruction")),
                trigger_type=str(body.get("trigger_type", "once")),
                trigger_spec=body.get("trigger_spec") or {},
                payload=body.get("payload") or {},
                requires_active_session=bool(body.get("requires_active_session", False)),
            )
            handler.respond(201, {"job": job})
        except Exception as exc:
            handler.respond(400, {"error": str(exc)})
        return True

    if path.startswith("/api/scheduler/jobs/") and method == "DELETE":
        jid = path[len("/api/scheduler/jobs/"):].strip("/")
        try:
            from backend.scheduler.worker import background_scheduler
            ok = background_scheduler.cancel_job(jid)
            handler.respond(200 if ok else 404, {"deleted": ok, "job_id": jid})
        except ImportError:
            handler.respond(404, {"error": "Scheduler unavailable"})
        return True

    return False
