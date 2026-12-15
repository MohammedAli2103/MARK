"""
Operator Permission Engine, Safeguards, Approval Queue, Emergency Stop, and Audit Log.
Enforces scoped autonomy: routine authorized actions run autonomously while sensitive
actions require explicit approval or remain blocked, with full secret redaction.
"""

from dataclasses import dataclass, asdict
from enum import Enum
import json
import logging
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid

from backend.persistence.database import MarkDatabase, mark_db

logger = logging.getLogger("Mark.Operator.Permissions")

SENSITIVE_KEY_MARKERS = ("password", "passwd", "secret", "token", "api_key", "apikey", "credential", "auth_header", "cookie")


class PermissionPolicy(str, Enum):
    AUTONOMOUS = "autonomous"
    CONFIRM = "confirm"
    BLOCKED = "blocked"


class PermissionScope(str, Enum):
    # Routine autonomous scopes
    ROUTINE_APP_LAUNCH = "routine_app_launch"
    ROUTINE_WINDOW_MGMT = "routine_window_mgmt"
    ROUTINE_DESKTOP_INTERACT = "routine_desktop_interact"
    ROUTINE_FILE_READ = "routine_file_read"
    ROUTINE_FILE_ORGANIZE = "routine_file_organize"
    ROUTINE_REPORT_GEN = "routine_report_gen"
    ROUTINE_TASK_MGMT = "routine_task_mgmt"
    ROUTINE_MEMORY = "routine_memory"
    ROUTINE_BROWSER_READ = "routine_browser_read"
    ROUTINE_AI_COLLAB = "routine_ai_collab"
    ROUTINE_SCHEDULE = "routine_schedule"
    ROUTINE_EMAIL_READ = "routine_email_read"
    ROUTINE_CALENDAR_MANAGE = "routine_calendar_manage"
    ROUTINE_NOTIFY = "routine_notify"
    # Sensitive / guarded scopes
    SENSITIVE_EXTERNAL_EMAIL = "sensitive_external_email"
    SENSITIVE_DOCUMENT_SHARE = "sensitive_document_share"
    SENSITIVE_FORM_SUBMIT = "sensitive_form_submit"
    SENSITIVE_FILE_DELETE = "sensitive_file_delete"
    SENSITIVE_SYSTEM_CHANGE = "sensitive_system_change"
    SENSITIVE_PURCHASE = "sensitive_purchase"


DEFAULT_SCOPE_POLICIES: Dict[str, str] = {
    PermissionScope.ROUTINE_APP_LAUNCH.value: PermissionPolicy.AUTONOMOUS.value,
    PermissionScope.ROUTINE_WINDOW_MGMT.value: PermissionPolicy.AUTONOMOUS.value,
    PermissionScope.ROUTINE_DESKTOP_INTERACT.value: PermissionPolicy.AUTONOMOUS.value,
    PermissionScope.ROUTINE_FILE_READ.value: PermissionPolicy.AUTONOMOUS.value,
    PermissionScope.ROUTINE_FILE_ORGANIZE.value: PermissionPolicy.AUTONOMOUS.value,
    PermissionScope.ROUTINE_REPORT_GEN.value: PermissionPolicy.AUTONOMOUS.value,
    PermissionScope.ROUTINE_TASK_MGMT.value: PermissionPolicy.AUTONOMOUS.value,
    PermissionScope.ROUTINE_MEMORY.value: PermissionPolicy.AUTONOMOUS.value,
    PermissionScope.ROUTINE_BROWSER_READ.value: PermissionPolicy.AUTONOMOUS.value,
    PermissionScope.ROUTINE_AI_COLLAB.value: PermissionPolicy.AUTONOMOUS.value,
    PermissionScope.ROUTINE_SCHEDULE.value: PermissionPolicy.AUTONOMOUS.value,
    PermissionScope.ROUTINE_EMAIL_READ.value: PermissionPolicy.AUTONOMOUS.value,
    PermissionScope.ROUTINE_CALENDAR_MANAGE.value: PermissionPolicy.AUTONOMOUS.value,
    PermissionScope.ROUTINE_NOTIFY.value: PermissionPolicy.AUTONOMOUS.value,
    PermissionScope.SENSITIVE_EXTERNAL_EMAIL.value: PermissionPolicy.CONFIRM.value,
    PermissionScope.SENSITIVE_DOCUMENT_SHARE.value: PermissionPolicy.CONFIRM.value,
    PermissionScope.SENSITIVE_FORM_SUBMIT.value: PermissionPolicy.CONFIRM.value,
    PermissionScope.SENSITIVE_FILE_DELETE.value: PermissionPolicy.CONFIRM.value,
    PermissionScope.SENSITIVE_SYSTEM_CHANGE.value: PermissionPolicy.CONFIRM.value,
    PermissionScope.SENSITIVE_PURCHASE.value: PermissionPolicy.BLOCKED.value,
}


def sanitize_for_log(obj: Any) -> Any:
    """Recursively redacts sensitive credential fields before persisting audit logs."""
    if isinstance(obj, dict):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            k_low = str(k).lower()
            if any(marker in k_low for marker in SENSITIVE_KEY_MARKERS):
                out[k] = "[REDACTED]"
            else:
                out[k] = sanitize_for_log(v)
        return out
    if isinstance(obj, list):
        return [sanitize_for_log(x) for x in obj[:50]]
    if isinstance(obj, str) and len(obj) > 400:
        return obj[:400] + "...[truncated]"
    return obj


@dataclass
class PermissionCheckResult:
    allowed: bool
    policy: str
    requires_approval: bool = False
    blocked_reason: str = ""


class PermissionManager:
    """Persistent permission scopes, global pause, emergency stop, and audit logging."""

    def __init__(self, db: Optional[MarkDatabase] = None):
        self._db = db or mark_db
        self._lock = threading.RLock()
        self._emergency_stop_event = threading.Event()
        self._paused = False
        self._ensure_defaults()
        self._load_control_state()

    def _ensure_defaults(self) -> None:
        now = time.time()
        with self._db.connection() as conn:
            for scope, policy in DEFAULT_SCOPE_POLICIES.items():
                conn.execute(
                    """
                    INSERT OR IGNORE INTO permission_policies (scope_name, policy, updated_at, notes)
                    VALUES (?, ?, ?, '')
                    """,
                    (scope, policy, now),
                )

    def _load_control_state(self) -> None:
        with self._db.connection() as conn:
            rows = conn.execute("SELECT key, value_json FROM operator_control_state").fetchall()
            for r in rows:
                try:
                    val = json.loads(r["value_json"])
                except Exception:
                    val = {}
                if r["key"] == "paused":
                    self._paused = bool(val.get("paused", False))
                elif r["key"] == "emergency_stop":
                    if bool(val.get("active", False)):
                        self._emergency_stop_event.set()
                    else:
                        self._emergency_stop_event.clear()

    def _save_control_key(self, key: str, value: Dict[str, Any]) -> None:
        with self._db.connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO operator_control_state (key, value_json, updated_at)
                VALUES (?, ?, ?)
                """,
                (key, json.dumps(value), time.time()),
            )

    def is_paused(self) -> bool:
        with self._lock:
            return self._paused

    def is_emergency_stopped(self) -> bool:
        return self._emergency_stop_event.is_set()

    @property
    def emergency_stop_event(self) -> threading.Event:
        return self._emergency_stop_event

    def set_paused(self, paused: bool, reason: str = "") -> Dict[str, Any]:
        with self._lock:
            self._paused = bool(paused)
            state = {"paused": self._paused, "reason": reason, "updated_at": time.time()}
            self._save_control_key("paused", state)
            return state

    def trigger_emergency_stop(self, reason: str = "User triggered emergency stop") -> Dict[str, Any]:
        with self._lock:
            self._emergency_stop_event.set()
            self._paused = True
            now = time.time()
            self._save_control_key("emergency_stop", {"active": True, "reason": reason, "updated_at": now})
            self._save_control_key("paused", {"paused": True, "reason": reason, "updated_at": now})
            self.record_audit(
                tool_name="system.emergency_stop",
                scope=PermissionScope.SENSITIVE_SYSTEM_CHANGE.value,
                args={"reason": reason},
                decision="executed",
                status="stopped",
                result_summary=reason,
                verified=True,
            )
            return {"emergency_stop": True, "paused": True, "reason": reason}

    def clear_emergency_stop(self) -> Dict[str, Any]:
        with self._lock:
            self._emergency_stop_event.clear()
            self._paused = False
            now = time.time()
            self._save_control_key("emergency_stop", {"active": False, "reason": "", "updated_at": now})
            self._save_control_key("paused", {"paused": False, "reason": "", "updated_at": now})
            return {"emergency_stop": False, "paused": False}

    def get_control_status(self) -> Dict[str, Any]:
        return {
            "paused": self.is_paused(),
            "emergency_stop": self.is_emergency_stopped(),
            "policies": self.get_all_policies(),
            "pending_approvals": len(self.list_approvals(status="pending")),
        }

    def get_policy(self, scope: str) -> str:
        with self._db.connection() as conn:
            row = conn.execute(
                "SELECT policy FROM permission_policies WHERE scope_name = ?",
                (scope,),
            ).fetchone()
        if row:
            return str(row["policy"])
        return DEFAULT_SCOPE_POLICIES.get(scope, PermissionPolicy.CONFIRM.value)

    def set_policy(self, scope: str, policy: str, notes: str = "") -> Dict[str, Any]:
        pol = policy.lower().strip()
        if pol not in (PermissionPolicy.AUTONOMOUS.value, PermissionPolicy.CONFIRM.value, PermissionPolicy.BLOCKED.value):
            raise ValueError(f"Invalid permission policy '{policy}'")
        with self._db.connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO permission_policies (scope_name, policy, updated_at, notes)
                VALUES (?, ?, ?, ?)
                """,
                (scope, pol, time.time(), notes),
            )
        return {"scope": scope, "policy": pol, "notes": notes}

    def get_all_policies(self) -> Dict[str, str]:
        with self._db.connection() as conn:
            rows = conn.execute("SELECT scope_name, policy FROM permission_policies ORDER BY scope_name ASC").fetchall()
        return {r["scope_name"]: r["policy"] for r in rows}

    def check(self, scope: str, approved: bool = False) -> PermissionCheckResult:
        if self.is_emergency_stopped():
            return PermissionCheckResult(
                allowed=False,
                policy="emergency_stop",
                blocked_reason="Emergency stop is active. Clear emergency stop before running operator actions.",
            )
        if self.is_paused():
            return PermissionCheckResult(
                allowed=False,
                policy="paused",
                blocked_reason="Operator automation is currently paused.",
            )
        pol = self.get_policy(scope)
        if pol == PermissionPolicy.BLOCKED.value:
            return PermissionCheckResult(
                allowed=False,
                policy=pol,
                blocked_reason=f"Action scope '{scope}' is blocked by security policy.",
            )
        if pol == PermissionPolicy.CONFIRM.value and not approved:
            return PermissionCheckResult(
                allowed=False,
                policy=pol,
                requires_approval=True,
                blocked_reason=f"Action scope '{scope}' requires explicit user confirmation.",
            )
        return PermissionCheckResult(allowed=True, policy=pol)

    def request_approval(
        self,
        tool_name: str,
        scope: str,
        description: str,
        args: Dict[str, Any],
        run_id: str = "",
    ) -> Dict[str, Any]:
        approval_id = f"apr_{uuid.uuid4().hex[:10]}"
        now = time.time()
        safe_args = sanitize_for_log(args)
        with self._db.connection() as conn:
            conn.execute(
                """
                INSERT INTO operator_approvals
                (approval_id, run_id, tool_name, scope, description, args_json, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 'pending', ?)
                """,
                (approval_id, run_id, tool_name, scope, description, json.dumps(safe_args), now),
            )
        return {
            "approval_id": approval_id,
            "run_id": run_id,
            "tool_name": tool_name,
            "scope": scope,
            "description": description,
            "args": safe_args,
            "status": "pending",
            "created_at": now,
        }

    def resolve_approval(self, approval_id: str, approved: bool) -> Optional[Dict[str, Any]]:
        status = "approved" if approved else "denied"
        now = time.time()
        with self._db.connection() as conn:
            cur = conn.execute(
                "UPDATE operator_approvals SET status = ?, resolved_at = ? WHERE approval_id = ?",
                (status, now, approval_id),
            )
            if cur.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM operator_approvals WHERE approval_id = ?", (approval_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["args"] = json.loads(d.pop("args_json") or "{}")
        return d

    def list_approvals(self, status: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
        with self._db.connection() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM operator_approvals WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                    (status, int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM operator_approvals ORDER BY created_at DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["args"] = json.loads(d.pop("args_json") or "{}")
            out.append(d)
        return out

    def record_audit(
        self,
        tool_name: str,
        scope: str,
        args: Dict[str, Any],
        decision: str,
        status: str,
        result_summary: str = "",
        error: str = "",
        verified: bool = False,
        run_id: str = "",
    ) -> str:
        log_id = f"aud_{uuid.uuid4().hex[:12]}"
        safe_args = sanitize_for_log(args)
        with self._db.connection() as conn:
            conn.execute(
                """
                INSERT INTO operator_audit_log
                (log_id, run_id, tool_name, scope, args_summary, decision, status, result_summary, error, verified, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    log_id,
                    run_id,
                    tool_name,
                    scope,
                    json.dumps(safe_args),
                    decision,
                    status,
                    (result_summary or "")[:800],
                    (error or "")[:800],
                    1 if verified else 0,
                    time.time(),
                ),
            )
        return log_id

    def get_audit_log(self, limit: int = 50, run_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._db.connection() as conn:
            if run_id:
                rows = conn.execute(
                    "SELECT * FROM operator_audit_log WHERE run_id = ? ORDER BY created_at DESC LIMIT ?",
                    (run_id, int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM operator_audit_log ORDER BY created_at DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["args"] = json.loads(d.pop("args_summary") or "{}")
            d["verified"] = bool(d.get("verified"))
            out.append(d)
        return out


permission_manager = PermissionManager()
