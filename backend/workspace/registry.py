"""
Workspace Registry & Native Folder Selector (Phase 1 & 5).
Persists explicitly authorized workspace folders in SQLite, audits operations,
and provides a native Windows folder selection dialog via an isolated tkinter helper.
"""

import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import TYPE_CHECKING, Any, Dict, List, Optional
import uuid

from backend.persistence.database import mark_db
from backend.workspace.security import WorkspaceSecurityError, is_restricted_system_root

if TYPE_CHECKING:
    from backend.controller.tools import WorkspaceTools


class WorkspaceRegistry:
    """Manages registered workspaces, trusted-mode authorization, and audit history."""

    def __init__(self, db=None):
        self._db = db or mark_db
        self._lock = threading.RLock()

    def record_audit(
        self,
        workspace_id: str,
        action: str,
        target: str,
        status: str = "ok",
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not workspace_id:
            return
        try:
            with self._db.connection() as conn:
                conn.execute(
                    """
                    INSERT INTO workspace_audit_log
                    (audit_id, workspace_id, action, target, status, details_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f"aud_{uuid.uuid4().hex[:10]}",
                        workspace_id,
                        action,
                        target[:500],
                        status,
                        json.dumps(details or {}),
                        time.time(),
                    ),
                )
        except Exception:
            pass

    def get_audit_log(self, workspace_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        with self._db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM workspace_audit_log WHERE workspace_id = ? ORDER BY created_at DESC LIMIT ?",
                (workspace_id, limit),
            ).fetchall()
            return [
                {
                    "audit_id": r["audit_id"],
                    "action": r["action"],
                    "target": r["target"],
                    "status": r["status"],
                    "details": json.loads(r["details_json"] or "{}"),
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

    def open_native_folder_dialog(self, initial_dir: Optional[str] = None) -> Optional[str]:
        """
        Opens a native Windows folder picker dialog inside an isolated Python STA subprocess
        so the HTTP server remains completely non-blocking.
        """
        start_dir = initial_dir or str(Path("C:/Projects") if Path("C:/Projects").is_dir() else Path.home())
        helper_code = (
            "import tkinter as tk; from tkinter import filedialog; "
            "r = tk.Tk(); r.withdraw(); r.attributes('-topmost', True); "
            f"p = filedialog.askdirectory(initialdir={json.dumps(start_dir)}, title='Select Mark Workspace Folder'); "
            "print(p or ''); r.destroy()"
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-c", helper_code],
                capture_output=True,
                text=True,
                timeout=90.0,
            )
            chosen = (proc.stdout or "").strip()
            return chosen or None
        except Exception:
            return None

    def register_workspace(
        self,
        folder_path: str,
        name: Optional[str] = None,
        trusted_mode: bool = True,
        create_if_missing: bool = False,
    ) -> Dict[str, Any]:
        raw = (folder_path or "").strip()
        if not raw:
            raise WorkspaceSecurityError("Workspace folder path is required.")

        p = Path(raw)
        if create_if_missing and not p.exists():
            p.mkdir(parents=True, exist_ok=True)
        if not p.exists() or not p.is_dir():
            raise WorkspaceSecurityError(f"Selected path does not exist or is not a directory: '{raw}'")

        canonical = Path(os.path.realpath(str(p)))
        restricted, reason = is_restricted_system_root(canonical)
        if restricted:
            raise WorkspaceSecurityError(reason)

        now = time.time()
        display_name = (name or canonical.name or str(canonical)).strip()
        root_str = str(canonical)

        with self._lock, self._db.connection() as conn:
            existing = conn.execute(
                "SELECT * FROM workspaces WHERE LOWER(root_path) = LOWER(?)", (root_str,)
            ).fetchone()
            if existing:
                conn.execute(
                    "UPDATE workspaces SET name = ?, trusted_mode = ?, last_opened_at = ? WHERE workspace_id = ?",
                    (display_name, 1 if trusted_mode else 0, now, existing["workspace_id"]),
                )
                ws_id = existing["workspace_id"]
            else:
                ws_id = f"ws_{uuid.uuid4().hex[:10]}"
                conn.execute(
                    """
                    INSERT INTO workspaces
                    (workspace_id, name, root_path, trusted_mode, metadata_json, created_at, last_opened_at)
                    VALUES (?, ?, ?, ?, '{}', ?, ?)
                    """,
                    (ws_id, display_name, root_str, 1 if trusted_mode else 0, now, now),
                )

        self.record_audit(ws_id, "register_workspace", root_str, "ok", {"trusted_mode": trusted_mode})
        return self.get_workspace(ws_id)  # type: ignore[return-value]

    def list_workspaces(self) -> List[Dict[str, Any]]:
        with self._db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM workspaces ORDER BY last_opened_at DESC, created_at DESC"
            ).fetchall()
            out = []
            for r in rows:
                exists = Path(r["root_path"]).is_dir()
                out.append({
                    "workspace_id": r["workspace_id"],
                    "name": r["name"],
                    "root_path": r["root_path"],
                    "trusted_mode": bool(r["trusted_mode"]),
                    "exists": exists,
                    "metadata": json.loads(r["metadata_json"] or "{}"),
                    "created_at": r["created_at"],
                    "last_opened_at": r["last_opened_at"],
                })
            return out

    def get_workspace(self, workspace_id: str) -> Optional[Dict[str, Any]]:
        with self._db.connection() as conn:
            r = conn.execute(
                "SELECT * FROM workspaces WHERE workspace_id = ?", (workspace_id,)
            ).fetchone()
            if not r:
                return None
            return {
                "workspace_id": r["workspace_id"],
                "name": r["name"],
                "root_path": r["root_path"],
                "trusted_mode": bool(r["trusted_mode"]),
                "exists": Path(r["root_path"]).is_dir(),
                "metadata": json.loads(r["metadata_json"] or "{}"),
                "created_at": r["created_at"],
                "last_opened_at": r["last_opened_at"],
            }

    def delete_workspace(self, workspace_id: str) -> bool:
        with self._lock, self._db.connection() as conn:
            cur = conn.execute("DELETE FROM workspaces WHERE workspace_id = ?", (workspace_id,))
            conn.execute("DELETE FROM workspace_index WHERE workspace_id = ?", (workspace_id,))
            conn.execute("DELETE FROM workspace_memory WHERE workspace_id = ?", (workspace_id,))
            return cur.rowcount > 0

    def get_tools(self, workspace_id: str) -> "WorkspaceTools":
        from backend.controller.tools import WorkspaceTools

        ws = self.get_workspace(workspace_id)
        if not ws:
            raise WorkspaceSecurityError(f"Workspace '{workspace_id}' is not registered.")
        root = Path(ws["root_path"])
        if not root.is_dir():
            raise WorkspaceSecurityError(f"Workspace folder no longer exists on disk: '{root}'")
        return WorkspaceTools(
            workspace_dir=root,
            workspace_id=workspace_id,
            audit_callback=self.record_audit,
        )

    def create_approval_request(self, workspace_id: str, command_text: str, reason: str) -> Dict[str, Any]:
        app_id = f"apr_{uuid.uuid4().hex[:8]}"
        now = time.time()
        with self._db.connection() as conn:
            conn.execute(
                """
                INSERT INTO workspace_approvals
                (approval_id, workspace_id, command_text, reason, status, created_at)
                VALUES (?, ?, ?, ?, 'pending', ?)
                """,
                (app_id, workspace_id, command_text, reason, now),
            )
        self.record_audit(workspace_id, "approval_requested", command_text, "pending", {"approval_id": app_id, "reason": reason})
        return {"approval_id": app_id, "workspace_id": workspace_id, "command_text": command_text, "reason": reason, "status": "pending"}

    def list_approvals(self, workspace_id: str) -> List[Dict[str, Any]]:
        with self._db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM workspace_approvals WHERE workspace_id = ? ORDER BY created_at DESC LIMIT 30",
                (workspace_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def resolve_approval(self, workspace_id: str, approval_id: str, decision: str) -> Optional[Dict[str, Any]]:
        status = "approved" if decision == "approved" else "denied"
        now = time.time()
        with self._db.connection() as conn:
            conn.execute(
                "UPDATE workspace_approvals SET status = ?, resolved_at = ? WHERE approval_id = ? AND workspace_id = ?",
                (status, now, approval_id, workspace_id),
            )
            r = conn.execute("SELECT * FROM workspace_approvals WHERE approval_id = ?", (approval_id,)).fetchone()
            return dict(r) if r else None


workspace_registry = WorkspaceRegistry()
