"""
Safe Git Integration for Mark Workspace (Phase 8 & Section 12).
Executes git commands strictly inside the authorized workspace directory.
Never auto-pushes, force-pushes, resets, or discards uncommitted changes.
"""

from pathlib import Path
import shutil
import subprocess
from typing import Any, Dict, List, Optional

from backend.execution.sandbox import isolated_sandbox
from backend.workspace.security import resolve_workspace_path


class WorkspaceGitManager:
    """Provides read/diff/branch/commit/explicit-remote Git operations inside workspaces."""

    @staticmethod
    def is_git_available() -> bool:
        return bool(shutil.which("git"))

    def _run_git(self, workspace_root: Path, args: List[str], timeout: float = 12.0) -> Dict[str, Any]:
        if not self.is_git_available():
            return {"ok": False, "exit_code": -1, "stdout": "", "stderr": "git executable not installed"}
        try:
            proc = subprocess.run(
                ["git"] + args,
                cwd=str(workspace_root),
                env=isolated_sandbox.build_sanitized_environment(),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
            return {
                "ok": proc.returncode == 0,
                "exit_code": proc.returncode,
                "stdout": proc.stdout or "",
                "stderr": proc.stderr or "",
            }
        except Exception as exc:
            return {"ok": False, "exit_code": -1, "stdout": "", "stderr": str(exc)}

    def get_status(self, workspace_root: Path) -> Dict[str, Any]:
        if not self.is_git_available():
            return {"git_available": False, "is_repo": False}

        probe = self._run_git(workspace_root, ["rev-parse", "--is-inside-work-tree"])
        if not probe["ok"] or probe["stdout"].strip().lower() != "true":
            return {"git_available": True, "is_repo": False}

        branch_res = self._run_git(workspace_root, ["rev-parse", "--abbrev-ref", "HEAD"])
        branch = branch_res["stdout"].strip() if branch_res["ok"] else "HEAD"

        st_res = self._run_git(workspace_root, ["status", "--porcelain"])
        changed: List[Dict[str, str]] = []
        for line in st_res["stdout"].splitlines():
            if len(line) < 4:
                continue
            code = line[:2]
            path = line[3:].strip()
            kind = "modified"
            if "?" in code:
                kind = "untracked"
            elif "A" in code:
                kind = "added"
            elif "D" in code:
                kind = "deleted"
            elif "R" in code:
                kind = "renamed"
            changed.append({"status": code.strip(), "kind": kind, "path": path})

        log_res = self._run_git(workspace_root, ["log", "-n", "12", "--pretty=format:%h|%an|%ar|%s"])
        commits = []
        for line in log_res["stdout"].splitlines():
            parts = line.split("|", 3)
            if len(parts) == 4:
                commits.append({"hash": parts[0], "author": parts[1], "when": parts[2], "subject": parts[3]})

        branches_res = self._run_git(workspace_root, ["branch", "--format=%(refname:short)"])
        branches = [b.strip() for b in branches_res["stdout"].splitlines() if b.strip()]

        return {
            "git_available": True,
            "is_repo": True,
            "branch": branch,
            "branches": branches,
            "clean": len(changed) == 0,
            "changes": changed,
            "commits": commits,
        }

    def get_diff(self, workspace_root: Path, rel_path: Optional[str] = None) -> Dict[str, Any]:
        args = ["diff"]
        if rel_path:
            resolve_workspace_path(workspace_root, rel_path)
            args.extend(["--", rel_path])
        res = self._run_git(workspace_root, args)
        return {"ok": res["ok"], "diff": res["stdout"], "error": res["stderr"]}

    def switch_branch(self, workspace_root: Path, branch: str, create: bool = False) -> Dict[str, Any]:
        b = (branch or "").strip()
        if not b or any(ch in b for ch in (" ", "..", ";", "&", "|")):
            return {"ok": False, "error": "Invalid branch name"}
        # Protect uncommitted changes: refuse switching over dirty tree safely
        st = self.get_status(workspace_root)
        if not st.get("is_repo"):
            return {"ok": False, "error": "Not a Git repository"}
        if not st.get("clean"):
            return {"ok": False, "error": "Uncommitted changes exist; commit changes first before switching branches."}
        args = ["checkout", "-b", b] if create else ["checkout", b]
        res = self._run_git(workspace_root, args)
        return {"ok": res["ok"], "message": res["stdout"] or res["stderr"], "branch": b if res["ok"] else st.get("branch")}

    def commit(self, workspace_root: Path, message: str, files: Optional[List[str]] = None) -> Dict[str, Any]:
        msg = (message or "").strip()
        if not msg:
            return {"ok": False, "error": "Commit message is required"}
        if files:
            safe_files = []
            for f in files:
                resolve_workspace_path(workspace_root, f)
                safe_files.append(f)
            add_res = self._run_git(workspace_root, ["add", "--"] + safe_files)
        else:
            add_res = self._run_git(workspace_root, ["add", "-A"])
        if not add_res["ok"]:
            return {"ok": False, "error": add_res["stderr"]}
        com_res = self._run_git(workspace_root, ["commit", "-m", msg])
        return {"ok": com_res["ok"], "message": com_res["stdout"] or com_res["stderr"]}

    def pull(self, workspace_root: Path) -> Dict[str, Any]:
        st = self.get_status(workspace_root)
        if not st.get("clean"):
            return {"ok": False, "error": "Commit uncommitted local changes before pulling."}
        res = self._run_git(workspace_root, ["pull", "--ff-only"], timeout=30.0)
        return {"ok": res["ok"], "message": res["stdout"] or res["stderr"]}

    def push(self, workspace_root: Path) -> Dict[str, Any]:
        # Only fast-forward regular push when explicitly invoked; never force-push
        res = self._run_git(workspace_root, ["push"], timeout=30.0)
        return {"ok": res["ok"], "message": res["stdout"] or res["stderr"]}


workspace_git_manager = WorkspaceGitManager()
