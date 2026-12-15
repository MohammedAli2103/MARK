"""
Workspace-Confined File & Command Tools for Mark's Execution Agent (Phase 4).
Enforces strict path confinement inside workspace_dir, sanitized environment variables,
command allowlisting/safety checks, and optional fault injection for recovery testing.
"""

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from backend.execution.sandbox import isolated_sandbox
from backend.workspace.security import (
    WorkspaceSecurityError,
    analyze_command_safety,
    is_natural_language_task_instruction,
    resolve_workspace_path,
)

ALLOWED_CMD_PREFIXES = (
    "python", "python3", "pip", "pip3", "pytest", "uv",
    "node", "npm", "npx", "pnpm", "tsc",
    "git", "flutter", "dart", "cargo", "go",
    "gcc", "g++", "javac", "java", "ruff",
    "uvicorn", "flask", "dir", "ls", "mkdir",
)


class WorkspaceToolError(Exception):
    def __init__(self, message: str, transient: bool = False, requires_approval: bool = False):
        super().__init__(message)
        self.transient = transient
        self.requires_approval = requires_approval


class WorkspaceTools:
    """Provides safe, workspace-confined file, search, and execution tools."""

    def __init__(
        self,
        workspace_dir: Path,
        simulate_failure_on_task: Optional[str] = None,
        workspace_id: str = "",
        audit_callback=None,
        event_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        stream_command_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    ):
        self.workspace_dir = Path(workspace_dir).resolve()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.simulate_failure_on_task = simulate_failure_on_task
        self.workspace_id = workspace_id
        self.audit_callback = audit_callback
        self.event_callback = event_callback
        self.stream_command_fn = stream_command_fn
        self._simulated_failure_fired = False
        self.tool_log: List[Dict[str, Any]] = []

    def _emit_event(
        self,
        stage: str,
        category: str,
        title: str,
        message: str,
        status: str = "completed",
        task_id: str = "",
        file_path: str = "",
        details: Optional[Dict[str, Any]] = None,
        **extra: Any,
    ) -> None:
        if not callable(self.event_callback):
            return
        try:
            self.event_callback({
                "stage": stage,
                "category": category,
                "title": title,
                "message": message,
                "status": status,
                "task_id": task_id,
                "file_path": file_path,
                "details": details or {},
                **extra,
            })
        except Exception:
            pass

    def _audit(self, action: str, target: str, status: str = "ok", details: Optional[Dict[str, Any]] = None) -> None:
        if callable(self.audit_callback):
            try:
                self.audit_callback(self.workspace_id, action, target, status, details or {})
            except Exception:
                pass

    def _resolve_safe(self, rel_path: str, allow_root: bool = False) -> Path:
        try:
            return resolve_workspace_path(self.workspace_dir, rel_path, allow_root=allow_root)
        except WorkspaceSecurityError as exc:
            self._audit("path_guard", str(rel_path), "blocked", {"error": str(exc)})
            raise WorkspaceToolError(str(exc), requires_approval=exc.requires_approval) from exc

    def maybe_inject_failure(self, task_id: str) -> None:
        if (
            self.simulate_failure_on_task
            and task_id == self.simulate_failure_on_task
            and not self._simulated_failure_fired
        ):
            self._simulated_failure_fired = True
            raise WorkspaceToolError(
                f"Simulated transient tool I/O failure during task '{task_id}'",
                transient=True,
            )

    def write_file(self, rel_path: str, content: str, task_id: str = "") -> str:
        self.maybe_inject_failure(task_id)
        target = self._resolve_safe(rel_path)
        existed = target.is_file()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        action_stage = "editing_file" if existed else "creating_file"
        action_verb = "Modified" if existed else "Created"
        self.tool_log.append({"tool": "write_file", "path": rel_path, "bytes": len(content), "task_id": task_id, "created": not existed})
        self._emit_event(
            stage=action_stage,
            category="file",
            title=f"{action_verb} {rel_path}",
            message=f"{action_verb} {rel_path} ({len(content)} bytes)",
            status="completed",
            task_id=task_id,
            file_path=rel_path,
            file_action="modified" if existed else "created",
            details={"path": rel_path, "bytes": len(content), "lines": len(content.splitlines()), "action": "modified" if existed else "created"},
        )
        return str(target)

    def edit_file(self, rel_path: str, old_text: str, new_text: str, task_id: str = "") -> str:
        self.maybe_inject_failure(task_id)
        target = self._resolve_safe(rel_path)
        if not target.is_file():
            raise WorkspaceToolError(f"Cannot edit missing file: {rel_path}")
        current = target.read_text(encoding="utf-8")
        if old_text not in current:
            raise WorkspaceToolError(f"Target snippet not found in {rel_path}")
        updated = current.replace(old_text, new_text, 1)
        target.write_text(updated, encoding="utf-8")
        self.tool_log.append({"tool": "edit_file", "path": rel_path, "task_id": task_id})
        self._emit_event(
            stage="editing_file",
            category="file",
            title=f"Edited {rel_path}",
            message=f"Updated {rel_path} ({len(updated)} bytes)",
            status="completed",
            task_id=task_id,
            file_path=rel_path,
            file_action="modified",
            details={"path": rel_path, "bytes": len(updated), "action": "modified"},
        )
        return str(target)

    def read_file(self, rel_path: str, task_id: str = "") -> str:
        target = self._resolve_safe(rel_path)
        if not target.is_file():
            raise WorkspaceToolError(f"File not found: {rel_path}")
        text = target.read_text(encoding="utf-8", errors="replace")
        self._emit_event(
            stage="reading_file",
            category="file",
            title=f"Read {rel_path}",
            message=f"Inspected {rel_path} ({len(text)} chars)",
            status="completed",
            task_id=task_id,
            file_path=rel_path,
            file_action="inspected",
            details={"path": rel_path, "chars": len(text), "lines": len(text.splitlines())},
        )
        return text

    def list_files(self) -> List[str]:
        skip_dirs = {".git", "node_modules", ".venv", "venv", "__pycache__", ".pytest_cache"}
        out = []
        for p in self.workspace_dir.rglob("*"):
            try:
                rel = p.relative_to(self.workspace_dir)
                if any(part in skip_dirs for part in rel.parts):
                    continue
                if p.is_file():
                    resolve_workspace_path(self.workspace_dir, str(rel))
                    out.append(str(rel).replace("\\", "/"))
            except Exception:
                continue
        return sorted(out)

    def create_directory(self, rel_path: str, task_id: str = "") -> str:
        self.maybe_inject_failure(task_id)
        target = self._resolve_safe(rel_path)
        target.mkdir(parents=True, exist_ok=True)
        self.tool_log.append({"tool": "create_directory", "path": rel_path, "task_id": task_id})
        self._audit("create_directory", rel_path, "ok", {"task_id": task_id})
        return str(target)

    def rename_file(self, old_rel: str, new_rel: str, task_id: str = "") -> str:
        self.maybe_inject_failure(task_id)
        src = self._resolve_safe(old_rel)
        dst = self._resolve_safe(new_rel)
        if not src.exists():
            raise WorkspaceToolError(f"Source path not found: {old_rel}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        src.rename(dst)
        self.tool_log.append({"tool": "rename_file", "old_path": old_rel, "new_path": new_rel, "task_id": task_id})
        self._audit("rename_file", f"{old_rel} -> {new_rel}", "ok", {"task_id": task_id})
        return str(dst)

    def delete_file(self, rel_path: str, recursive: bool = False, task_id: str = "") -> bool:
        self.maybe_inject_failure(task_id)
        target = self._resolve_safe(rel_path)
        if not target.exists():
            raise WorkspaceToolError(f"Cannot delete missing path: {rel_path}")
        if target.is_dir():
            if recursive:
                shutil.rmtree(target)
            else:
                target.rmdir()
        else:
            target.unlink()
        self.tool_log.append({"tool": "delete_file", "path": rel_path, "recursive": recursive, "task_id": task_id})
        self._audit("delete_file", rel_path, "ok", {"recursive": recursive, "task_id": task_id})
        self._emit_event(
            stage="deleting_file",
            category="file",
            title=f"Deleted {rel_path}",
            message=f"Deleted {rel_path}",
            status="completed",
            task_id=task_id,
            file_path=rel_path,
            file_action="deleted",
            details={"path": rel_path, "action": "deleted"},
        )
        return True

    def search_text(self, query: str, max_matches: int = 80, case_sensitive: bool = False) -> List[Dict[str, Any]]:
        if not query:
            return []
        flags = 0 if case_sensitive else re.IGNORECASE
        pat = re.compile(re.escape(query), flags)
        matches: List[Dict[str, Any]] = []
        for rel in self.list_files():
            if len(matches) >= max_matches:
                break
            try:
                p = self._resolve_safe(rel)
                if p.stat().st_size > 512_000:
                    continue
                content = p.read_text(encoding="utf-8", errors="ignore")
                for ln, line in enumerate(content.splitlines(), 1):
                    if pat.search(line):
                        matches.append({"path": rel, "line": ln, "text": line.strip()[:240]})
                        if len(matches) >= max_matches:
                            break
            except Exception:
                continue
        return matches

    def run_command(self, cmd_args: List[str], timeout: float = 15.0, task_id: str = "", approved: bool = False) -> Dict[str, Any]:
        self.maybe_inject_failure(task_id)
        if not cmd_args:
            raise WorkspaceToolError("Empty command")

        is_nl, nl_reason = is_natural_language_task_instruction(cmd_args, " ".join(str(a) for a in cmd_args))
        if is_nl:
            self._audit("run_command", " ".join(cmd_args[:5]), "blocked_nl", {"reason": nl_reason})
            raise WorkspaceToolError(nl_reason, requires_approval=False)

        verdict = analyze_command_safety(
            cmd_args=cmd_args,
            workspace_root=self.workspace_dir,
            allowed_prefixes=ALLOWED_CMD_PREFIXES,
            executable_paths_ok=(sys.executable,),
        )
        if not verdict.allowed and not (approved and verdict.requires_approval):
            self._audit("run_command", " ".join(cmd_args), "blocked", {"reason": verdict.reason})
            raise WorkspaceToolError(verdict.reason, requires_approval=verdict.requires_approval)

        resolved_args = list(cmd_args)
        if resolved_args[0].lower() in ("python", "python3") and os.path.isfile(sys.executable):
            resolved_args[0] = sys.executable
        elif not os.path.isabs(resolved_args[0]):
            which_exe = shutil.which(resolved_args[0])
            if which_exe:
                resolved_args[0] = which_exe

        cmd_str = " ".join(str(a) for a in cmd_args)
        cmd_lower = cmd_str.lower()
        is_install = any(k in cmd_lower for k in ("install", "npm i ", "pip install"))
        is_test = any(k in cmd_lower for k in ("pytest", "npm test", "node --test", "unittest", "test_"))
        cmd_stage = "installing_dependencies" if is_install else ("running_tests" if is_test else "executing_command")
        cmd_title = (
            f"Installing dependencies: {cmd_str}"
            if is_install
            else (f"Running tests: {cmd_str}" if is_test else f"Running command: {cmd_str}")
        )
        self._emit_event(
            stage=cmd_stage,
            category="command",
            title=cmd_title,
            message=f"$ {cmd_str}",
            status="running",
            task_id=task_id,
            command=cmd_str,
            cwd=str(self.workspace_dir),
            details={"command": cmd_str, "cwd": str(self.workspace_dir)},
        )

        if callable(self.stream_command_fn):
            res = self.stream_command_fn(
                cmd_args=resolved_args,
                display_command=cmd_str,
                timeout=timeout,
                task_id=task_id,
                approved=approved,
            )
        else:
            clean_env = isolated_sandbox.build_sanitized_environment()
            t0 = time.perf_counter()
            try:
                proc = subprocess.run(
                    resolved_args,
                    cwd=str(self.workspace_dir),
                    env=clean_env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=timeout,
                )
                dur = round(time.perf_counter() - t0, 4)
                res = {
                    "exit_code": proc.returncode,
                    "stdout": (proc.stdout or "")[:16000],
                    "stderr": (proc.stderr or "")[:16000],
                    "duration_sec": dur,
                    "timed_out": False,
                    "command": cmd_str,
                    "cwd": str(self.workspace_dir),
                }
            except subprocess.TimeoutExpired:
                res = {
                    "exit_code": -1,
                    "stdout": "",
                    "stderr": f"Command timed out after {timeout}s",
                    "duration_sec": timeout,
                    "timed_out": True,
                    "command": cmd_str,
                    "cwd": str(self.workspace_dir),
                }
            except (FileNotFoundError, OSError) as fnf:
                res = {
                    "exit_code": 127,
                    "stdout": "",
                    "stderr": f"Executable not found or cannot be started ('{resolved_args[0]}'): {fnf}",
                    "duration_sec": round(time.perf_counter() - t0, 4),
                    "timed_out": False,
                    "missing_executable": True,
                    "command": cmd_str,
                    "cwd": str(self.workspace_dir),
                }

        ok_cmd = (res.get("exit_code") == 0)
        self._emit_event(
            stage=cmd_stage,
            category="command",
            title=f"{'Passed' if ok_cmd else 'Failed'}: {cmd_str}",
            message=f"exit {res.get('exit_code')} ({res.get('duration_sec', 0)}s)",
            status="completed" if ok_cmd else "failed",
            task_id=task_id,
            command=cmd_str,
            cwd=str(self.workspace_dir),
            exit_code=res.get("exit_code"),
            error="" if ok_cmd else (res.get("stderr") or res.get("stdout") or "")[-1000:],
            details={
                "command": cmd_str,
                "cwd": str(self.workspace_dir),
                "exit_code": res.get("exit_code"),
                "duration_sec": res.get("duration_sec"),
                "stdout_excerpt": (res.get("stdout") or "")[-1200:],
                "stderr_excerpt": (res.get("stderr") or "")[-1200:],
            },
        )
        self.tool_log.append({"tool": "run_command", "cmd": cmd_args, "exit_code": res["exit_code"], "task_id": task_id})
        self._audit("run_command", " ".join(cmd_args[:4]), "ok" if ok_cmd else "nonzero", {"exit_code": res["exit_code"], "task_id": task_id})
        return res
