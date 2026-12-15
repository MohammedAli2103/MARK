"""
Workspace Integrated Terminal, Background Dev Server & Process Manager (Phase 5 & Section 9).
Streams stdout/stderr live via SSE, manages multiple terminal sessions per workspace,
tracks process trees, detects & probes preview URLs, and survives mode switching.
"""

from collections import deque
from dataclasses import dataclass, field
import os
from pathlib import Path
import queue
import re
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple
from urllib.request import Request, urlopen
import uuid

from backend.controller.tools import ALLOWED_CMD_PREFIXES
from backend.execution.sandbox import isolated_sandbox
from backend.workspace.security import (
    WorkspaceSecurityError,
    analyze_command_safety,
    is_natural_language_task_instruction,
)

PREVIEW_URL_RE = re.compile(r"(https?://(?:127\.0\.0\.1|localhost|0\.0\.0\.0):(\d{2,5})(?:/[^\s\"'<>]*)?)", re.I)


def detect_available_tools() -> Dict[str, Any]:
    """Detects availability of common development runtimes/tools without assuming installation."""
    candidates = ("python", "pip", "node", "npm", "pnpm", "git", "flutter", "dart", "pytest", "uv", "cargo", "go")
    out: Dict[str, Any] = {}
    for tool in candidates:
        path = shutil.which(tool)
        out[tool] = {"available": bool(path), "path": path or ""}
    return out


def probe_preview_url(url: str, timeout: float = 0.8) -> Tuple[bool, int]:
    """Confirms a detected local server preview URL is actually accepting HTTP/TCP connections."""
    normalized = url.replace("0.0.0.0", "127.0.0.1")
    m = PREVIEW_URL_RE.match(normalized)
    if not m:
        return False, 0
    port = int(m.group(2))
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout):
            pass
    except OSError:
        return False, 0
    try:
        req = Request(normalized, headers={"User-Agent": "Mark-PreviewProbe/1.0"})
        with urlopen(req, timeout=timeout) as resp:
            return True, int(resp.status)
    except Exception:
        # Socket accepted TCP even if GET path returned 404/405
        return True, 0


@dataclass
class ManagedProcess:
    process_id: str
    workspace_id: str
    session_id: str
    command: str
    cwd: str
    pid: Optional[int] = None
    is_server: bool = False
    status: str = "starting"  # starting | running | exited | stopped | timed_out | error
    exit_code: Optional[int] = None
    preview_url: str = ""
    preview_verified: bool = False
    started_at: float = field(default_factory=time.time)
    ended_at: Optional[float] = None
    output_lines: Deque[str] = field(default_factory=lambda: deque(maxlen=600))
    stdout_text: str = ""
    stderr_text: str = ""
    _popen: Optional[subprocess.Popen] = field(default=None, repr=False)

    def to_dict(self, include_tail: int = 80) -> Dict[str, Any]:
        tail = list(self.output_lines)[-include_tail:] if include_tail > 0 else []
        dur = round((self.ended_at or time.time()) - self.started_at, 3) if self.started_at else 0.0
        return {
            "process_id": self.process_id,
            "workspace_id": self.workspace_id,
            "session_id": self.session_id,
            "command": self.command,
            "cwd": self.cwd,
            "pid": self.pid,
            "is_server": self.is_server,
            "status": self.status,
            "exit_code": self.exit_code,
            "duration_sec": dur,
            "preview_url": self.preview_url,
            "preview_verified": self.preview_verified,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "output_tail": tail,
        }


class WorkspaceProcessManager:
    """Manages scoped interactive commands and long-running servers per workspace."""

    def __init__(self, max_processes_per_workspace: int = 8):
        self.max_processes_per_workspace = max_processes_per_workspace
        self._lock = threading.RLock()
        self._processes: Dict[str, ManagedProcess] = {}
        self._subscribers: Dict[str, List[queue.Queue]] = {}

    def subscribe(self, workspace_id: str) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=128)
        with self._lock:
            self._subscribers.setdefault(workspace_id, []).append(q)
        return q

    def unsubscribe(self, workspace_id: str, q: queue.Queue) -> None:
        with self._lock:
            lst = self._subscribers.get(workspace_id, [])
            if q in lst:
                lst.remove(q)

    def emit_event(self, workspace_id: str, event_type: str, payload: Dict[str, Any]) -> None:
        evt = {"type": event_type, "workspace_id": workspace_id, "timestamp": time.time(), **payload}
        with self._lock:
            subs = list(self._subscribers.get(workspace_id, []))
        for q in subs:
            try:
                q.put_nowait(evt)
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(evt)
                except Exception:
                    pass

    @staticmethod
    def _parse_command(command: Any) -> List[str]:
        if isinstance(command, list):
            return [str(x) for x in command if str(x).strip()]
        raw = str(command or "").strip()
        if not raw:
            return []
        try:
            # Windows-safe POSIX/shell splitting
            return shlex.split(raw, posix=(os.name != "nt"))
        except ValueError:
            return raw.split()

    def start_command(
        self,
        workspace_id: str,
        workspace_root: Path,
        command: Any,
        session_id: str = "term_1",
        is_server: bool = False,
        timeout: Optional[float] = None,
        approved: bool = False,
        display_command: Optional[str] = None,
    ) -> ManagedProcess:
        cmd_args = self._parse_command(command)
        if not cmd_args:
            raise WorkspaceSecurityError("Command cannot be empty.")

        raw_str = display_command or (command if isinstance(command, str) else " ".join(cmd_args))
        is_nl, nl_reason = is_natural_language_task_instruction(cmd_args, raw_str)
        if is_nl:
            err = WorkspaceSecurityError(nl_reason, requires_approval=False)
            setattr(err, "is_natural_language_task", True)
            raise err

        cmd_display = display_command or (command.strip() if isinstance(command, str) else " ".join(cmd_args))

        verdict = analyze_command_safety(
            cmd_args=cmd_args,
            workspace_root=workspace_root,
            allowed_prefixes=ALLOWED_CMD_PREFIXES,
            executable_paths_ok=(sys.executable,),
        )
        if not verdict.allowed and not (approved and verdict.requires_approval):
            raise WorkspaceSecurityError(verdict.reason, requires_approval=verdict.requires_approval)

        # Resolve interpreter / Windows .cmd/.bat/.exe AFTER safety check
        exec_args = list(cmd_args)
        if exec_args[0].lower() in ("python", "python3") and os.path.isfile(sys.executable):
            exec_args[0] = sys.executable
        elif not os.path.isabs(exec_args[0]):
            which_exe = shutil.which(exec_args[0])
            if which_exe:
                exec_args[0] = which_exe

        with self._lock:
            active_for_ws = [
                p for p in self._processes.values()
                if p.workspace_id == workspace_id and p.status in ("starting", "running")
            ]
            if len(active_for_ws) >= self.max_processes_per_workspace:
                raise WorkspaceSecurityError(
                    f"Maximum active processes ({self.max_processes_per_workspace}) reached for workspace."
                )

        proc_id = f"proc_{uuid.uuid4().hex[:8]}"
        mp = ManagedProcess(
            process_id=proc_id,
            workspace_id=workspace_id,
            session_id=session_id,
            command=cmd_display,
            cwd=str(workspace_root),
            is_server=is_server,
        )

        env = isolated_sandbox.build_sanitized_environment()
        env["PYTHONUNBUFFERED"] = "1"
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0

        try:
            popen = subprocess.Popen(
                exec_args,
                cwd=str(workspace_root),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=creationflags,
            )
            mp._popen = popen
            mp.pid = popen.pid
            mp.status = "running"
        except FileNotFoundError:
            mp.status = "failed"
            mp.exit_code = 127
            mp.ended_at = time.time()
            mp.stderr_text = f"Executable not found: '{exec_args[0]}' is not installed or not on PATH."
            mp.output_lines.append(mp.stderr_text)
            with self._lock:
                self._processes[proc_id] = mp
            self.emit_event(workspace_id, "terminal_command_started", {
                "process_id": proc_id, "session_id": session_id, "command": cmd_display,
                "cwd": str(workspace_root), "is_server": is_server, "pid": None,
            })
            self.emit_event(workspace_id, "terminal_output", {
                "process_id": proc_id, "session_id": session_id, "line": mp.stderr_text, "stream": "stderr",
            })
            self.emit_event(workspace_id, "terminal_command_finished", {**mp.to_dict(), "missing_executable": True})
            self.emit_event(workspace_id, "process_error", mp.to_dict())
            return mp
        except Exception as exc:
            mp.status = "failed"
            mp.exit_code = -1
            mp.ended_at = time.time()
            mp.stderr_text = f"Failed to spawn command '{exec_args[0]}': {exc}"
            mp.output_lines.append(mp.stderr_text)
            with self._lock:
                self._processes[proc_id] = mp
            self.emit_event(workspace_id, "terminal_command_started", {
                "process_id": proc_id, "session_id": session_id, "command": cmd_display,
                "cwd": str(workspace_root), "is_server": is_server, "pid": None,
            })
            self.emit_event(workspace_id, "terminal_output", {
                "process_id": proc_id, "session_id": session_id, "line": mp.stderr_text, "stream": "stderr",
            })
            self.emit_event(workspace_id, "terminal_command_finished", mp.to_dict())
            self.emit_event(workspace_id, "process_error", mp.to_dict())
            return mp

        with self._lock:
            self._processes[proc_id] = mp
            if len(self._processes) > 120:
                finished = [k for k, v in self._processes.items() if v.status not in ("starting", "running")]
                for k in finished[:40]:
                    self._processes.pop(k, None)

        self.emit_event(workspace_id, "terminal_command_started", {
            "process_id": proc_id,
            "session_id": session_id,
            "command": cmd_display,
            "cwd": str(workspace_root),
            "is_server": is_server,
            "pid": mp.pid,
        })
        self.emit_event(workspace_id, "process_started", mp.to_dict())

        out_lock = threading.Lock()
        stdout_chunks: List[str] = []
        stderr_chunks: List[str] = []

        def _read_pipe(pipe, stream_name: str, chunks_buf: List[str]):
            try:
                if pipe is None:
                    return
                for line in iter(pipe.readline, ""):
                    if not line:
                        break
                    clean_line = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", line.rstrip("\r\n"))
                    with out_lock:
                        chunks_buf.append(clean_line)
                        mp.output_lines.append(clean_line if stream_name == "stdout" else f"[stderr] {clean_line}")
                    self.emit_event(workspace_id, "terminal_output", {
                        "process_id": proc_id,
                        "session_id": session_id,
                        "line": clean_line,
                        "stream": stream_name,
                    })
                    m = PREVIEW_URL_RE.search(clean_line)
                    if m and not mp.preview_url:
                        cand_url = m.group(1).replace("0.0.0.0", "127.0.0.1")
                        mp.preview_url = cand_url
                        ok, status_code = probe_preview_url(cand_url, timeout=0.6)
                        mp.preview_verified = ok
                        self.emit_event(workspace_id, "preview_detected", {
                            "process_id": proc_id,
                            "preview_url": cand_url,
                            "verified": ok,
                            "http_status": status_code,
                        })
            except Exception as exc:
                with out_lock:
                    mp.output_lines.append(f"[{stream_name} reader error] {exc}")

        t_out = threading.Thread(target=_read_pipe, args=(popen.stdout, "stdout", stdout_chunks), daemon=True)
        t_err = threading.Thread(target=_read_pipe, args=(popen.stderr, "stderr", stderr_chunks), daemon=True)
        t_out.start()
        t_err.start()

        def _wait_coordinator():
            try:
                t_out.join()
                t_err.join()
                rc = popen.poll()
                if rc is None:
                    try:
                        rc = popen.wait(timeout=3.0)
                    except Exception:
                        rc = -1
                with out_lock:
                    mp.stdout_text = "\n".join(stdout_chunks)[:16000]
                    mp.stderr_text = "\n".join(stderr_chunks)[:16000]
                if mp.status == "running":
                    mp.status = "exited" if rc == 0 else "failed"
                mp.exit_code = rc
                mp.ended_at = time.time()
                self.emit_event(workspace_id, "terminal_command_finished", mp.to_dict())
                self.emit_event(workspace_id, "process_exited", mp.to_dict())
            except Exception:
                pass

        threading.Thread(target=_wait_coordinator, daemon=True).start()

        # Bounded timeout watchdog for non-server commands
        eff_timeout = timeout if timeout is not None else (None if is_server else 60.0)
        if eff_timeout is not None and eff_timeout > 0:
            def _watchdog():
                t_end = time.time() + eff_timeout
                while time.time() < t_end:
                    if mp.status not in ("starting", "running"):
                        return
                    time.sleep(0.2)
                if mp.status in ("starting", "running"):
                    mp.output_lines.append(f"[Timeout] Command exceeded {eff_timeout}s limit; terminating.")
                    self.stop_process(workspace_id, proc_id, reason="timeout")
                    mp.status = "timed_out"

            threading.Thread(target=_watchdog, daemon=True).start()

        return mp

    def run_sync(
        self,
        workspace_id: str,
        workspace_root: Path,
        command: Any,
        session_id: str = "term_1",
        timeout: float = 30.0,
        approved: bool = False,
        display_command: Optional[str] = None,
    ) -> Dict[str, Any]:
        mp = self.start_command(
            workspace_id=workspace_id,
            workspace_root=workspace_root,
            command=command,
            session_id=session_id,
            is_server=False,
            timeout=timeout,
            approved=approved,
            display_command=display_command,
        )
        t_end = time.time() + timeout + 2.0
        while mp.status in ("starting", "running") and time.time() < t_end:
            time.sleep(0.03)
        res = mp.to_dict(include_tail=200)
        res["stdout"] = mp.stdout_text
        res["stderr"] = mp.stderr_text
        res["timed_out"] = (mp.status == "timed_out")
        return res

    def list_processes(self, workspace_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            procs = [p for p in self._processes.values() if p.workspace_id == workspace_id]
        # Re-probe active server preview URLs lazily if not yet verified
        for p in procs:
            if p.status == "running" and p.preview_url and not p.preview_verified:
                ok, _ = probe_preview_url(p.preview_url, timeout=0.35)
                p.preview_verified = ok
        procs.sort(key=lambda x: x.started_at, reverse=True)
        return [p.to_dict(include_tail=120) for p in procs]

    def get_process(self, process_id: str) -> Optional[ManagedProcess]:
        with self._lock:
            return self._processes.get(process_id)

    def stop_process(self, workspace_id: str, process_id: str, reason: str = "user_stop") -> bool:
        with self._lock:
            mp = self._processes.get(process_id)
            if not mp or mp.workspace_id != workspace_id:
                return False
            popen = mp._popen

        if popen is not None and popen.poll() is None:
            try:
                if sys.platform == "win32":
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(popen.pid)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=4.0,
                    )
                else:
                    popen.terminate()
                    popen.wait(timeout=3.0)
            except Exception:
                try:
                    popen.kill()
                except Exception:
                    pass
        mp.status = "stopped" if reason != "timeout" else "timed_out"
        mp.ended_at = time.time()
        self.emit_event(workspace_id, "process_stopped", mp.to_dict())
        return True


workspace_process_manager = WorkspaceProcessManager()
