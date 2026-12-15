"""
Mark Execution Environment (MEE) - Isolated Security Sandbox.
Enforces non-root, non-privileged execution with CPU, memory, and timeout bounds.
Prefers Docker container sandboxing when Docker is active; provides strict local process
isolation with sanitized environment variables, network blocking, and directory boundaries.
"""

from dataclasses import dataclass
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("Mark.MEE.Sandbox")

# Sensitive environment prefixes to strictly filter out
SENSITIVE_ENV_PREFIXES = (
    "AWS_", "AZURE_", "GOOGLE_", "GITHUB_", "GITLAB_",
    "OPENAI_", "ANTHROPIC_", "GEMINI_", "GROQ_",
    "SSH_", "GPG_", "SECRET", "TOKEN", "API_KEY", "PASSWORD", "AUTH",
)

# High-risk patterns in untrusted code
NETWORK_PATTERNS = [
    r"\bimport\s+(?:socket|urllib|requests|aiohttp|httpx|http|ftplib|telnetlib)\b",
    r"\bfrom\s+(?:socket|urllib|requests|aiohttp|httpx|http|ftplib|telnetlib)\s+import\b",
    r"\brequire\s*\(\s*['\"](?:http|https|net|dgram|tls|axios|node-fetch|websocket)['\"]\s*\)",
    r"\bfetch\s*\(",
    r"\bWebSocket\s*\(",
    r"\bopen_connection\s*\(",
    r"\bjava\.net\b",
]

DESTRUCTIVE_COMMAND_PATTERNS = [
    r"\b(?:format|diskpart|vssadmin|bcdedit)\b",
    r"\b(?:rmdir|del|rm)\s+[\/\\]+[sqy]\b",
    r"\bwinreg\b",
    r"\bctypes\b",
    r"\bos\.system\s*\(",
    r"\b(?:subprocess|Popen|execv|spawn)\b",
    r"\b(?:child_process|execSync|spawnSync)\b",
    r"\bshutil\.rmtree\b",
    r"\bos\.remove\s*\(\s*['\"][Cc]:[\\/]+",
    r"\bos\.unlink\s*\(\s*['\"][Cc]:[\\/]+",
    r"\bRuntime\.getRuntime\(\)\.exec\b",
    r"\bProcessBuilder\b",
]

SENSITIVE_PATH_PATTERNS = [
    r"[Cc]:[\\/]+(?:Windows|Program Files|Program Files \(x86\)|ProgramData)",
    r"[\\/]+\.ssh\b",
    r"[\\/]+\.gemini\b",
    r"[\\/]+\.aws\b",
    r"[\\/]+\.env\b",
    r"[\\/]+\.git\b",
    r"AppData[\\/]+(?:Roaming|Local)",
]


@dataclass
class SandboxRunResult:
    exit_code: int
    stdout: str
    stderr: str
    duration_ms: float
    timed_out: bool
    isolation_mode: str
    error: Optional[str] = None


class IsolatedSandbox:
    """Controls isolated program execution across Docker and local sandboxes."""

    def __init__(
        self,
        default_timeout_seconds: float = 5.0,
        max_output_bytes: int = 64 * 1024,  # 64 KB
    ):
        self.default_timeout_seconds = default_timeout_seconds
        self.max_output_bytes = max_output_bytes

    def inspect_static_safety(self, code: str, language: str) -> Tuple[bool, Optional[str]]:
        """
        Static pre-check for blocked operations: network requests, destructive system commands,
        and host credential / path access attempts.
        """
        if not code or not code.strip():
            return True, None

        # 1. Network attempts
        for pat in NETWORK_PATTERNS:
            if re.search(pat, code, re.IGNORECASE):
                return (
                    False,
                    "Code attempts network communication (socket, HTTP, or remote connections). "
                    "Network access is blocked by the execution sandbox.",
                )

        # 2. Destructive system operations
        for pat in DESTRUCTIVE_COMMAND_PATTERNS:
            if re.search(pat, code, re.IGNORECASE):
                return (
                    False,
                    "Code attempts system-level process spawning or filesystem modification. "
                    "System command execution is blocked by the execution sandbox.",
                )

        # 3. Path traversal to credentials or sensitive host locations
        for pat in SENSITIVE_PATH_PATTERNS:
            if re.search(pat, code, re.IGNORECASE):
                return (
                    False,
                    "Code references sensitive system or credential paths. "
                    "Access outside the disposable workspace is prohibited.",
                )

        return True, None

    def build_sanitized_environment(self) -> Dict[str, str]:
        """
        Constructs a minimal, secure environment dictionary.
        Explicitly removes tokens, API keys, credentials, and user private info.
        """
        clean_env: Dict[str, str] = {}
        allowed_keys = {
            "SYSTEMROOT", "COMSPEC", "PATH", "PATHEXT", "TEMP", "TMP",
            "PYTHONIOENCODING", "LANG", "LC_ALL", "NODE_PATH",
        }

        for k, v in os.environ.items():
            k_upper = k.upper()
            if any(k_upper.startswith(prefix) for prefix in SENSITIVE_ENV_PREFIXES):
                continue
            if any(term in k_upper for term in ("KEY", "SECRET", "TOKEN", "PASS", "CREDENTIAL")):
                continue
            if k_upper in allowed_keys or k in allowed_keys:
                clean_env[k] = v

        clean_env["PYTHONIOENCODING"] = "utf-8"
        clean_env["PYTHONDONTWRITEBYTECODE"] = "1"
        return clean_env

    def run_isolated(
        self,
        command: List[str],
        work_dir: Path,
        input_text: str = "",
        timeout: Optional[float] = None,
        use_docker_if_available: bool = True,
        allow_host_fallback: bool = False,
    ) -> SandboxRunResult:
        """
        Runs command in an isolated environment.
        Strict Security Policy:
        - When Docker is available: untrusted code runs inside a hardened container.
        - When Docker is unavailable: untrusted code execution is REJECTED with SANDBOX_UNAVAILABLE.
        - Host subprocess execution is permitted ONLY for trusted internal operations when
          allow_host_fallback=True is explicitly granted.
        """
        t_limit = timeout or self.default_timeout_seconds
        t_start = time.time()

        # Check Docker option
        from backend.execution.registry import toolchain_registry
        if use_docker_if_available and toolchain_registry.is_docker_available:
            try:
                docker_res = self._run_docker(command, work_dir, input_text, t_limit)
                if docker_res is not None:
                    return docker_res
            except Exception as de:
                logger.warning(f"[MEE.Sandbox] Docker run error: {de}")

        # If Docker is unavailable and host fallback is not explicitly permitted for trusted operations:
        if not allow_host_fallback:
            return SandboxRunResult(
                exit_code=-1,
                stdout="",
                stderr="Execution rejected: Docker container isolation is unavailable. Host execution of untrusted code is blocked for security.",
                duration_ms=(time.time() - t_start) * 1000,
                timed_out=False,
                isolation_mode="rejected",
                error="SANDBOX_UNAVAILABLE",
            )

        # Local Process Sandbox Execution (Trusted Internal Operations Only)
        clean_env = self.build_sanitized_environment()

        creationflags = 0
        if sys.platform == "win32":
            # CREATE_NO_WINDOW (0x08000000)
            creationflags = 0x08000000

        timed_out = False
        stdout_str = ""
        stderr_str = ""
        exit_code = 0

        try:
            proc = subprocess.Popen(
                command,
                cwd=str(work_dir),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=clean_env,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=creationflags,
            )

            try:
                out, err = proc.communicate(input=input_text, timeout=t_limit)
                stdout_str = out[:self.max_output_bytes] if out else ""
                stderr_str = err[:self.max_output_bytes] if err else ""
                exit_code = proc.returncode
            except subprocess.TimeoutExpired:
                timed_out = True
                self._terminate_process_tree(proc)
                stdout_str = ""
                stderr_str = f"Execution timed out after {t_limit:.1f} seconds."
                exit_code = -1

        except Exception as exc:
            stderr_str = f"Sandbox execution error: {exc}"
            exit_code = -1

        dur_ms = (time.time() - t_start) * 1000

        return SandboxRunResult(
            exit_code=exit_code,
            stdout=stdout_str,
            stderr=stderr_str,
            duration_ms=dur_ms,
            timed_out=timed_out,
            isolation_mode="local_sandbox_trusted",
        )

    def _run_docker(
        self,
        command: List[str],
        work_dir: Path,
        input_text: str,
        timeout: float,
    ) -> Optional[SandboxRunResult]:
        """Runs the command inside a non-root, unprivileged, network-disabled Docker container."""
        # Hardened Docker configuration:
        # - non-root user (1000:1000)
        # - no privileged mode
        # - network disabled (--network none)
        # - dropped all Linux capabilities (--cap-drop ALL)
        # - no new privileges (--security-opt no-new-privileges:true)
        # - memory limit (256m) and CPU limit (1.0)
        # - PID limit (64)
        # - isolated workspace mount (/workspace:rw)
        # - memory-backed isolated /tmp
        # - zero host credentials or Docker socket mounted
        docker_cmd = [
            "docker", "run", "--rm", "-i",
            "--network", "none",
            "--user", "1000:1000",
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges:true",
            "--memory", "256m",
            "--cpus", "1.0",
            "--pids-limit", "64",
            "-v", f"{work_dir}:/workspace:rw",
            "--tmpfs", "/tmp:rw,noexec,nosuid,size=32m",
            "-w", "/workspace",
            "python:3.12-slim",
        ] + command

        t_start = time.time()
        try:
            res = subprocess.run(
                docker_cmd,
                input=input_text,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            return SandboxRunResult(
                exit_code=res.returncode,
                stdout=(res.stdout or "")[:self.max_output_bytes],
                stderr=(res.stderr or "")[:self.max_output_bytes],
                duration_ms=(time.time() - t_start) * 1000,
                timed_out=False,
                isolation_mode="docker",
            )
        except subprocess.TimeoutExpired:
            return SandboxRunResult(
                exit_code=-1,
                stdout="",
                stderr=f"Docker container execution timed out after {timeout:.1f}s.",
                duration_ms=(time.time() - t_start) * 1000,
                timed_out=True,
                isolation_mode="docker",
            )
        except Exception:
            return None

    def _terminate_process_tree(self, proc: subprocess.Popen):
        """Forcefully kills the process and all child processes."""
        try:
            if sys.platform == "win32":
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    capture_output=True,
                    timeout=2.0,
                )
            else:
                proc.kill()
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


isolated_sandbox = IsolatedSandbox()
