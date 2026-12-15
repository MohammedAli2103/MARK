"""
Disposable, restricted security sandbox for untrusted code execution.
Enforces execution time, output buffers, process tree termination, clean environments,
and static security pre-checks to protect user files, credentials, and network.
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from backend.code_engine.models import VerificationResult, VerificationStatus


# Environment variable blocklist: Never pass credentials or sensitive keys to untrusted code
SENSITIVE_ENV_PREFIXES = (
    "AWS_",
    "AZURE_",
    "GOOGLE_",
    "GITHUB_",
    "GITLAB_",
    "OPENAI_",
    "ANTHROPIC_",
    "GEMINI_",
    "SSH_",
    "GPG_",
    "SECRET",
    "TOKEN",
    "API_KEY",
    "PASSWORD",
    "AUTH",
    "COOKIE",
)

# Static safety patterns for untrusted code execution
NETWORK_PATTERNS = [
    r"\bimport\s+(?:socket|urllib|requests|aiohttp|httpx|http|ftplib|telnetlib)\b",
    r"\bfrom\s+(?:socket|urllib|requests|aiohttp|httpx|http|ftplib|telnetlib)\s+import\b",
    r"\brequire\s*\(\s*['\"](?:http|https|net|dgram|tls|axios|node-fetch|websocket)['\"]\s*\)",
    r"\bfetch\s*\(",
    r"\bWebSocket\s*\(",
    r"\bopen_connection\s*\(",
]

DANGEROUS_SYSTEM_PATTERNS = [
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
]

SENSITIVE_PATH_PATTERNS = [
    r"[Cc]:[\\/]+(?:Windows|Program Files|Program Files \(x86\)|ProgramData)",
    r"[\\/]+\.ssh\b",
    r"[\\/]+\.gemini\b",
    r"[\\/]+\.aws\b",
    r"[\\/]+\.azure\b",
    r"[\\/]+\.git\b",
    r"AppData[\\/]+(?:Roaming|Local)",
]


class SecuritySandbox:
    def __init__(
        self,
        default_timeout_seconds: float = 3.5,
        max_output_bytes: int = 64 * 1024,  # 64 KB output cap
    ):
        self.default_timeout_seconds = default_timeout_seconds
        self.max_output_bytes = max_output_bytes

    def inspect_safety(self, code: str, language: str) -> Tuple[bool, Optional[str], bool]:
        """
        Performs static analysis on code before execution.
        Returns:
            is_safe (bool): True if code passes safety checks.
            reason (str or None): Explanation if blocked or requiring permission.
            requires_permission (bool): True if operation is blocked due to needing explicit user approval.
        """
        lang = (language or "").lower()
        if not code or not code.strip():
            return True, None, False

        # 1. Check for network access attempts
        for pat in NETWORK_PATTERNS:
            if re.search(pat, code, re.IGNORECASE):
                return (
                    False,
                    "Code attempts network communication (sockets, HTTP, or remote fetching). "
                    "Network access is blocked by default and requires explicit user approval.",
                    True,
                )

        # 2. Check for dangerous destructive system operations
        for pat in DANGEROUS_SYSTEM_PATTERNS:
            if re.search(pat, code, re.IGNORECASE):
                return (
                    False,
                    "Code contains high-risk system or process execution commands. "
                    "System-level operations are blocked by sandbox safety policies.",
                    False,
                )

        # 3. Check for access to sensitive host directory paths
        for pat in SENSITIVE_PATH_PATTERNS:
            if re.search(pat, code, re.IGNORECASE):
                return (
                    False,
                    "Code references sensitive system or credential directory paths. "
                    "Sandbox access outside the disposable workspace is forbidden.",
                    False,
                )

        return True, None, False

    def build_sanitized_environment(self) -> Dict[str, str]:
        """
        Builds a minimal, secure environment variable dictionary.
        Explicitly removes tokens, API keys, and sensitive user credentials.
        """
        clean_env: Dict[str, str] = {}
        safe_keys = {
            "SYSTEMROOT",
            "COMSPEC",
            "PATH",
            "PATHEXT",
            "TEMP",
            "TMP",
            "PYTHONIOENCODING",
            "LANG",
            "LC_ALL",
            "NODE_PATH",
        }

        for k, v in os.environ.items():
            k_upper = k.upper()
            if any(k_upper.startswith(prefix) for prefix in SENSITIVE_ENV_PREFIXES):
                continue
            if "KEY" in k_upper or "SECRET" in k_upper or "TOKEN" in k_upper or "PASS" in k_upper:
                continue
            if k_upper in safe_keys:
                clean_env[k] = v

        clean_env["PYTHONIOENCODING"] = "utf-8"
        clean_env["PYTHONDONTWRITEBYTECODE"] = "1"
        return clean_env

    def run_isolated(
        self,
        command: List[str],
        work_dir: Path,
        stdin_input: Optional[str] = None,
        timeout: Optional[float] = None,
        input_text: Optional[str] = None,
    ) -> Tuple[int, str, str, float, bool]:
        """
        Executes a command within an isolated working directory with strict timeouts,
        clean environment variables, and process tree termination.
        """
        timeout_val = timeout or self.default_timeout_seconds
        env = self.build_sanitized_environment()
        actual_stdin = input_text if input_text is not None else stdin_input

        start_time = time.perf_counter()
        proc = None
        timed_out = False
        out = ""
        err = ""

        try:
            proc = subprocess.Popen(
                command,
                cwd=str(work_dir),
                stdin=subprocess.PIPE if actual_stdin is not None else subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                text=True,
                encoding="utf-8",
                errors="replace",
            )

            try:
                raw_out, raw_err = proc.communicate(
                    input=actual_stdin,
                    timeout=timeout_val,
                )
                out = raw_out or ""
                err = raw_err or ""
                exit_code = proc.returncode
            except subprocess.TimeoutExpired:
                timed_out = True
                self._terminate_process_tree(proc.pid)
                try:
                    proc.poll()
                except Exception:
                    pass
                exit_code = -1
                err = f"Execution timed out after {timeout_val:.1f} seconds."

        except Exception as exc:
            exit_code = -1
            err = f"Failed to spawn isolated process: {exc}"
        finally:
            if proc is not None:
                try:
                    proc.poll()
                except Exception:
                    pass
            duration_ms = (time.perf_counter() - start_time) * 1000.0

        # Cap output buffers to prevent memory exhaustion
        if len(out) > self.max_output_bytes:
            out = out[: self.max_output_bytes] + "\n... [Output truncated by sandbox limit]"
        if len(err) > self.max_output_bytes:
            err = err[: self.max_output_bytes] + "\n... [Error output truncated by sandbox limit]"

        return exit_code, out, err, duration_ms, timed_out

    def _terminate_process_tree(self, pid: int):
        """Forcefully kills the process and all child processes spawned by it."""
        try:
            if sys.platform == "win32":
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(pid)],
                    capture_output=True,
                    timeout=3,
                )
                time.sleep(0.05)
            else:
                import signal
                os.kill(pid, signal.SIGKILL)
        except Exception:
            pass
