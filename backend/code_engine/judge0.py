"""
Judge0 Online Sandboxed Code Execution & Compilation Client for Mark.
Supports both RapidAPI managed endpoints and self-hosted Judge0 CE instances.
Handles rate-limiting, synchronous execution, status polling, and graceful circuit-breaking.
"""

import base64
import json
import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import httpx

from backend.code_engine.models import TestResult, VerificationResult, VerificationStatus

logger = logging.getLogger("Mark.Judge0Client")

# Standard canonical Judge0 Language IDs (CE compatible)
DEFAULT_LANGUAGE_MAP: Dict[str, int] = {
    "c": 50,           # C (GCC 9.2.0) / 104 in newer CE
    "cpp": 54,         # C++ (GCC 9.2.0) / 105 in newer CE
    "python": 71,      # Python (3.8.1) / 92 in newer CE
    "javascript": 63,  # JavaScript (Node.js 12.14.0) / 93 in newer CE
    "java": 62,        # Java (OpenJDK 13.0.1) / 91 in newer CE
    "rust": 73,        # Rust (1.40.0)
    "go": 60,          # Go (1.13.5)
    "csharp": 51,      # C# (Mono 6.6.0.161)
}


class Judge0Client:
    """Client for Judge0 API compilation, execution, and test verification."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        api_host: Optional[str] = None,
        timeout: float = 8.0,
    ):
        self.base_url = (
            base_url
            or os.environ.get("JUDGE0_URL")
            or os.environ.get("JUDGE0_API_URL")
            or "https://judge0-ce.p.rapidapi.com"
        ).rstrip("/")

        self.api_key = api_key or os.environ.get("JUDGE0_API_KEY") or os.environ.get("RAPIDAPI_KEY", "")
        self.api_host = api_host or os.environ.get("JUDGE0_HOST") or "judge0-ce.p.rapidapi.com"
        self.timeout = timeout

        self._cooldown_seconds = 60.0
        self._last_failure_time = 0.0
        self._is_healthy: Optional[bool] = None

    def is_configured_and_enabled(self) -> bool:
        """Checks if Judge0 is enabled in configuration and not under circuit-breaker cooldown."""
        if os.environ.get("DISABLE_JUDGE0", "").lower() in ("1", "true", "yes"):
            return False

        # If pointing to RapidAPI without an API key, it cannot authenticate
        if "rapidapi.com" in self.base_url and not self.api_key:
            return False

        # Circuit breaker cooldown
        if self._last_failure_time > 0 and (time.time() - self._last_failure_time < self._cooldown_seconds):
            return False

        return True

    def _get_headers(self) -> Dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "MarkAssistant/2.0 (CodeVerificationEngine)",
        }
        if self.api_key:
            if "rapidapi.com" in self.base_url:
                headers["X-RapidAPI-Key"] = self.api_key
                headers["X-RapidAPI-Host"] = self.api_host
            else:
                headers["X-Auth-Token"] = self.api_key
                headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def get_language_id(self, language: str) -> Optional[int]:
        """Resolves normalized language name to Judge0 language ID."""
        lang = (language or "").lower()
        if lang in ("c", "gcc", "clang"):
            return DEFAULT_LANGUAGE_MAP.get("c")
        elif lang in ("cpp", "c++", "g++"):
            return DEFAULT_LANGUAGE_MAP.get("cpp")
        elif lang in ("py", "python", "python3"):
            return DEFAULT_LANGUAGE_MAP.get("python")
        elif lang in ("js", "javascript", "node"):
            return DEFAULT_LANGUAGE_MAP.get("javascript")
        elif lang in ("java",):
            return DEFAULT_LANGUAGE_MAP.get("java")
        elif lang in ("rs", "rust"):
            return DEFAULT_LANGUAGE_MAP.get("rust")
        elif lang in ("go", "golang"):
            return DEFAULT_LANGUAGE_MAP.get("go")
        return None

    def submit_and_execute(
        self,
        source_code: str,
        language: str,
        stdin: str = "",
        expected_output: str = "",
        cpu_time_limit: float = 4.0,
        memory_limit_kb: int = 128000,
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        Submits code to Judge0 for compilation and execution.
        Returns (success: bool, raw_response: Dict[str, Any]).
        """
        if not self.is_configured_and_enabled():
            return False, {"error": "Judge0 is not configured or is currently in circuit-breaker cooldown."}

        lang_id = self.get_language_id(language)
        if not lang_id:
            return False, {"error": f"Language '{language}' is not supported by Judge0 provider."}

        payload = {
            "source_code": source_code,
            "language_id": lang_id,
            "stdin": stdin,
            "expected_output": expected_output,
            "cpu_time_limit": cpu_time_limit,
            "memory_limit": memory_limit_kb,
        }

        # 1. Try synchronous submission with ?wait=true
        url = f"{self.base_url}/submissions?base64_encoded=false&wait=true"
        headers = self._get_headers()

        try:
            with httpx.Client(timeout=self.timeout + cpu_time_limit, headers=headers) as client:
                resp = client.post(url, json=payload)

                if resp.status_code in (200, 201):
                    self._is_healthy = True
                    return True, resp.json()

                if resp.status_code == 429:
                    self._last_failure_time = time.time()
                    logger.warning("[Judge0] Rate limit (429) hit; activating cooldown.")
                    return False, {"error": "Judge0 API rate limit exceeded.", "status_code": 429}

                if resp.status_code in (401, 403):
                    self._last_failure_time = time.time()
                    return False, {"error": "Judge0 API authentication failed.", "status_code": resp.status_code}

                # Try async poll if wait=true not supported
                if resp.status_code in (202,):
                    data = resp.json()
                    token = data.get("token")
                    if token:
                        return self._poll_submission(client, token)

                return False, {"error": f"Judge0 responded with HTTP {resp.status_code}: {resp.text}"}

        except Exception as exc:
            self._last_failure_time = time.time()
            self._is_healthy = False
            logger.warning(f"[Judge0] Connection/Execution error: {exc}")
            return False, {"error": f"Judge0 connection error: {exc}"}

    def _poll_submission(self, client: httpx.Client, token: str, max_polls: int = 10) -> Tuple[bool, Dict[str, Any]]:
        """Polls submission token until execution completes or timeout is exceeded."""
        poll_url = f"{self.base_url}/submissions/{token}?base64_encoded=false"
        for _ in range(max_polls):
            time.sleep(0.5)
            try:
                resp = client.get(poll_url)
                if resp.status_code == 200:
                    data = resp.json()
                    status_id = data.get("status", {}).get("id", 1)
                    if status_id not in (1, 2):  # 1: In Queue, 2: Processing
                        return True, data
            except Exception:
                pass
        return False, {"error": "Judge0 submission timed out during status polling."}

    def verify_code(
        self,
        source_code: str,
        language: str,
        test_inputs: Optional[List[Dict[str, Any]]] = None,
    ) -> VerificationResult:
        """
        Executes code through Judge0 and formats into standard VerificationResult.
        """
        lang = language.lower()
        t_start = time.time()

        # If test inputs are supplied, run test matrix
        tests: List[TestResult] = []
        overall_valid = True
        overall_status = VerificationStatus.EXECUTED_SUCCESS
        compile_output = ""
        last_stdout = ""
        last_stderr = ""
        last_exit = 0

        inputs_to_run = test_inputs or [{"stdin": "", "expected": "", "name": "Standard Execution"}]

        for idx, t_case in enumerate(inputs_to_run, start=1):
            s_in = str(t_case.get("stdin", t_case.get("input", "")))
            s_exp = str(t_case.get("expected", t_case.get("expected_output", "")))
            t_name = t_case.get("name", f"Test Case {idx}")

            success, resp = self.submit_and_execute(
                source_code=source_code,
                language=lang,
                stdin=s_in,
                expected_output=s_exp,
            )

            if not success:
                err_msg = resp.get("error", "Judge0 execution failed.")
                return VerificationResult(
                    valid=False,
                    status=VerificationStatus.PROVIDER_UNAVAILABLE,
                    language=lang,
                    toolchain_used="Judge0 CE",
                    execution_provider="Judge0 (Unavailable)",
                    runnable_status=False,
                    duration_ms=(time.time() - t_start) * 1000,
                    errors=[err_msg],
                    disclaimer="Online execution provider unavailable. Could not verify on remote host.",
                )

            # Parse Judge0 status
            stat = resp.get("status", {})
            stat_id = stat.get("id", 0)
            stat_desc = stat.get("description", "Unknown")

            out = resp.get("stdout") or ""
            err = resp.get("stderr") or ""
            c_out = resp.get("compile_output") or ""
            exit_code = resp.get("exit_code", 0)
            dur_sec = float(resp.get("time") or 0.0)

            last_stdout = out
            last_stderr = err
            last_exit = exit_code
            if c_out:
                compile_output = c_out

            # 3: Accepted, 4: Wrong Answer, 5: TLE, 6: Compilation Error, 7-12: Runtime Error
            if stat_id == 6:  # Compilation Error
                return VerificationResult(
                    valid=False,
                    status=VerificationStatus.COMPILE_ERROR,
                    language=lang,
                    toolchain_used=f"Judge0 ({resp.get('language', {}).get('name', lang.upper())})",
                    execution_provider="Judge0 CE",
                    runnable_status=False,
                    exit_code=exit_code or 1,
                    duration_ms=dur_sec * 1000,
                    stdout=out,
                    stderr=c_out or err,
                    errors=[f"Compilation error: {c_out.strip() or err.strip()}"],
                )
            elif stat_id == 5:  # Time Limit Exceeded
                return VerificationResult(
                    valid=False,
                    status=VerificationStatus.TIMED_OUT,
                    language=lang,
                    toolchain_used="Judge0 CE",
                    execution_provider="Judge0 CE",
                    runnable_status=False,
                    duration_ms=dur_sec * 1000,
                    errors=[f"Execution timed out on input '{s_in}'."],
                )
            elif stat_id in (7, 8, 9, 10, 11, 12):  # Runtime Error
                return VerificationResult(
                    valid=False,
                    status=VerificationStatus.RUNTIME_ERROR,
                    language=lang,
                    toolchain_used="Judge0 CE",
                    execution_provider="Judge0 CE",
                    runnable_status=False,
                    exit_code=exit_code or 1,
                    duration_ms=dur_sec * 1000,
                    stdout=out,
                    stderr=err,
                    errors=[f"Runtime error ({stat_desc}): {err.strip()}"],
                )

            # Check output if expected was provided
            passed = True
            if s_exp and s_exp.strip():
                if out.strip() != s_exp.strip():
                    passed = False
                    overall_valid = False
                    overall_status = VerificationStatus.TEST_FAILURE

            tests.append(
                TestResult(
                    name=t_name,
                    passed=passed,
                    input_val=s_in,
                    expected=s_exp,
                    actual=out.strip(),
                    error=err.strip() if not passed else "",
                    duration_ms=dur_sec * 1000,
                )
            )

        if tests and any(t.expected for t in tests):
            if overall_valid:
                overall_status = VerificationStatus.TESTS_PASSED

        return VerificationResult(
            valid=overall_valid,
            status=overall_status,
            language=lang,
            toolchain_used="Judge0 CE",
            toolchain_version="Isolated Remote Sandbox",
            execution_provider="Judge0 CE",
            runnable_status=True,
            exit_code=last_exit,
            duration_ms=(time.time() - t_start) * 1000,
            stdout=last_stdout,
            stderr=last_stderr,
            tests=tests,
            errors=[] if overall_valid else ["One or more tests failed on expected outputs."],
        )


# Global singleton instance
judge0_client = Judge0Client()
