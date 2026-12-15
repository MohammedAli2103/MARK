"""
Local Sandboxed Compiler & Executor for Mark.
Executes Python, Node.js, and Java locally in disposable isolated directories
with strict resource timeouts, memory safeguards, and sanitized environments.
"""

from datetime import datetime
import json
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

from backend.code_engine.models import TestResult, VerificationResult, VerificationStatus
from backend.code_engine.sandbox import SecuritySandbox
from backend.code_engine.toolchain import ToolchainManager

logger = logging.getLogger("Mark.LocalExecutor")


class LocalExecutor:
    """Manages local compilation and execution for available host toolchains."""

    def __init__(
        self,
        sandbox: Optional[SecuritySandbox] = None,
        toolchain_manager: Optional[ToolchainManager] = None,
    ):
        self.sandbox = sandbox or SecuritySandbox()
        self.toolchain_mgr = toolchain_manager or ToolchainManager()

    def is_language_supported_locally(self, language: str) -> bool:
        """Returns True if a local compiler/interpreter is available for language."""
        lang = self.toolchain_mgr.normalize_language(language)
        tc = self.toolchain_mgr.get_toolchain(lang)
        return tc.is_available

    def execute_python(
        self,
        code: str,
        test_inputs: Optional[List[Dict[str, Any]]] = None,
        timeout: float = 3.5,
    ) -> VerificationResult:
        """Compiles and executes Python code in an isolated directory."""
        t_start = time.time()

        # 1. Syntax check via ast
        try:
            compile(code, "<mark_code>", "exec")
        except SyntaxError as se:
            return VerificationResult(
                valid=False,
                status=VerificationStatus.SYNTAX_ERROR,
                language="python",
                toolchain_used="python_ast",
                toolchain_version=sys.version.split()[0],
                runnable_status=False,
                errors=[f"SyntaxError at line {se.lineno}: {se.msg}"],
            )

        tc = self.toolchain_mgr.get_toolchain("python")
        py_bin = tc.binary_path or sys.executable

        inputs_to_run = test_inputs or [{"stdin": "", "expected": "", "name": "Main Execution"}]
        tests: List[TestResult] = []
        overall_valid = True
        overall_status = VerificationStatus.EXECUTED_SUCCESS
        last_out = ""
        last_err = ""
        last_exit = 0

        with tempfile.TemporaryDirectory(prefix="mark_py_sandbox_") as tmp_dir:
            work_dir = Path(tmp_dir)
            script_path = work_dir / "script.py"
            script_path.write_text(code, encoding="utf-8")

            for idx, t_case in enumerate(inputs_to_run, start=1):
                s_in = str(t_case.get("stdin", t_case.get("input", "")))
                s_exp = str(t_case.get("expected", t_case.get("expected_output", "")))
                t_name = t_case.get("name", f"Test Case {idx}")

                exit_code, out, err, dur_ms, timed_out = self.sandbox.run_isolated(
                    command=[py_bin, str(script_path)],
                    work_dir=work_dir,
                    input_text=s_in,
                    timeout=timeout,
                )

                last_out = out
                last_err = err
                last_exit = exit_code

                if timed_out:
                    return VerificationResult(
                        valid=False,
                        status=VerificationStatus.TIMED_OUT,
                        language="python",
                        toolchain_used=tc.name,
                        toolchain_version=tc.version,
                        runnable_status=False,
                        duration_ms=(time.time() - t_start) * 1000,
                        errors=[f"Execution timed out after {timeout}s."],
                    )

                if exit_code != 0:
                    err_lines = [l for l in err.splitlines() if l.strip()]
                    last_line = err_lines[-1] if err_lines else f"Exit code {exit_code}"
                    return VerificationResult(
                        valid=False,
                        status=VerificationStatus.RUNTIME_ERROR,
                        language="python",
                        toolchain_used=tc.name,
                        toolchain_version=tc.version,
                        runnable_status=False,
                        exit_code=exit_code,
                        duration_ms=(time.time() - t_start) * 1000,
                        stdout=out,
                        stderr=err,
                        errors=[f"Runtime error: {last_line}"],
                    )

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
                        duration_ms=dur_ms,
                    )
                )

        if tests and any(t.expected for t in tests):
            if overall_valid:
                overall_status = VerificationStatus.TESTS_PASSED

        return VerificationResult(
            valid=overall_valid,
            status=overall_status,
            language="python",
            toolchain_used=tc.name,
            toolchain_version=tc.version,
            execution_provider="local_sandbox",
            runnable_status=True,
            exit_code=last_exit,
            duration_ms=(time.time() - t_start) * 1000,
            stdout=last_out,
            stderr=last_err,
            tests=tests,
            errors=[] if overall_valid else ["Test assertions failed on expected output."],
        )

    def execute_javascript(
        self,
        code: str,
        test_inputs: Optional[List[Dict[str, Any]]] = None,
        timeout: float = 3.5,
    ) -> VerificationResult:
        """Validates and executes JavaScript code via Node.js."""
        t_start = time.time()
        tc = self.toolchain_mgr.get_toolchain("javascript")
        if not tc.is_available or not tc.binary_path:
            return VerificationResult(
                valid=False,
                status=VerificationStatus.MISSING_TOOLCHAIN,
                language="javascript",
                toolchain_used="node (unavailable)",
                errors=["Node.js interpreter is not installed on host."],
            )

        node_bin = tc.binary_path

        with tempfile.TemporaryDirectory(prefix="mark_js_sandbox_") as tmp_dir:
            work_dir = Path(tmp_dir)
            script_path = work_dir / "index.js"
            script_path.write_text(code, encoding="utf-8")

            # 1. Syntax check via node -c
            c_exit, c_out, c_err, c_dur, c_timed = self.sandbox.run_isolated(
                command=[node_bin, "-c", str(script_path)],
                work_dir=work_dir,
                timeout=timeout,
            )
            if c_exit != 0:
                return VerificationResult(
                    valid=False,
                    status=VerificationStatus.SYNTAX_ERROR,
                    language="javascript",
                    toolchain_used=tc.name,
                    toolchain_version=tc.version,
                    errors=[f"Syntax error: {c_err.strip()}"],
                )

            inputs_to_run = test_inputs or [{"stdin": "", "expected": "", "name": "Main Execution"}]
            tests: List[TestResult] = []
            overall_valid = True
            overall_status = VerificationStatus.EXECUTED_SUCCESS
            last_out = ""
            last_err = ""
            last_exit = 0

            for idx, t_case in enumerate(inputs_to_run, start=1):
                s_in = str(t_case.get("stdin", t_case.get("input", "")))
                s_exp = str(t_case.get("expected", t_case.get("expected_output", "")))
                t_name = t_case.get("name", f"Test Case {idx}")

                exit_code, out, err, dur_ms, timed_out = self.sandbox.run_isolated(
                    command=[node_bin, str(script_path)],
                    work_dir=work_dir,
                    input_text=s_in,
                    timeout=timeout,
                )

                last_out = out
                last_err = err
                last_exit = exit_code

                if timed_out:
                    return VerificationResult(
                        valid=False,
                        status=VerificationStatus.TIMED_OUT,
                        language="javascript",
                        toolchain_used=tc.name,
                        toolchain_version=tc.version,
                        runnable_status=False,
                        duration_ms=(time.time() - t_start) * 1000,
                        errors=[f"Execution timed out after {timeout}s."],
                    )

                if exit_code != 0:
                    return VerificationResult(
                        valid=False,
                        status=VerificationStatus.RUNTIME_ERROR,
                        language="javascript",
                        toolchain_used=tc.name,
                        toolchain_version=tc.version,
                        runnable_status=False,
                        exit_code=exit_code,
                        duration_ms=(time.time() - t_start) * 1000,
                        stdout=out,
                        stderr=err,
                        errors=[f"Runtime error: {err.strip()}"],
                    )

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
                        duration_ms=dur_ms,
                    )
                )

        if tests and any(t.expected for t in tests):
            if overall_valid:
                overall_status = VerificationStatus.TESTS_PASSED

        return VerificationResult(
            valid=overall_valid,
            status=overall_status,
            language="javascript",
            toolchain_used=tc.name,
            toolchain_version=tc.version,
            execution_provider="local_sandbox",
            runnable_status=True,
            exit_code=last_exit,
            duration_ms=(time.time() - t_start) * 1000,
            stdout=last_out,
            stderr=last_err,
            tests=tests,
            errors=[] if overall_valid else ["Test assertions failed on expected output."],
        )

    def execute_java(
        self,
        code: str,
        test_inputs: Optional[List[Dict[str, Any]]] = None,
        timeout: float = 6.0,
    ) -> VerificationResult:
        """Compiles and executes Java code locally via javac and java."""
        t_start = time.time()
        javac_bin = shutil.which("javac")
        java_bin = shutil.which("java")

        if not javac_bin or not java_bin:
            return VerificationResult(
                valid=False,
                status=VerificationStatus.MISSING_TOOLCHAIN,
                language="java",
                toolchain_used="javac/java (unavailable)",
                errors=["Java compiler (javac) or runtime (java) is not installed on host."],
            )

        # Detect public class name or fallback to Main
        m = re.search(r"public\s+class\s+(\w+)", code)
        class_name = m.group(1) if m else "Main"

        with tempfile.TemporaryDirectory(prefix="mark_java_sandbox_") as tmp_dir:
            work_dir = Path(tmp_dir)
            src_path = work_dir / f"{class_name}.java"
            src_path.write_text(code, encoding="utf-8")

            # 1. Compile with javac
            c_exit, c_out, c_err, c_dur, c_timed = self.sandbox.run_isolated(
                command=[javac_bin, str(src_path)],
                work_dir=work_dir,
                timeout=timeout,
            )
            if c_exit != 0:
                return VerificationResult(
                    valid=False,
                    status=VerificationStatus.COMPILE_ERROR,
                    language="java",
                    toolchain_used="javac",
                    toolchain_version="Java 27",
                    runnable_status=False,
                    exit_code=c_exit,
                    errors=[f"Compilation error: {c_err.strip()}"],
                )

            inputs_to_run = test_inputs or [{"stdin": "", "expected": "", "name": "Main Execution"}]
            tests: List[TestResult] = []
            overall_valid = True
            overall_status = VerificationStatus.EXECUTED_SUCCESS
            last_out = ""
            last_err = ""
            last_exit = 0

            for idx, t_case in enumerate(inputs_to_run, start=1):
                s_in = str(t_case.get("stdin", t_case.get("input", "")))
                s_exp = str(t_case.get("expected", t_case.get("expected_output", "")))
                t_name = t_case.get("name", f"Test Case {idx}")

                exit_code, out, err, dur_ms, timed_out = self.sandbox.run_isolated(
                    command=[java_bin, "-cp", str(work_dir), class_name],
                    work_dir=work_dir,
                    input_text=s_in,
                    timeout=timeout,
                )

                last_out = out
                last_err = err
                last_exit = exit_code

                if timed_out:
                    return VerificationResult(
                        valid=False,
                        status=VerificationStatus.TIMED_OUT,
                        language="java",
                        toolchain_used="java",
                        toolchain_version="Java 27",
                        runnable_status=False,
                        duration_ms=(time.time() - t_start) * 1000,
                        errors=[f"Java execution timed out after {timeout}s."],
                    )

                if exit_code != 0:
                    return VerificationResult(
                        valid=False,
                        status=VerificationStatus.RUNTIME_ERROR,
                        language="java",
                        toolchain_used="java",
                        toolchain_version="Java 27",
                        runnable_status=False,
                        exit_code=exit_code,
                        duration_ms=(time.time() - t_start) * 1000,
                        stdout=out,
                        stderr=err,
                        errors=[f"Runtime error: {err.strip()}"],
                    )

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
                        duration_ms=dur_ms,
                    )
                )

        if tests and any(t.expected for t in tests):
            if overall_valid:
                overall_status = VerificationStatus.TESTS_PASSED

        return VerificationResult(
            valid=overall_valid,
            status=overall_status,
            language="java",
            toolchain_used="javac/java",
            toolchain_version="Java 27",
            execution_provider="local_sandbox",
            runnable_status=True,
            exit_code=last_exit,
            duration_ms=(time.time() - t_start) * 1000,
            stdout=last_out,
            stderr=last_err,
            tests=tests,
            errors=[] if overall_valid else ["Test assertions failed on expected output."],
        )

    def execute_c_cpp(
        self,
        code: str,
        language: str,
        test_inputs: Optional[List[Dict[str, Any]]] = None,
        timeout: float = 5.0,
    ) -> VerificationResult:
        """Compiles and executes C/C++ code locally if GCC/Clang is installed."""
        t_start = time.time()
        lang = "cpp" if language.lower() in ("cpp", "c++") else "c"
        tc = self.toolchain_mgr.get_toolchain(lang)

        if not tc.is_available or not tc.binary_path:
            return VerificationResult(
                valid=False,
                status=VerificationStatus.MISSING_TOOLCHAIN,
                language=lang,
                toolchain_used=f"{lang.upper()} (GCC/Clang not on host PATH)",
                runnable_status=False,
                errors=[f"No C/C++ compiler found on host system."],
                disclaimer="Compiler not installed locally. Use Judge0 or install GCC/Clang.",
            )

        compiler_bin = tc.binary_path
        with tempfile.TemporaryDirectory(prefix="mark_c_local_") as tmp_dir:
            work_dir = Path(tmp_dir)
            src_ext = ".cpp" if lang == "cpp" else ".c"
            src_path = work_dir / f"main{src_ext}"
            exe_path = work_dir / ("main.exe" if sys.platform == "win32" else "main")
            src_path.write_text(code, encoding="utf-8")

            # Compile
            c_exit, c_out, c_err, c_dur, c_timed = self.sandbox.run_isolated(
                command=[compiler_bin, str(src_path), "-o", str(exe_path)],
                work_dir=work_dir,
                timeout=timeout,
            )

            if c_exit != 0:
                return VerificationResult(
                    valid=False,
                    status=VerificationStatus.COMPILE_ERROR,
                    language=lang,
                    toolchain_used=tc.name,
                    toolchain_version=tc.version,
                    runnable_status=False,
                    errors=[f"Compilation error: {c_err.strip()}"],
                )

            inputs_to_run = test_inputs or [{"stdin": "", "expected": "", "name": "Main Execution"}]
            tests: List[TestResult] = []
            overall_valid = True
            overall_status = VerificationStatus.EXECUTED_SUCCESS
            last_out = ""
            last_err = ""
            last_exit = 0

            for idx, t_case in enumerate(inputs_to_run, start=1):
                s_in = str(t_case.get("stdin", t_case.get("input", "")))
                s_exp = str(t_case.get("expected", t_case.get("expected_output", "")))
                t_name = t_case.get("name", f"Test Case {idx}")

                exit_code, out, err, dur_ms, timed_out = self.sandbox.run_isolated(
                    command=[str(exe_path)],
                    work_dir=work_dir,
                    input_text=s_in,
                    timeout=timeout,
                )

                last_out = out
                last_err = err
                last_exit = exit_code

                if timed_out:
                    return VerificationResult(
                        valid=False,
                        status=VerificationStatus.TIMED_OUT,
                        language=lang,
                        toolchain_used=tc.name,
                        toolchain_version=tc.version,
                        runnable_status=False,
                        duration_ms=(time.time() - t_start) * 1000,
                        errors=[f"Execution timed out after {timeout}s."],
                    )

                if exit_code != 0:
                    return VerificationResult(
                        valid=False,
                        status=VerificationStatus.RUNTIME_ERROR,
                        language=lang,
                        toolchain_used=tc.name,
                        toolchain_version=tc.version,
                        runnable_status=False,
                        exit_code=exit_code,
                        duration_ms=(time.time() - t_start) * 1000,
                        stdout=out,
                        stderr=err,
                        errors=[f"Runtime error: {err.strip()}"],
                    )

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
                        duration_ms=dur_ms,
                    )
                )

        if tests and any(t.expected for t in tests):
            if overall_valid:
                overall_status = VerificationStatus.TESTS_PASSED

        return VerificationResult(
            valid=overall_valid,
            status=overall_status,
            language=lang,
            toolchain_used=tc.name,
            toolchain_version=tc.version,
            execution_provider="local_sandbox",
            runnable_status=True,
            exit_code=last_exit,
            duration_ms=(time.time() - t_start) * 1000,
            stdout=last_out,
            stderr=last_err,
            tests=tests,
            errors=[] if overall_valid else ["Test assertions failed on expected output."],
        )


# Global singleton instance
local_executor = LocalExecutor()
